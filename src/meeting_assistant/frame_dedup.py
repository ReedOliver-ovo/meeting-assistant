"""通用流式关键帧分块去重与防抖落盘器。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from meeting_assistant.bundle import FrameEntry


class KeyframeDeduplicator:
    """支持历史视频抽帧与实时窗口采集的流式关键帧去重器。"""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        frame_stabilize_sec: float = 1.5,
        frame_min_gap_sec: float = 5.0,
        frame_diff_threshold: float = 0.035,
        frame_max_width: int = 1920,
        frame_webp_quality: int = 90,
        black_frame_mean_threshold: float = 6.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.frame_stabilize_sec = float(frame_stabilize_sec)
        self.frame_min_gap_sec = float(frame_min_gap_sec)
        self.frame_diff_threshold = float(frame_diff_threshold)
        self.frame_max_width = int(frame_max_width)
        self.frame_webp_quality = int(frame_webp_quality)
        self.black_frame_mean_threshold = float(black_frame_mean_threshold)

        self._counter = 0
        self._frames: list[FrameEntry] = []

        self._last_saved_arr: np.ndarray | None = None
        self._last_saved_offset: float = -1e9
        self._prev_sample_arr: np.ndarray | None = None

        self._candidate_triggered_at: float | None = None
        self._candidate_image: Image.Image | None = None
        self._candidate_arr: np.ndarray | None = None
        self._candidate_offset: float = 0.0
        self._candidate_score: float = 0.0

    @property
    def frames(self) -> list[FrameEntry]:
        return list(self._frames)

    @staticmethod
    def _to_gray_matrix(image: Image.Image) -> tuple[float, np.ndarray]:
        """缩放为 160x90 灰度矩阵，返回 (0~255 全图均值, 0~1 归一化矩阵)。"""
        gray_small = image.convert("L").resize((160, 90), Image.Resampling.BILINEAR)
        arr_u8 = np.asarray(gray_small, dtype=np.float32)
        mean_luma = float(arr_u8.mean())
        return mean_luma, arr_u8 / 255.0

    @staticmethod
    def compute_diff_score(a: np.ndarray, b: np.ndarray) -> float:
        """计算全局均值差与 4x4=16 子块最大均值差加权分：max(mean_diff, max_block_diff * 0.6)。"""
        abs_diff = np.abs(a - b)
        mean_diff = float(abs_diff.mean())
        max_block_diff = 0.0
        for row_band in np.array_split(abs_diff, 4, axis=0):
            for block in np.array_split(row_band, 4, axis=1):
                blk_mean = float(block.mean())
                if blk_mean > max_block_diff:
                    max_block_diff = blk_mean
        return max(mean_diff, max_block_diff * 0.6)

    def _clear_candidate(self) -> None:
        self._candidate_triggered_at = None
        self._candidate_image = None
        self._candidate_arr = None
        self._candidate_offset = 0.0
        self._candidate_score = 0.0

    def _save_frame(
        self,
        image: Image.Image,
        offset_sec: float,
        *,
        is_mark: bool,
        diff_score: float,
    ) -> FrameEntry:
        self._counter += 1
        total_sec = max(0, int(round(offset_sec)))
        mm, ss = divmod(total_sec, 60)
        suffix = "_MARK" if is_mark else ""
        filename = f"f_{self._counter:04d}_{mm:02d}m{ss:02d}s{suffix}.webp"
        out_path = self.output_dir / filename

        img_to_save = image
        if img_to_save.width > self.frame_max_width:
            new_height = max(1, round(img_to_save.height * self.frame_max_width / img_to_save.width))
            img_to_save = img_to_save.resize(
                (self.frame_max_width, new_height),
                Image.Resampling.LANCZOS,
            )
        if img_to_save.mode not in ("RGB", "L"):
            img_to_save = img_to_save.convert("RGB")

        img_to_save.save(out_path, format="WEBP", quality=self.frame_webp_quality)

        entry = FrameEntry(
            offset_sec=round(float(offset_sec), 2),
            file=filename,
            is_mark=is_mark,
            diff_score=round(float(diff_score), 4),
        )
        self._frames.append(entry)
        return entry

    def feed(
        self,
        image: Image.Image,
        offset_sec: float,
        *,
        is_mark: bool = False,
    ) -> FrameEntry | None:
        """喂入一帧画面；若触发落盘条件则保存并返回 FrameEntry，否则返回 None。"""
        mean_luma, arr = self._to_gray_matrix(image)

        # 跳过接近全黑的无效帧（人工标记帧除外）
        if not is_mark and mean_luma < self.black_frame_mean_threshold:
            return None

        # 1. 人工标记帧：无条件立即落盘并重置基准
        if is_mark:
            score = (
                1.0
                if self._last_saved_arr is None
                else self.compute_diff_score(arr, self._last_saved_arr)
            )
            entry = self._save_frame(image, offset_sec, is_mark=True, diff_score=score)
            self._last_saved_arr = arr
            self._last_saved_offset = offset_sec
            self._prev_sample_arr = arr
            self._clear_candidate()
            return entry

        # 2. 首张有效非黑帧：立即落盘作为初始基准帧
        if self._last_saved_arr is None:
            entry = self._save_frame(image, offset_sec, is_mark=False, diff_score=1.0)
            self._last_saved_arr = arr
            self._last_saved_offset = offset_sec
            self._prev_sample_arr = arr
            return entry

        # 3. 常规变化帧检测与防抖稳定判断
        diff_from_saved = self.compute_diff_score(arr, self._last_saved_arr)
        diff_from_prev = (
            self.compute_diff_score(arr, self._prev_sample_arr)
            if self._prev_sample_arr is not None
            else diff_from_saved
        )
        self._prev_sample_arr = arr

        stabilize_threshold = self.frame_diff_threshold * 0.5

        if self._candidate_triggered_at is None:
            if (
                (offset_sec - self._last_saved_offset) >= self.frame_min_gap_sec
                and diff_from_saved >= self.frame_diff_threshold
            ):
                self._candidate_triggered_at = offset_sec
                self._candidate_image = image.copy()
                self._candidate_arr = arr
                self._candidate_offset = offset_sec
                self._candidate_score = diff_from_saved
            return None

        # 若画面退回至接近上一张已保存帧（例如短暂弹窗消失），取消候选
        if diff_from_saved < stabilize_threshold:
            self._clear_candidate()
            return None

        # 更新候选为最新画面
        self._candidate_image = image.copy()
        self._candidate_arr = arr
        self._candidate_offset = offset_sec
        self._candidate_score = diff_from_saved

        # 翻页/滚动动画已停稳且达到最小稳定等待时间 -> 落盘清晰稳定帧
        if (
            diff_from_prev < stabilize_threshold
            and (offset_sec - self._candidate_triggered_at) >= self.frame_stabilize_sec
        ):
            entry = self._save_frame(image, offset_sec, is_mark=False, diff_score=diff_from_saved)
            self._last_saved_arr = arr
            self._last_saved_offset = offset_sec
            self._clear_candidate()
            return entry

        return None

    def flush(self) -> FrameEntry | None:
        """流结束时收尾：若有尚未落盘的显著变化候选帧，立即落盘。"""
        if (
            self._candidate_image is not None
            and self._candidate_arr is not None
            and self._candidate_score >= self.frame_diff_threshold
        ):
            entry = self._save_frame(
                self._candidate_image,
                self._candidate_offset,
                is_mark=False,
                diff_score=self._candidate_score,
            )
            self._last_saved_arr = self._candidate_arr
            self._last_saved_offset = self._candidate_offset
            self._clear_candidate()
            return entry

        self._clear_candidate()
        return None
