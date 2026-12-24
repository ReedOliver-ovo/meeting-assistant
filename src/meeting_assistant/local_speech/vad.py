"""方案 A：基于 Silero VAD（sherpa-onnx）的本地语音活动检测与静音切分算法。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def postprocess_speech_segments(
    raw_segments: Sequence[tuple[float, float]],
    total_duration: float,
    *,
    pad_sec: float = 0.25,
    merge_gap_sec: float = 0.8,
    max_segment_sec: float = 25.0,
    min_speech_sec: float = 0.0,
) -> list[tuple[float, float]]:
    """对 VAD 原始检出段执行过滤、边界扩边、短间隔合并与超长段切分。"""
    if not raw_segments:
        return []

    max_dur = max(0.0, float(total_duration))
    padded: list[tuple[float, float]] = []
    for raw_start, raw_end in raw_segments:
        s = float(raw_start)
        e = float(raw_end)
        if not (math.isfinite(s) and math.isfinite(e)) or e <= s:
            continue
        if min_speech_sec > 0.0 and (e - s) < min_speech_sec:
            continue
        ps = max(0.0, s - max(0.0, pad_sec))
        pe = e + max(0.0, pad_sec)
        if max_dur > 0.0:
            pe = min(max_dur, pe)
        if pe > ps:
            padded.append((ps, pe))

    if not padded:
        return []

    padded.sort(key=lambda item: (item[0], item[1]))
    merged: list[list[float]] = [[padded[0][0], padded[0][1]]]
    gap_limit = max(0.0, float(merge_gap_sec))
    for start, end in padded[1:]:
        if start - merged[-1][1] <= gap_limit:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])

    result: list[tuple[float, float]] = []
    max_seg = float(max_segment_sec)
    for start, end in merged:
        duration = end - start
        if max_seg > 0.0 and duration > max_seg:
            num_parts = max(2, int(math.ceil(duration / max_seg)))
            step = duration / num_parts
            for idx in range(num_parts):
                sub_s = start + idx * step
                sub_e = end if idx == num_parts - 1 else start + (idx + 1) * step
                if sub_e > sub_s:
                    result.append((round(sub_s, 3), round(sub_e, 3)))
        else:
            result.append((round(start, 3), round(end, 3)))

    return result


def create_vad(
    model_path: Path,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    min_silence_sec: float = 0.4,
    min_speech_sec: float = 0.25,
    max_segment_sec: float = 25.0,
    num_threads: int = 2,
    provider: str = "cpu",
    buffer_size_in_seconds: float = 60.0,
) -> Any:
    """构建 sherpa-onnx `VoiceActivityDetector`（Silero VAD v5）。"""
    import sherpa_onnx

    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(
            f"未找到 Silero VAD 模型文件：{model_file}；请先运行 `meeting-assistant speech download --only vad`。"
        )

    silero_cfg = sherpa_onnx.SileroVadModelConfig(
        model=str(model_file),
        threshold=float(threshold),
        min_silence_duration=float(min_silence_sec),
        min_speech_duration=float(min_speech_sec),
        window_size=512,
        max_speech_duration=float(max_segment_sec),
    )
    vad_cfg = sherpa_onnx.VadModelConfig(
        silero_vad=silero_cfg,
        sample_rate=int(sample_rate),
        num_threads=int(num_threads),
        provider=str(provider),
        debug=False,
    )
    return sherpa_onnx.VoiceActivityDetector(
        vad_cfg,
        buffer_size_in_seconds=float(buffer_size_in_seconds),
    )


def _drain_vad_segments(vad: Any, sample_rate: int, out: list[tuple[float, float]]) -> None:
    while not vad.empty():
        seg = vad.front
        seg_start = float(seg.start) / float(sample_rate)
        seg_end = float(seg.start + len(seg.samples)) / float(sample_rate)
        vad.pop()
        if seg_end > seg_start:
            out.append((seg_start, seg_end))


def detect_speech_segments(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    model_path: Path,
    threshold: float = 0.5,
    min_silence_sec: float = 0.4,
    min_speech_sec: float = 0.25,
    pad_sec: float = 0.25,
    merge_gap_sec: float = 0.8,
    max_segment_sec: float = 25.0,
    num_threads: int = 2,
    provider: str = "cpu",
    vad: Any = None,
) -> list[tuple[float, float]]:
    """使用 Silero VAD 对单声道 16kHz float32 波形执行有声段检测并做后处理。"""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return []

    total_duration = float(audio.size) / float(sample_rate)
    detector = vad
    if detector is None:
        detector = create_vad(
            model_path,
            sample_rate=sample_rate,
            threshold=threshold,
            min_silence_sec=min_silence_sec,
            min_speech_sec=min_speech_sec,
            max_segment_sec=max_segment_sec,
            num_threads=num_threads,
            provider=provider,
            buffer_size_in_seconds=max(60.0, min(total_duration + 10.0, 300.0)),
        )
    else:
        detector.reset()

    window_size = 512
    raw_segments: list[tuple[float, float]] = []
    offset = 0
    total_samples = int(audio.size)
    while offset < total_samples:
        chunk = audio[offset : offset + window_size]
        offset += window_size
        detector.accept_waveform(chunk)
        _drain_vad_segments(detector, sample_rate, raw_segments)

    # 排出末尾尚未触发静音结束阈值的残余有声段
    detector.flush()
    _drain_vad_segments(detector, sample_rate, raw_segments)

    return postprocess_speech_segments(
        raw_segments,
        total_duration,
        pad_sec=pad_sec,
        merge_gap_sec=merge_gap_sec,
        max_segment_sec=max_segment_sec,
        min_speech_sec=min_speech_sec,
    )


def find_best_split_point(
    speech_segments: Sequence[tuple[float, float]],
    target_sec: float,
    *,
    search_before_sec: float = 20.0,
    search_after_sec: float = 15.0,
    total_duration: float | None = None,
) -> float:
    """在弹性搜索窗内查找位于有声段之间的最长静音间隙中点作为无断句切片边界。

    规则：
    1. 弹性窗口为 `[max(0, target_sec - search_before_sec), target_sec + search_after_sec]`
       （若提供 `total_duration` 则同步裁剪上限）。
    2. 优先在窗口内寻找位于两个有声段之间的静音间隙，选取最长的静音中点
       （等长或相近长度时偏向更靠近 `target_sec` 的静音）。
    3. 若窗口内没有任何有声段（整窗静音），直接返回 `target_sec`。
    4. 若窗口内全程连续说话（完全没有静音间隙），选取窗口内最靠近 `target_sec` 的分段边界；
       若仍不存在边界，则回退返回 `target_sec`。
    """
    target = max(0.0, float(target_sec))
    if total_duration is not None:
        max_dur = max(0.0, float(total_duration))
        target = min(target, max_dur)
    else:
        max_dur = None

    win_start = max(0.0, target - max(0.0, float(search_before_sec)))
    win_end = target + max(0.0, float(search_after_sec))
    if max_dur is not None:
        win_end = min(win_end, max_dur)

    if win_end <= win_start:
        return round(target, 3)

    valid_raw: list[tuple[float, float]] = []
    for raw_s, raw_e in speech_segments:
        s = max(0.0, float(raw_s))
        e = float(raw_e)
        if max_dur is not None:
            e = min(e, max_dur)
        if e > s:
            valid_raw.append((s, e))

    if not valid_raw:
        return round(target, 3)

    valid_raw.sort(key=lambda item: (item[0], item[1]))

    # 合并重叠/相接段以识别真正的静音间隙
    merged: list[tuple[float, float]] = []
    for s, e in valid_raw:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    # 若窗口内不存在任何有声段重叠（整个窗口都在静音中），直接用 target_sec
    overlaps_window = any(e > win_start and s < win_end for s, e in merged)
    if not overlaps_window:
        return round(target, 3)

    # 收集窗口内所有静音区间；区分“位于两个有声段之间”与“首尾静音”
    inter_speech_gaps: list[tuple[float, float]] = []
    for idx in range(len(merged) - 1):
        gap_s = max(win_start, merged[idx][1])
        gap_e = min(win_end, merged[idx + 1][0])
        if gap_e > gap_s:
            inter_speech_gaps.append((gap_s, gap_e))

    window_span = max(win_end - win_start, 1e-6)

    def _pick_best_gap(gaps: list[tuple[float, float]]) -> float:
        best_mid = target
        best_score = -1.0
        for g_s, g_e in gaps:
            dur = g_e - g_s
            mid = 0.5 * (g_s + g_e)
            dist_ratio = min(1.0, abs(mid - target) / window_span)
            # 优先更长静音，长度接近时偏向靠近 target_sec
            score = dur * (1.0 - 0.08 * dist_ratio)
            if score > best_score:
                best_score = score
                best_mid = mid
        return round(best_mid, 3)

    if inter_speech_gaps:
        return _pick_best_gap(inter_speech_gaps)

    # 若窗口内仅存在首/尾静音（例如第一段说话之前或最后一段说话之后）
    edge_gaps: list[tuple[float, float]] = []
    if merged[0][0] > win_start:
        edge_gaps.append((win_start, min(win_end, merged[0][0])))
    if merged[-1][1] < win_end:
        edge_gaps.append((max(win_start, merged[-1][1]), win_end))
    edge_gaps = [(s, e) for s, e in edge_gaps if e > s]
    if edge_gaps:
        # 若 target 本身已经在首尾静音中，直接切在 target 即可；否则取最长静音中点
        for g_s, g_e in edge_gaps:
            if g_s <= target <= g_e:
                return round(target, 3)
        return _pick_best_gap(edge_gaps)

    # 弹性窗内完全没有静音（全程连续说话）：优先选窗内最靠近 target 的原始分段边界
    candidate_boundaries: list[float] = []
    for s, e in valid_raw:
        if win_start < s < win_end:
            candidate_boundaries.append(s)
        if win_start < e < win_end:
            candidate_boundaries.append(e)

    if candidate_boundaries:
        nearest = min(candidate_boundaries, key=lambda t: (abs(t - target), t))
        return round(nearest, 3)

    return round(target, 3)


__all__ = [
    "create_vad",
    "detect_speech_segments",
    "find_best_split_point",
    "postprocess_speech_segments",
]
