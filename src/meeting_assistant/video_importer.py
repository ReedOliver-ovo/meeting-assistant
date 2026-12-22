"""历史 MP4 会议视频导入管线：提取 Opus 音轨、0.5fps 抽帧去重并生成数据包。"""

from __future__ import annotations

import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from PIL import Image

from meeting_assistant.bundle import (
    AudioFiles,
    MeetingBundle,
    MeetingMeta,
    now_iso,
    sanitize_title_suffix,
)
from meeting_assistant.config import AppConfig
from meeting_assistant.frame_dedup import KeyframeDeduplicator

_TIMESTAMP_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(?:[_\-\s]+(.*))?$")


def probe_media_duration(media_path: Path, ffprobe_path: Path) -> float:
    """使用 ffprobe 获取媒体精确时长（秒）。"""
    cmd = [
        str(ffprobe_path),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 检测媒体时长失败（退出码 {proc.returncode}）：{proc.stderr.strip()}")
    raw = proc.stdout.strip()
    try:
        return round(float(raw), 2)
    except ValueError as exc:
        raise RuntimeError(f"无法解析 ffprobe 返回的时长值：{raw!r}") from exc


def build_bundle_dir_name(video_path: Path, title: str = "") -> str:
    """根据视频文件名和可选标题生成会议目录名。"""
    stem = video_path.stem
    match = _TIMESTAMP_PREFIX_RE.match(stem)
    if match:
        prefix = match.group(1)
        trailing = (match.group(2) or "").strip()
    else:
        mtime = datetime.fromtimestamp(video_path.stat().st_mtime)
        prefix = mtime.strftime("%Y-%m-%d_%H-%M-%S")
        trailing = stem

    suffix_source = title.strip() if title.strip() else trailing
    safe_suffix = sanitize_title_suffix(suffix_source) if suffix_source else ""
    return f"{prefix}_{safe_suffix}" if safe_suffix else prefix


def _run_ffmpeg(cmd: list[str], step_desc: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err_tail = proc.stderr.strip()[-800:] if proc.stderr else ""
        raise RuntimeError(f"ffmpeg {step_desc}失败（退出码 {proc.returncode}）：{err_tail}")


def import_video(
    video_path: Path | str,
    config: AppConfig,
    *,
    title: str = "",
    force: bool = False,
) -> MeetingBundle:
    """导入历史 MP4 视频，产出 audio_mix.opus、frames/*.webp、meta.json 与 status.json。"""
    src_video = Path(video_path).expanduser().resolve()
    if not src_video.is_file():
        raise FileNotFoundError(f"未找到视频文件：{src_video}")

    ffmpeg = config.paths.ffmpeg_path
    ffprobe = config.paths.ffprobe_path
    if not ffmpeg.is_file():
        raise FileNotFoundError(f"未找到 ffmpeg：{ffmpeg}")
    if not ffprobe.is_file():
        raise FileNotFoundError(f"未找到 ffprobe：{ffprobe}")

    duration_sec = probe_media_duration(src_video, ffprobe)
    dir_name = build_bundle_dir_name(src_video, title=title)
    bundle = MeetingBundle(config.paths.records_root / dir_name)
    bundle.ensure_dirs()

    audio_rel = "audio_mix.opus"
    audio_out = bundle.root / audio_rel

    # 若非 force 且已完成导入（meta.json 与 audio_mix.opus 均存在），直接复用
    if not force and bundle.meta_path.is_file() and audio_out.is_file():
        existing_meta = bundle.read_meta()
        print(
            f"[import-video] 检测到已导入数据包，直接复用：{bundle.root} "
            f"（关键帧 {len(existing_meta.frames)} 张，如需重抽请加 --force）"
        )
        return bundle

    # 清理可能残留的旧关键帧
    for old_webp in bundle.frames_dir.glob("*.webp"):
        old_webp.unlink(missing_ok=True)

    # 1. 提取整场压缩音轨（Ogg/Opus，单声道 16kHz 32kbps，兼容 Gemini audio/ogg）
    print(f"[import-video] 正在提取压缩音轨 -> {audio_out.name} ...")
    _run_ffmpeg(
        [
            str(ffmpeg),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_video),
            "-vn",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "ogg",
            str(audio_out),
        ],
        "提取音轨",
    )

    # 2. 按 0.5fps 抽帧到临时目录并喂给 KeyframeDeduplicator，结束后彻底清理临时目录
    interval_sec = config.capture.frame_sample_interval_sec
    fps = 1.0 / interval_sec
    tmp_raw_dir = bundle.root / "_tmp_raw_frames"
    if tmp_raw_dir.exists():
        shutil.rmtree(tmp_raw_dir, ignore_errors=True)
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)

    dedup = KeyframeDeduplicator(
        bundle.frames_dir,
        frame_stabilize_sec=config.capture.frame_stabilize_sec,
        frame_min_gap_sec=config.capture.frame_min_gap_sec,
        frame_diff_threshold=config.capture.frame_diff_threshold,
        frame_max_width=config.capture.frame_max_width,
        frame_webp_quality=config.capture.frame_webp_quality,
    )

    raw_frame_count = 0
    try:
        print(f"[import-video] 正在按 {fps:g}fps 抽取画面并执行分块去重...")
        vf = f"fps={fps:g},scale='min({config.capture.frame_max_width},iw)':-2"
        _run_ffmpeg(
            [
                str(ffmpeg),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_video),
                "-vf",
                vf,
                "-q:v",
                "2",
                str(tmp_raw_dir / "frame_%06d.jpg"),
            ],
            "抽帧",
        )

        raw_files = sorted(tmp_raw_dir.glob("frame_*.jpg"))
        raw_frame_count = len(raw_files)
        for idx, frame_path in enumerate(raw_files):
            offset_sec = min(idx * interval_sec, duration_sec)
            with Image.open(frame_path) as img:
                dedup.feed(img, offset_sec=offset_sec, is_mark=False)
        dedup.flush()
    finally:
        shutil.rmtree(tmp_raw_dir, ignore_errors=True)

    meta = MeetingMeta(
        meeting_id=dir_name,
        title=title.strip(),
        created_at=now_iso(),
        duration_sec=duration_sec,
        source_type="imported_video",
        source_path=str(src_video),
        audio_mode="single_mixed",
        audio_files=AudioFiles(mix=audio_rel),
        marks=[],
        frames=dedup.frames,
    )
    bundle.write_meta(meta)
    bundle.write_status(
        "imported",
        error=None,
        stats={
            "duration_sec": duration_sec,
            "raw_sampled_frames": raw_frame_count,
            "keyframe_count": len(dedup.frames),
            "audio_bytes": audio_out.stat().st_size,
        },
    )

    print(
        f"[import-video] 导入完成：{bundle.root}\n"
        f"  时长：{duration_sec:.1f}s | 采样帧：{raw_frame_count} -> 关键帧：{len(dedup.frames)} 张"
    )
    return bundle
