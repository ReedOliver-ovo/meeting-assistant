"""零新增依赖的音频解码、重采样与裁切工具（复用系统 ffmpeg）。"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def parse_timestamp_sec(raw: str | float | int) -> float:
    """将纯秒数字符串/数字或 `MM:SS` / `HH:MM:SS` 字符串解析为非负秒数。"""
    if isinstance(raw, bool):
        raise ValueError(f"无效的时间戳参数 {raw!r}：不能为布尔值。")

    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"无效的时间戳数值 {raw!r}：必须为非负有限数值。")
        return val

    text = str(raw).strip()
    if not text:
        raise ValueError("时间戳不能为空字符串。")

    if ":" not in text:
        try:
            val = float(text)
        except ValueError as exc:
            raise ValueError(
                f"无效的时间戳格式 {raw!r}：支持秒数（如 85.5）或 MM:SS / HH:MM:SS。"
            ) from exc
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"无效的时间戳数值 {raw!r}：必须为非负有限数值。")
        return val

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(
            f"无效的时间戳格式 {raw!r}：仅支持 MM:SS 或 HH:MM:SS（可含小数秒）。"
        )

    try:
        if len(parts) == 2:
            minutes = int(parts[0])
            seconds = float(parts[1])
            if minutes < 0 or seconds < 0 or seconds >= 60 or not math.isfinite(seconds):
                raise ValueError
            return minutes * 60.0 + seconds
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        if (
            hours < 0
            or minutes < 0
            or minutes >= 60
            or seconds < 0
            or seconds >= 60
            or not math.isfinite(seconds)
        ):
            raise ValueError
        return hours * 3600.0 + minutes * 60.0 + seconds
    except ValueError as exc:
        raise ValueError(
            f"无效的时间戳格式 {raw!r}：支持秒数（如 85.5）或合法的 MM:SS / HH:MM:SS。"
        ) from exc


def _bytes_to_clean_float32(raw_bytes: bytes) -> np.ndarray:
    """将小端 float32 PCM 字节流转换为干净的一维 [-1.0, 1.0] float32 数组。"""
    usable_len = (len(raw_bytes) // 4) * 4
    if usable_len <= 0:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(raw_bytes[:usable_len], dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(samples, -1.0, 1.0, out=samples)
    return samples


def decode_audio_float32(
    audio_path: Path,
    ffmpeg_path: Path,
    *,
    sample_rate: int = 16000,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> np.ndarray:
    """通过 ffmpeg 管道将任意音视频文件解码为单声道 float32 一维数组（范围 [-1.0, 1.0]）。"""
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"音频文件不存在：{src}")
    if sample_rate <= 0:
        raise ValueError(f"采样率必须为正整数，当前为 {sample_rate}")
    if start_sec is not None and start_sec < 0:
        raise ValueError(f"起始时间不能为负数：{start_sec}")
    if duration_sec is not None and duration_sec <= 0:
        raise ValueError(f"截取时长必须大于 0：{duration_sec}")

    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(src)])
    if duration_sec is not None:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 解码音频失败（exit={proc.returncode}）：{err or src}")

    return _bytes_to_clean_float32(proc.stdout)


def pcm_bytes_to_float32_16k(
    pcm_bytes: bytes,
    sample_rate: int,
    channels: int,
    ffmpeg_path: Path,
) -> np.ndarray:
    """将原始 s16le PCM 字节流转换为 16kHz 单声道 float32 一维数组。"""
    if sample_rate <= 0:
        raise ValueError(f"采样率必须为正整数，当前为 {sample_rate}")
    if channels <= 0:
        raise ValueError(f"声道数必须为正整数，当前为 {channels}")
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)

    frame_bytes = 2 * channels
    usable_len = (len(pcm_bytes) // frame_bytes) * frame_bytes
    if usable_len <= 0:
        return np.zeros(0, dtype=np.float32)
    trimmed = pcm_bytes[:usable_len]

    # 16kHz 时直接纯 numpy 下混并归一化，避免频繁派生子进程开销
    if sample_rate == 16000:
        pcm_i16 = np.frombuffer(trimmed, dtype="<i2")
        if channels > 1:
            samples = pcm_i16.reshape(-1, channels).astype(np.float32).mean(axis=1)
        else:
            samples = pcm_i16.astype(np.float32)
        samples /= 32768.0
        np.clip(samples, -1.0, 1.0, out=samples)
        return samples

    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=trimmed,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 重采样 PCM 失败（exit={proc.returncode}）：{err}")

    return _bytes_to_clean_float32(proc.stdout)


def extract_wav_clip(
    audio_path: Path,
    dst_wav: Path,
    ffmpeg_path: Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    sample_rate: int = 16000,
) -> Path:
    """从任意音视频文件裁切保存 16kHz 单声道 s16le WAV 样本（用于声纹注册）。"""
    src = Path(audio_path)
    dst = Path(dst_wav)
    if not src.is_file():
        raise FileNotFoundError(f"源音视频文件不存在：{src}")
    if sample_rate <= 0:
        raise ValueError(f"采样率必须为正整数，当前为 {sample_rate}")
    if start_sec is not None and start_sec < 0:
        raise ValueError(f"起始时间不能为负数：{start_sec}")
    if end_sec is not None and end_sec <= 0:
        raise ValueError(f"结束时间必须大于 0：{end_sec}")
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise ValueError(
            f"结束时间（{end_sec}s）必须大于起始时间（{start_sec}s）。"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-y"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(src)])
    if end_sec is not None:
        duration = end_sec - (start_sec or 0.0)
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 裁切 WAV 样本失败（exit={proc.returncode}）：{err or src}")

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg 未产出有效 WAV 文件：{dst}")
    return dst


__all__ = [
    "decode_audio_float32",
    "extract_wav_clip",
    "parse_timestamp_sec",
    "pcm_bytes_to_float32_16k",
]
