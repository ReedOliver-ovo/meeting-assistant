"""Windows WASAPI 双轨防漂移音频采集器（系统回环 + 麦克风独立轨）。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

AudioCaptureMode = Literal["dual_track", "remote_only"]

DEFAULT_SILENCE_PAD_THRESHOLD_SEC = 0.15
DEFAULT_WATCHDOG_INTERVAL_SEC = 0.10
WAV_HEADER_BYTES = 44
_MAX_SILENCE_CHUNK_FRAMES = 48000


def _subprocess_no_window_flags() -> int:
    """Windows 下隐藏子进程控制台黑框，避免 pythonw 托盘模式闪烁。"""
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


class SessionClock:
    """支持暂停/恢复的单调活动时钟，用于音频静音补齐与关键帧时间戳共享基准。"""

    def __init__(self, time_fn: Callable[[], float] | None = None) -> None:
        self._time_fn: Callable[[], float] = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._running = False
        self._paused = False
        self._accumulated = 0.0
        self._segment_start: float | None = None

    def start(self) -> float:
        with self._lock:
            self._accumulated = 0.0
            self._segment_start = self._time_fn()
            self._running = True
            self._paused = False
            return 0.0

    def elapsed(self) -> float:
        with self._lock:
            if self._running and not self._paused and self._segment_start is not None:
                delta = max(0.0, self._time_fn() - self._segment_start)
                return self._accumulated + delta
            return self._accumulated

    def pause(self) -> float:
        with self._lock:
            if self._running and not self._paused:
                if self._segment_start is not None:
                    self._accumulated += max(0.0, self._time_fn() - self._segment_start)
                self._segment_start = None
                self._paused = True
            return self._accumulated

    def resume(self) -> float:
        with self._lock:
            if self._running and self._paused:
                self._segment_start = self._time_fn()
                self._paused = False
            return self._accumulated

    def stop(self) -> float:
        with self._lock:
            if self._running:
                if not self._paused and self._segment_start is not None:
                    self._accumulated += max(0.0, self._time_fn() - self._segment_start)
                self._segment_start = None
                self._running = False
                self._paused = False
            return self._accumulated

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused


class DriftCompensatedTrackWriter:
    """带单调时钟静音补齐的 PCM WAV 写入器，防止 WASAPI Loopback 静音断流导致时间漂移。"""

    def __init__(
        self,
        wav_path: Path | str,
        *,
        sample_rate: int,
        channels: int,
        sample_width: int = 2,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"无效采样率：{sample_rate}")
        if channels <= 0:
            raise ValueError(f"无效声道数：{channels}")
        if sample_width <= 0:
            raise ValueError(f"无效采样位宽：{sample_width}")

        self.wav_path = Path(wav_path)
        self.wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.sample_width = int(sample_width)
        self.bytes_per_frame = self.channels * self.sample_width

        self._lock = threading.Lock()
        self._closed = False
        self._written_frames = 0
        self._padded_frames = 0
        self._frames_since_flush = 0
        self._flush_interval_frames = self.sample_rate

        wf = wave.open(str(self.wav_path), "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.sample_width)
        wf.setframerate(self.sample_rate)
        self._wf: wave.Wave_write | None = wf

    @property
    def written_frames(self) -> int:
        with self._lock:
            return self._written_frames

    @property
    def padded_frames(self) -> int:
        with self._lock:
            return self._padded_frames

    @property
    def written_duration_sec(self) -> float:
        with self._lock:
            return self._written_frames / self.sample_rate

    def _flush_locked(self) -> None:
        if self._closed or self._wf is None:
            return
        raw_file = getattr(self._wf, "_file", None)
        if raw_file is not None:
            try:
                raw_file.flush()
            except Exception:
                pass
        self._frames_since_flush = 0

    def flush(self) -> None:
        """显式将底层 WAV 文件流刷盘，确保只读线程总能看到最新 PCM 帧。"""
        with self._lock:
            self._flush_locked()

    def _write_silence_frames_locked(self, frame_count: int) -> int:
        if frame_count <= 0 or self._closed or self._wf is None:
            return 0
        remaining = frame_count
        while remaining > 0:
            batch = min(remaining, _MAX_SILENCE_CHUNK_FRAMES)
            self._wf.writeframesraw(b"\x00" * (batch * self.bytes_per_frame))
            remaining -= batch
        self._written_frames += frame_count
        self._padded_frames += frame_count
        self._frames_since_flush += frame_count
        if self._frames_since_flush >= self._flush_interval_frames:
            self._flush_locked()
        return frame_count

    def _pad_silence_to_locked(self, target_elapsed_sec: float, threshold_sec: float) -> int:
        if self._closed or self._wf is None:
            return 0
        target = max(0.0, float(target_elapsed_sec))
        current_sec = self._written_frames / self.sample_rate
        lag_sec = target - current_sec
        if lag_sec <= max(0.0, float(threshold_sec)):
            return 0
        target_frames = int(round(target * self.sample_rate))
        missing_frames = target_frames - self._written_frames
        if missing_frames <= 0:
            return 0
        return self._write_silence_frames_locked(missing_frames)

    def pad_silence_to(
        self,
        target_elapsed_sec: float,
        *,
        threshold_sec: float = DEFAULT_SILENCE_PAD_THRESHOLD_SEC,
    ) -> int:
        """若当前已写入音频时长滞后于 target_elapsed_sec 超过阈值，自动补齐静音帧。"""
        with self._lock:
            return self._pad_silence_to_locked(target_elapsed_sec, threshold_sec)

    def write_pcm(
        self,
        pcm_bytes: bytes,
        target_elapsed_sec: float,
        *,
        pad_threshold_sec: float = DEFAULT_SILENCE_PAD_THRESHOLD_SEC,
    ) -> tuple[int, int]:
        """写入一段原始 PCM 字节；写入前自动检查回调断流间隙并补静音。

        返回 (本次补齐静音帧数, 本次写入有效音频帧数)。
        """
        with self._lock:
            if self._closed or self._wf is None:
                return (0, 0)
            usable_bytes = (len(pcm_bytes) // self.bytes_per_frame) * self.bytes_per_frame
            chunk_frames = usable_bytes // self.bytes_per_frame
            if chunk_frames <= 0:
                padded = self._pad_silence_to_locked(target_elapsed_sec, pad_threshold_sec)
                return (padded, 0)

            chunk_duration_sec = chunk_frames / self.sample_rate
            # 回调到达时对应的是刚结束的这段音频，因此静默断流应补到本块起始时刻
            chunk_start_sec = max(0.0, float(target_elapsed_sec) - chunk_duration_sec)
            padded = self._pad_silence_to_locked(chunk_start_sec, pad_threshold_sec)

            self._wf.writeframesraw(pcm_bytes[:usable_bytes])
            self._written_frames += chunk_frames
            self._frames_since_flush += chunk_frames
            if self._frames_since_flush >= self._flush_interval_frames:
                self._flush_locked()
            return (padded, chunk_frames)

    def read_pcm_range(self, start_sec: float, end_sec: float) -> bytes:
        """用独立只读句柄精确读取 [start_sec, end_sec] 区间的裸 PCM 字节（不干扰写入句柄）。"""
        if float(end_sec) <= float(start_sec):
            return b""
        with self._lock:
            if self._written_frames <= 0:
                return b""
            if not self._closed:
                self._flush_locked()
            written_frames = self._written_frames

        start_frame = max(0, int(round(float(start_sec) * self.sample_rate)))
        end_frame = min(written_frames, int(round(float(end_sec) * self.sample_rate)))
        if end_frame <= start_frame:
            return b""

        byte_offset = WAV_HEADER_BYTES + start_frame * self.bytes_per_frame
        byte_count = (end_frame - start_frame) * self.bytes_per_frame
        try:
            with self.wav_path.open("rb") as rf:
                rf.seek(byte_offset)
                return rf.read(byte_count)
        except FileNotFoundError:
            return b""

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._wf is not None:
                try:
                    self._wf.close()
                finally:
                    self._wf = None


@dataclass(frozen=True)
class StoppedAudioTracks:
    """已停止采集并关闭 WAV 句柄的临时音轨快照，供后台线程转码为 Opus。"""

    duration_sec: float
    audio_mode: AudioCaptureMode
    output_dir: Path
    ffmpeg_path: Path
    remote_wav_path: Path
    mic_wav_path: Path | None
    remote_device: str = ""
    mic_device: str = ""
    remote_padded_sec: float = 0.0
    mic_padded_sec: float = 0.0


@dataclass(frozen=True)
class AudioCaptureResult:
    duration_sec: float
    audio_mode: AudioCaptureMode
    remote_file: str
    mic_file: str | None = None
    remote_device: str = ""
    mic_device: str = ""
    remote_padded_sec: float = 0.0
    mic_padded_sec: float = 0.0


def finalize_stopped_audio(stopped: StoppedAudioTracks) -> AudioCaptureResult:
    """将已关闭句柄的临时 WAV 音轨转码为 Opus，并在成功后删除原始临时 WAV。"""
    remote_opus_name = "audio_remote.opus"
    transcode_wav_to_opus(
        stopped.remote_wav_path,
        stopped.output_dir / remote_opus_name,
        stopped.ffmpeg_path,
        remove_wav_on_success=True,
    )

    mic_opus_name: str | None = None
    if stopped.mic_wav_path is not None and stopped.mic_wav_path.is_file():
        mic_opus_name = "audio_mic.opus"
        transcode_wav_to_opus(
            stopped.mic_wav_path,
            stopped.output_dir / mic_opus_name,
            stopped.ffmpeg_path,
            remove_wav_on_success=True,
        )

    return AudioCaptureResult(
        duration_sec=round(float(stopped.duration_sec), 2),
        audio_mode=stopped.audio_mode,
        remote_file=remote_opus_name,
        mic_file=mic_opus_name,
        remote_device=stopped.remote_device,
        mic_device=stopped.mic_device,
        remote_padded_sec=stopped.remote_padded_sec,
        mic_padded_sec=stopped.mic_padded_sec,
    )


def select_wasapi_loopback_device(pa: Any) -> dict[str, Any]:
    """根据当前 WASAPI 默认输出设备自动匹配对应的 [Loopback] 采集设备。"""
    import pyaudiowpatch as pyaudio

    wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_out_idx = int(wasapi_info.get("defaultOutputDevice", -1))
    default_out_name = ""
    if default_out_idx >= 0:
        default_out = pa.get_device_info_by_index(default_out_idx)
        default_out_name = str(default_out.get("name", "")).strip()

    loopbacks = list(pa.get_loopback_device_info_generator())
    if not loopbacks:
        raise RuntimeError("未检测到可用的 Windows WASAPI Loopback 音频输出设备。")

    if default_out_name:
        for dev in loopbacks:
            dev_name = str(dev.get("name", ""))
            if dev_name.startswith(default_out_name):
                return dev
        for dev in loopbacks:
            dev_name = str(dev.get("name", ""))
            if default_out_name in dev_name:
                return dev

    return loopbacks[0]


def select_wasapi_mic_device(pa: Any) -> dict[str, Any] | None:
    """获取当前 WASAPI 默认麦克风输入设备；不可用时返回 None。"""
    import pyaudiowpatch as pyaudio

    try:
        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_in_idx = int(wasapi_info.get("defaultInputDevice", -1))
        if default_in_idx < 0:
            return None
        dev = pa.get_device_info_by_index(default_in_idx)
        if int(dev.get("maxInputChannels", 0)) <= 0:
            return None
        return dev
    except Exception:
        return None


def transcode_wav_to_opus(
    wav_path: Path,
    opus_path: Path,
    ffmpeg_path: Path,
    *,
    remove_wav_on_success: bool = True,
) -> Path:
    """使用 ffmpeg 将原始 WAV 转码为 16kHz 单声道 32kbps Opus（Ogg 容器）。"""
    if not ffmpeg_path.is_file():
        raise FileNotFoundError(f"未找到 ffmpeg 可执行文件：{ffmpeg_path}")
    if not wav_path.is_file():
        raise FileNotFoundError(f"未找到待转码的 WAV 文件：{wav_path}")

    cmd = [
        str(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-c:a",
        "libopus",
        "-b:a",
        "32k",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(opus_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_subprocess_no_window_flags(),
    )
    if proc.returncode != 0:
        err_tail = proc.stderr.strip()[-800:] if proc.stderr else ""
        raise RuntimeError(f"ffmpeg 转码 {opus_path.name} 失败（退出码 {proc.returncode}）：{err_tail}")

    if remove_wav_on_success:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
    return opus_path


def transcode_pcm_bytes_to_opus(
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    channels: int,
    opus_path: Path,
    ffmpeg_path: Path,
) -> Path:
    """将 s16le 裸 PCM 字节通过 ffmpeg pipe 压缩并原子落盘为 16kHz 单声道 32kbps Opus（Ogg）。"""
    ffmpeg_bin = Path(ffmpeg_path)
    target_path = Path(opus_path)
    if not ffmpeg_bin.is_file():
        raise FileNotFoundError(f"未找到 ffmpeg 可执行文件：{ffmpeg_bin}")
    if sample_rate <= 0:
        raise ValueError(f"无效采样率：{sample_rate}")
    if channels <= 0:
        raise ValueError(f"无效声道数：{channels}")
    if not pcm_bytes:
        raise ValueError("待转码的 PCM 字节为空。")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        str(ffmpeg_bin),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        str(int(channels)),
        "-i",
        "pipe:0",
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
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=pcm_bytes,
            capture_output=True,
            creationflags=_subprocess_no_window_flags(),
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[-800:]
            raise RuntimeError(
                f"ffmpeg 管道转码 {target_path.name} 失败（退出码 {proc.returncode}）：{err_tail}"
            )
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg 管道转码 {target_path.name} 未产出有效音频文件。")
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class DualTrackAudioRecorder:
    """WASAPI 远端系统音 + 本地麦克风双轨实时录音器（含单调时钟静音补齐防漂移）。"""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        ffmpeg_path: Path | str,
        audio_mode: AudioCaptureMode = "dual_track",
        clock: SessionClock | None = None,
        silence_pad_threshold_sec: float = DEFAULT_SILENCE_PAD_THRESHOLD_SEC,
        watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.ffmpeg_path = Path(ffmpeg_path)
        self.requested_audio_mode: AudioCaptureMode = audio_mode
        self.actual_audio_mode: AudioCaptureMode = audio_mode
        self._owns_clock = clock is None
        self.clock = clock or SessionClock()
        self.silence_pad_threshold_sec = float(silence_pad_threshold_sec)
        self.watchdog_interval_sec = float(watchdog_interval_sec)

        self._state_lock = threading.RLock()
        self._running = False
        self._paused = False
        self._stop_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

        self._pa: Any = None
        self._remote_stream: Any = None
        self._mic_stream: Any = None
        self._remote_writer: DriftCompensatedTrackWriter | None = None
        self._mic_writer: DriftCompensatedTrackWriter | None = None
        self._remote_wav_path = self.output_dir / ".raw_remote.wav"
        self._mic_wav_path = self.output_dir / ".raw_mic.wav"
        self._remote_device_name = ""
        self._mic_device_name = ""

    @property
    def remote_device_name(self) -> str:
        return self._remote_device_name

    @property
    def mic_device_name(self) -> str:
        return self._mic_device_name

    def get_written_duration_sec(self) -> float:
        """返回远端轨当前已落盘的有效音频时长（秒）。"""
        writer = self._remote_writer
        if writer is None:
            return 0.0
        return writer.written_duration_sec

    def read_remote_pcm_range(self, start_sec: float, end_sec: float) -> tuple[bytes, int, int]:
        """无锁只读获取远端音轨 [start_sec, end_sec] 裸 PCM 字节及 (sample_rate, channels)。"""
        writer = self._remote_writer
        if writer is None:
            return (b"", 0, 0)
        return (writer.read_pcm_range(start_sec, end_sec), writer.sample_rate, writer.channels)

    def read_mic_pcm_range(self, start_sec: float, end_sec: float) -> tuple[bytes, int, int] | None:
        """双轨且麦克风开启时返回 [start_sec, end_sec] 裸 PCM 及 (sample_rate, channels)，否则返回 None。"""
        if self.actual_audio_mode != "dual_track":
            return None
        writer = self._mic_writer
        if writer is None:
            return None
        return (writer.read_pcm_range(start_sec, end_sec), writer.sample_rate, writer.channels)

    def _on_remote_data(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict[str, Any],
        status_flags: int,
    ) -> tuple[None, int]:
        import pyaudiowpatch as pyaudio

        if not self._running or self._paused or not self.clock.is_running or not in_data:
            return (None, pyaudio.paContinue)
        writer = self._remote_writer
        if writer is not None:
            writer.write_pcm(
                in_data,
                self.clock.elapsed(),
                pad_threshold_sec=self.silence_pad_threshold_sec,
            )
        return (None, pyaudio.paContinue)

    def _on_mic_data(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict[str, Any],
        status_flags: int,
    ) -> tuple[None, int]:
        import pyaudiowpatch as pyaudio

        if not self._running or self._paused or not self.clock.is_running or not in_data:
            return (None, pyaudio.paContinue)
        writer = self._mic_writer
        if writer is not None:
            writer.write_pcm(
                in_data,
                self.clock.elapsed(),
                pad_threshold_sec=self.silence_pad_threshold_sec,
            )
        return (None, pyaudio.paContinue)

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self.watchdog_interval_sec):
            if not self._running or self._paused:
                continue
            elapsed = self.clock.elapsed()
            if self._remote_writer is not None:
                self._remote_writer.pad_silence_to(
                    elapsed,
                    threshold_sec=self.silence_pad_threshold_sec,
                )
            if self._mic_writer is not None:
                self._mic_writer.pad_silence_to(
                    elapsed,
                    threshold_sec=self.silence_pad_threshold_sec,
                )

    def start(self) -> AudioCaptureMode:
        """打开 WASAPI 音频流并启动防漂移守护线程，返回实际生效的 audio_mode。"""
        import pyaudiowpatch as pyaudio

        with self._state_lock:
            if self._running:
                return self.actual_audio_mode

            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._stop_event.clear()
            self._paused = False
            self.actual_audio_mode = self.requested_audio_mode

            pa = pyaudio.PyAudio()
            self._pa = pa
            try:
                loopback_dev = select_wasapi_loopback_device(pa)
                self._remote_device_name = str(loopback_dev.get("name", ""))
                remote_rate = int(round(float(loopback_dev.get("defaultSampleRate", 48000))))
                remote_channels = max(1, int(loopback_dev.get("maxInputChannels", 2)))
                remote_frames_per_buf = max(256, int(remote_rate * 0.02))

                self._remote_writer = DriftCompensatedTrackWriter(
                    self._remote_wav_path,
                    sample_rate=remote_rate,
                    channels=remote_channels,
                    sample_width=2,
                )

                # 若请求双轨，尝试初始化默认 WASAPI 麦克风；失败则自动降级为 remote_only
                mic_dev: dict[str, Any] | None = None
                if self.requested_audio_mode == "dual_track":
                    mic_dev = select_wasapi_mic_device(pa)
                    if mic_dev is None:
                        print(
                            "[audio] 警告：未检测到可用的 WASAPI 麦克风设备，自动降级为 remote_only 模式。",
                            file=sys.stderr,
                        )
                        self.actual_audio_mode = "remote_only"

                # 先打开硬件音频流，再在真正 start_stream() 前瞬间归零启动时钟，避免设备打开耗时造成开头静音偏移
                self._remote_stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=remote_channels,
                    rate=remote_rate,
                    input=True,
                    input_device_index=int(loopback_dev["index"]),
                    frames_per_buffer=remote_frames_per_buf,
                    stream_callback=self._on_remote_data,
                    start=False,
                )

                if self.actual_audio_mode == "dual_track" and mic_dev is not None:
                    try:
                        mic_rate = int(round(float(mic_dev.get("defaultSampleRate", 48000))))
                        mic_channels = max(1, min(2, int(mic_dev.get("maxInputChannels", 1))))
                        mic_frames_per_buf = max(256, int(mic_rate * 0.02))
                        self._mic_device_name = str(mic_dev.get("name", ""))
                        self._mic_writer = DriftCompensatedTrackWriter(
                            self._mic_wav_path,
                            sample_rate=mic_rate,
                            channels=mic_channels,
                            sample_width=2,
                        )
                        self._mic_stream = pa.open(
                            format=pyaudio.paInt16,
                            channels=mic_channels,
                            rate=mic_rate,
                            input=True,
                            input_device_index=int(mic_dev["index"]),
                            frames_per_buffer=mic_frames_per_buf,
                            stream_callback=self._on_mic_data,
                            start=False,
                        )
                    except Exception as exc:
                        print(
                            f"[audio] 警告：打开麦克风设备失败（{exc}），自动降级为 remote_only 模式。",
                            file=sys.stderr,
                        )
                        self.actual_audio_mode = "remote_only"
                        self._mic_device_name = ""
                        if self._mic_writer is not None:
                            self._mic_writer.close()
                            self._mic_writer = None
                        self._mic_wav_path.unlink(missing_ok=True)
                        self._mic_stream = None

                self.clock.start()
                self._running = True
                self._remote_stream.start_stream()
                if self._mic_stream is not None:
                    self._mic_stream.start_stream()

                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop,
                    name="meeting-audio-watchdog",
                    daemon=True,
                )
                self._watchdog_thread.start()
                return self.actual_audio_mode
            except Exception:
                self._cleanup_on_start_failure()
                raise

    def _cleanup_on_start_failure(self) -> None:
        self._running = False
        self._stop_event.set()
        for stream_attr in ("_remote_stream", "_mic_stream"):
            stream = getattr(self, stream_attr, None)
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
                setattr(self, stream_attr, None)
        for writer_attr in ("_remote_writer", "_mic_writer"):
            writer = getattr(self, writer_attr, None)
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
                setattr(self, writer_attr, None)
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def pause(self) -> float:
        """暂停音频写入并对齐暂停时刻前的静音间隙。"""
        with self._state_lock:
            if not self._running or self._paused:
                return self.clock.elapsed()
            elapsed = self.clock.pause()
            self._paused = True
            if self._remote_writer is not None:
                self._remote_writer.pad_silence_to(elapsed, threshold_sec=0.0)
            if self._mic_writer is not None:
                self._mic_writer.pad_silence_to(elapsed, threshold_sec=0.0)
            return elapsed

    def resume(self) -> float:
        """从暂停状态恢复音频写入。"""
        with self._state_lock:
            if not self._running or not self._paused:
                return self.clock.elapsed()
            elapsed = self.clock.resume()
            self._paused = False
            return elapsed

    def stop_streams(self) -> StoppedAudioTracks:
        """快速停止音频流、释放 WASAPI 硬件、补齐尾段静音并关闭临时 WAV（不执行 ffmpeg 转码）。"""
        with self._state_lock:
            if not self._running and self._remote_writer is None:
                raise RuntimeError("录音尚未启动或已停止。")

            final_duration = self.clock.stop()
            self._running = False
            self._paused = False
            self._stop_event.set()

            watchdog = self._watchdog_thread
            self._watchdog_thread = None

        if watchdog is not None and watchdog.is_alive():
            watchdog.join(timeout=3.0)

        with self._state_lock:
            for stream_attr in ("_remote_stream", "_mic_stream"):
                stream = getattr(self, stream_attr, None)
                if stream is not None:
                    try:
                        if stream.is_active():
                            stream.stop_stream()
                    except Exception:
                        pass
                    try:
                        stream.close()
                    except Exception:
                        pass
                    setattr(self, stream_attr, None)

            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

            remote_padded_sec = 0.0
            mic_padded_sec = 0.0

            if self._remote_writer is not None:
                self._remote_writer.pad_silence_to(final_duration, threshold_sec=0.0)
                remote_padded_sec = round(
                    self._remote_writer.padded_frames / self._remote_writer.sample_rate, 3
                )
                self._remote_writer.close()
                self._remote_writer = None

            has_mic = self._mic_writer is not None
            if self._mic_writer is not None:
                self._mic_writer.pad_silence_to(final_duration, threshold_sec=0.0)
                mic_padded_sec = round(
                    self._mic_writer.padded_frames / self._mic_writer.sample_rate, 3
                )
                self._mic_writer.close()
                self._mic_writer = None

            mic_wav_path = self._mic_wav_path if (has_mic and self._mic_wav_path.is_file()) else None

            return StoppedAudioTracks(
                duration_sec=round(final_duration, 2),
                audio_mode=self.actual_audio_mode,
                output_dir=self.output_dir,
                ffmpeg_path=self.ffmpeg_path,
                remote_wav_path=self._remote_wav_path,
                mic_wav_path=mic_wav_path,
                remote_device=self._remote_device_name,
                mic_device=self._mic_device_name,
                remote_padded_sec=remote_padded_sec,
                mic_padded_sec=mic_padded_sec,
            )

    def stop(self) -> AudioCaptureResult:
        """停止采集、精确补齐尾段静音、转码 Opus 并清理临时 WAV 文件。"""
        return finalize_stopped_audio(self.stop_streams())
