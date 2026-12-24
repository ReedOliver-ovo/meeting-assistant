"""实时会议录制会话编排与命令行交互模式。"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from meeting_assistant.audio_capture import (
    AudioCaptureMode,
    AudioCaptureResult,
    DualTrackAudioRecorder,
    SessionClock,
    StoppedAudioTracks,
    finalize_stopped_audio,
    transcode_pcm_bytes_to_opus,
)
from meeting_assistant.bundle import (
    AudioFiles,
    FrameEntry,
    MarkEntry,
    MeetingBundle,
    MeetingMeta,
    now_iso,
    sanitize_title_suffix,
)
from meeting_assistant.config import (
    AppConfig,
    get_gemini_api_key,
    redact_secret,
    resolve_local_models_dir,
    resolve_minutes_delivery,
)
from meeting_assistant.frame_dedup import KeyframeDeduplicator
from meeting_assistant.local_speech import (
    find_best_split_point,
    get_local_speech_runtime,
    is_sherpa_available,
    pcm_bytes_to_float32_16k,
    resolve_model_artifact,
)
from meeting_assistant.minutes_generator import generate_minutes
from meeting_assistant.timeline_merger import format_mmss
from meeting_assistant.transcriber import (
    ChunkPlan,
    _load_glossary_text,
    compute_chunk_window,
    transcribe_bundle,
    transcribe_live_mic_window,
    transcribe_live_remote_window,
)
from meeting_assistant.window_capture import ScreenWindowCapturer

SessionState = Literal["idle", "recording", "paused", "stopping", "stopped"]


@dataclass
class PendingFinalization:
    """已停止采集并释放硬件、等待后台压码/转写/触发的独立录制会话快照。"""

    bundle: MeetingBundle
    meta: MeetingMeta
    stopped_audio: StoppedAudioTracks | None
    config: AppConfig
    frame_count: int
    mark_count: int
    audio_result: AudioCaptureResult | None = None
    inflight_live_futures: tuple[Future[Any], ...] = ()
    live_executor: ThreadPoolExecutor | None = None


def _drain_live_futures(pending: PendingFinalization, *, wait: bool) -> None:
    """等待在途实时预解析窗口落盘完成（单窗容错）并安全关闭实时线程池。"""
    try:
        if wait and pending.inflight_live_futures:
            for fut in pending.inflight_live_futures:
                try:
                    fut.result()
                except Exception as exc:
                    safe_err = redact_secret(str(exc))
                    print(
                        f"[record] 警告：在途实时预解析窗口异常（将由收尾转写补全）：{safe_err}",
                        file=sys.stderr,
                    )
    finally:
        if pending.live_executor is not None:
            try:
                pending.live_executor.shutdown(wait=False)
            except Exception:
                pass


def process_pending_recording(
    pending: PendingFinalization,
    *,
    auto_transcribe: bool = True,
    auto_trigger: bool = True,
    auto_minutes: bool = True,
    on_stage: Callable[[str], None] | None = None,
) -> Path:
    """在后台完成停录后的 Opus 压码、等待在途实时预解析落盘、转写与本地纪要生成/Orca 触发。"""
    live_drained = False
    try:
        if on_stage is not None:
            on_stage("encoding")

        if pending.audio_result is not None:
            audio_result = pending.audio_result
        else:
            if pending.stopped_audio is None:
                raise RuntimeError("缺少待转码的音轨快照，无法封装录音。")
            audio_result = finalize_stopped_audio(pending.stopped_audio)

        pending.meta.duration_sec = round(float(audio_result.duration_sec), 2)
        pending.meta.audio_mode = audio_result.audio_mode
        pending.meta.audio_files = AudioFiles(
            remote=audio_result.remote_file,
            mic=audio_result.mic_file,
            mix=None,
        )
        pending.bundle.write_meta(pending.meta)

        pending.bundle.write_status(
            "imported",
            error=None,
            stats={
                "duration_sec": pending.meta.duration_sec,
                "audio_mode": audio_result.audio_mode,
                "keyframe_count": len(pending.meta.frames),
                "mark_count": len(pending.meta.marks),
                "remote_device": audio_result.remote_device,
                "mic_device": audio_result.mic_device,
                "remote_padded_sec": audio_result.remote_padded_sec,
                "mic_padded_sec": audio_result.mic_padded_sec,
            },
        )

        bundle_root = pending.bundle.root

        if auto_transcribe:
            if on_stage is not None:
                on_stage("transcribing")
            _drain_live_futures(pending, wait=True)
            live_drained = True
            transcribe_bundle(bundle_root, pending.config)

            delivery = resolve_minutes_delivery(pending.config)
            if delivery == "local" and auto_minutes:
                if on_stage is not None:
                    on_stage("generating_minutes")
                generate_minutes(bundle_root, pending.config)
                try:
                    cur_status = pending.bundle.read_status()
                    share_url = (cur_status.stats or {}).get("share_url", "") if cur_status else ""
                    if isinstance(share_url, str) and share_url.strip():
                        print(f"[record] 在线纪要分享链接：{share_url.strip()}")
                except Exception:
                    pass
            elif delivery == "orca" and auto_trigger:
                if on_stage is not None:
                    on_stage("triggering")
                from meeting_assistant.cli import trigger_orca_bot

                rc = trigger_orca_bot(pending.config)
                if rc != 0:
                    print(
                        f"[record] 警告：Orca Automation 触发返回非零退出码（{rc}），"
                        f"数据包已安全保存在：{bundle_root}",
                        file=sys.stderr,
                    )
        else:
            _drain_live_futures(pending, wait=False)
            live_drained = True

        return bundle_root
    finally:
        if not live_drained:
            _drain_live_futures(pending, wait=False)


def _build_live_bundle_dir(records_root: Path, title: str = "") -> Path:
    """生成形如 YYYY-MM-DD_HH-MM-SS[_sanitized_title] 的唯一会议数据包目录。"""
    prefix = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_title = sanitize_title_suffix(title) if title.strip() else ""
    base_name = f"{prefix}_{safe_title}" if safe_title else prefix
    candidate = records_root / base_name
    suffix = 1
    while candidate.exists():
        candidate = records_root / f"{base_name}_{suffix}"
        suffix += 1
    return candidate


class LiveRecordingSession:
    """协调 WASAPI 双轨录音、定时窗口/屏幕抽帧、人工打标、停录转写与 Orca 触发。"""

    def __init__(
        self,
        config: AppConfig,
        *,
        audio_mode: AudioCaptureMode | None = None,
        capture_target: str | None = None,
        capturer: ScreenWindowCapturer | None = None,
        clock: SessionClock | None = None,
        audio_recorder_factory: Callable[..., DualTrackAudioRecorder] | None = None,
        live_transcribe_enabled: bool | None = None,
        live_buffer_sec: float = 3.0,
        live_poll_interval_sec: float = 1.0,
        on_live_progress: Callable[[int, int, int], None] | None = None,
    ) -> None:
        self.config = config
        self._requested_audio_mode: AudioCaptureMode = audio_mode or config.capture.audio_mode
        self._actual_audio_mode: AudioCaptureMode = self._requested_audio_mode
        initial_target = (
            capture_target if capture_target is not None else config.capture.capture_target
        )
        self._capturer = capturer or ScreenWindowCapturer(capture_target=initial_target)
        self.clock = clock or SessionClock()
        self._audio_recorder_factory = audio_recorder_factory or DualTrackAudioRecorder

        self._live_transcribe_enabled: bool = (
            bool(config.transcribe.live_transcribe_enabled)
            if live_transcribe_enabled is None
            else bool(live_transcribe_enabled)
        )
        self._live_buffer_sec: float = max(0.0, float(live_buffer_sec))
        self._live_poll_interval_sec: float = max(0.02, float(live_poll_interval_sec))
        self._on_live_progress: Callable[[int, int, int], None] | None = on_live_progress

        self._state_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._live_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sample_thread: threading.Thread | None = None

        self._state: SessionState = "idle"
        self._bundle: MeetingBundle | None = None
        self._meta: MeetingMeta | None = None
        self._dedup: KeyframeDeduplicator | None = None
        self._audio: DualTrackAudioRecorder | None = None
        self._marks: list[MarkEntry] = []
        self._last_capture_source: str = ""
        self._last_window_title: str = ""
        self._last_monitor_label: str = ""

        self._live_completed: int = 0
        self._live_inflight: int = 0
        self._live_failed: int = 0
        self._live_next_index: int = 0
        self._live_cursor_start: float = 0.0
        self._live_glossary_text: str = ""
        self._live_api_key: str = ""
        self._live_executor: ThreadPoolExecutor | None = None
        self._live_monitor_thread: threading.Thread | None = None
        self._live_futures: list[Future[Any]] = []

    @property
    def state(self) -> SessionState:
        with self._state_lock:
            return self._state

    @property
    def elapsed_sec(self) -> float:
        return self.clock.elapsed()

    @property
    def bundle(self) -> MeetingBundle | None:
        return self._bundle

    @property
    def audio_mode(self) -> AudioCaptureMode:
        return self._actual_audio_mode

    @property
    def frame_count(self) -> int:
        with self._frame_lock:
            return len(self._dedup.frames) if self._dedup is not None else 0

    @property
    def mark_count(self) -> int:
        with self._frame_lock:
            return len(self._marks)

    @property
    def last_capture_source(self) -> str:
        return self._last_capture_source

    @property
    def last_window_title(self) -> str:
        return self._last_window_title

    @property
    def last_monitor_label(self) -> str:
        return self._last_monitor_label

    @property
    def capture_target(self) -> str:
        return str(getattr(self._capturer, "capture_target", "auto"))

    @property
    def live_completed_chunks(self) -> int:
        with self._live_lock:
            return self._live_completed

    @property
    def live_inflight_chunks(self) -> int:
        with self._live_lock:
            return self._live_inflight

    @property
    def live_failed_chunks(self) -> int:
        with self._live_lock:
            return self._live_failed

    def _notify_live_progress(self, completed: int, inflight: int, failed: int) -> None:
        with self._live_lock:
            cb = self._on_live_progress
        if cb is None:
            return
        try:
            cb(completed, inflight, failed)
        except Exception as exc:
            print(f"[record] 警告：实时预解析进度回调异常：{exc}", file=sys.stderr)

    def _run_live_window(
        self,
        *,
        plan: ChunkPlan,
        bundle: MeetingBundle,
        remote_snap: tuple[bytes, int, int],
        mic_snap: tuple[bytes, int, int] | None,
        frames_snapshot: list[FrameEntry],
    ) -> None:
        remote_pcm, r_sr, r_ch = remote_snap
        succeeded = False
        try:
            bundle.ensure_dirs()
            chunk_audio_path = bundle.chunks_dir / f"audio_chunk_{plan.index:03d}.ogg"
            transcode_pcm_bytes_to_opus(
                remote_pcm,
                sample_rate=r_sr,
                channels=r_ch,
                opus_path=chunk_audio_path,
                ffmpeg_path=self.config.paths.ffmpeg_path,
            )
            transcribe_live_remote_window(
                plan=plan,
                bundle=bundle,
                frames=frames_snapshot,
                chunk_audio_path=chunk_audio_path,
                glossary_text=self._live_glossary_text,
                config=self.config,
                api_key=self._live_api_key,
            )

            if mic_snap is not None:
                mic_pcm, m_sr, m_ch = mic_snap
                if mic_pcm and m_sr > 0 and m_ch > 0:
                    mic_audio_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}.ogg"
                    transcode_pcm_bytes_to_opus(
                        mic_pcm,
                        sample_rate=m_sr,
                        channels=m_ch,
                        opus_path=mic_audio_path,
                        ffmpeg_path=self.config.paths.ffmpeg_path,
                    )
                    transcribe_live_mic_window(
                        plan=plan,
                        bundle=bundle,
                        window_audio_path=mic_audio_path,
                        glossary_text=self._live_glossary_text,
                        config=self.config,
                        api_key=self._live_api_key,
                    )
            succeeded = True
        except Exception as exc:
            safe_err = redact_secret(str(exc), self._live_api_key)
            print(
                f"[record] 警告：实时预解析切片 #{plan.index} 失败（散会收尾时将自动补转）：{safe_err}",
                file=sys.stderr,
            )
        finally:
            with self._live_lock:
                if succeeded:
                    self._live_completed += 1
                else:
                    self._live_failed += 1
                self._live_inflight = max(0, self._live_inflight - 1)
                c, i, f = self._live_completed, self._live_inflight, self._live_failed
            self._notify_live_progress(c, i, f)

    def _is_live_vad_available(self) -> bool:
        ls = self.config.local_speech
        if not (ls.enabled and ls.vad_enabled):
            return False
        if not is_sherpa_available():
            return False
        models_dir = resolve_local_models_dir(self.config)
        return resolve_model_artifact(models_dir, "silero_vad") is not None

    def _live_monitor_loop(self) -> None:
        chunk_dur = float(self.config.transcribe.chunk_duration_sec)
        chunk_overlap = float(self.config.transcribe.chunk_overlap_sec)
        use_vad_split = self._is_live_vad_available()
        while not self._stop_event.wait(self._live_poll_interval_sec):
            if self._stop_event.is_set():
                break
            audio = self._audio
            bundle = self._bundle
            executor = self._live_executor
            if audio is None or bundle is None or executor is None:
                break
            try:
                written = float(audio.get_written_duration_sec())
            except Exception:
                continue

            while not self._stop_event.is_set():
                if use_vad_split:
                    start = float(self._live_cursor_start)
                    target_end = start + chunk_dur
                    if written < target_end + 15.0 + self._live_buffer_sec:
                        break
                    search_start = max(start, target_end - 20.0)
                    search_end = target_end + 15.0
                    actual_end = target_end
                    try:
                        probe_pcm, p_sr, p_ch = audio.read_remote_pcm_range(
                            search_start, search_end
                        )
                        if probe_pcm and p_sr > 0 and p_ch > 0:
                            probe_samples = pcm_bytes_to_float32_16k(
                                probe_pcm,
                                p_sr,
                                p_ch,
                                self.config.paths.ffmpeg_path,
                            )
                            rel_speech = get_local_speech_runtime().detect_speech(
                                probe_samples,
                                self.config,
                                pad_sec=0.25,
                                merge_gap_sec=0.8,
                                max_segment_sec=25.0,
                            )
                            abs_speech = [
                                (search_start + s, search_start + e) for s, e in rel_speech
                            ]
                            cand_end = find_best_split_point(
                                abs_speech,
                                target_end,
                                search_before_sec=20.0,
                                search_after_sec=15.0,
                                total_duration=search_end,
                            )
                            actual_end = max(start + 1.0, min(cand_end, search_end))
                    except Exception as exc:
                        print(
                            f"[record] 警告：实时窗口 #{self._live_next_index} Silero VAD 停顿检测失败，"
                            f"回退至固定切点：{exc}",
                            file=sys.stderr,
                        )
                        actual_end = target_end
                    plan = ChunkPlan(
                        index=self._live_next_index,
                        start_sec=round(start, 2),
                        end_sec=round(actual_end, 2),
                    )
                else:
                    plan = compute_chunk_window(
                        self._live_next_index,
                        chunk_duration_sec=chunk_dur,
                        chunk_overlap_sec=chunk_overlap,
                    )
                    if written < plan.end_sec + self._live_buffer_sec:
                        break

                try:
                    remote_pcm, r_sr, r_ch = audio.read_remote_pcm_range(
                        plan.start_sec, plan.end_sec
                    )
                except Exception as exc:
                    print(
                        f"[record] 警告：读取远端实时窗口 #{plan.index} PCM 失败：{exc}",
                        file=sys.stderr,
                    )
                    break

                if not remote_pcm or r_sr <= 0 or r_ch <= 0:
                    break

                mic_snap: tuple[bytes, int, int] | None = None
                read_mic_fn = getattr(audio, "read_mic_pcm_range", None)
                if callable(read_mic_fn):
                    try:
                        mic_snap = read_mic_fn(plan.start_sec, plan.end_sec)
                    except Exception as exc:
                        print(
                            f"[record] 警告：读取麦克风实时窗口 #{plan.index} PCM 失败：{exc}",
                            file=sys.stderr,
                        )
                        mic_snap = None

                with self._frame_lock:
                    frames_snapshot = (
                        list(self._dedup.frames) if self._dedup is not None else []
                    )

                self._live_next_index += 1
                if use_vad_split:
                    self._live_cursor_start = round(
                        max(plan.start_sec + 1.0, plan.end_sec - chunk_overlap), 2
                    )
                with self._live_lock:
                    self._live_inflight += 1
                    c, i, f = self._live_completed, self._live_inflight, self._live_failed
                self._notify_live_progress(c, i, f)

                try:
                    fut = executor.submit(
                        self._run_live_window,
                        plan=plan,
                        bundle=bundle,
                        remote_snap=(remote_pcm, r_sr, r_ch),
                        mic_snap=mic_snap,
                        frames_snapshot=frames_snapshot,
                    )
                except Exception as exc:
                    safe_err = redact_secret(str(exc), self._live_api_key)
                    print(
                        f"[record] 警告：提交实时预解析窗口 #{plan.index} 失败：{safe_err}",
                        file=sys.stderr,
                    )
                    with self._live_lock:
                        self._live_failed += 1
                        self._live_inflight = max(0, self._live_inflight - 1)
                        c, i, f = self._live_completed, self._live_inflight, self._live_failed
                    self._notify_live_progress(c, i, f)
                    break

                with self._live_lock:
                    self._live_futures = [ft for ft in self._live_futures if not ft.done()]
                    self._live_futures.append(fut)

    def set_capture_target(self, target: str) -> str:
        """线程安全地热切换当前录制会话的截屏目标，不中断录音。"""
        if hasattr(self._capturer, "set_target"):
            updated = str(self._capturer.set_target(target))
        else:
            updated = (target or "").strip() or "auto"
        print(f"[record] 已热切换截屏目标：{updated}")
        return updated

    def _sync_meta_locked(self) -> None:
        """在持有 _frame_lock 时将最新 frames / marks 刷新到 meta.json。"""
        if self._bundle is None or self._meta is None or self._dedup is None:
            return
        self._meta.frames = self._dedup.frames
        self._meta.marks = list(self._marks)
        self._meta.duration_sec = round(self.clock.elapsed(), 2)
        self._bundle.write_meta(self._meta)

    def _sample_once(self) -> FrameEntry | None:
        if self.state != "recording":
            return None
        try:
            cap = self._capturer.capture_with_meta()
        except Exception as exc:
            print(f"[record] 警告：画面采集失败（{exc}）", file=sys.stderr)
            return None

        self._last_capture_source = cap.source
        self._last_window_title = cap.window_title
        self._last_monitor_label = getattr(cap, "monitor_label", "")

        with self._frame_lock:
            if self._state != "recording" or self._dedup is None:
                return None
            elapsed = self.clock.elapsed()
            entry = self._dedup.feed(cap.image, elapsed, is_mark=False)
            if entry is not None:
                self._sync_meta_locked()
            return entry

    def _sample_loop(self) -> None:
        interval = max(0.2, float(self.config.capture.frame_sample_interval_sec))
        # 启动后立即采集初始基准帧
        self._sample_once()
        while not self._stop_event.wait(interval):
            if self.state == "recording":
                self._sample_once()

    def start(self, title: str = "", audio_mode: AudioCaptureMode | None = None) -> MeetingBundle:
        """创建会议数据包目录，启动双轨录音与后台定时抽帧线程。"""
        with self._state_lock:
            if self._state in ("recording", "paused", "stopping"):
                raise RuntimeError(f"当前会话状态为 {self._state}，无法重复启动录制。")

            if audio_mode is not None:
                self._requested_audio_mode = audio_mode

            records_root = self.config.paths.records_root
            records_root.mkdir(parents=True, exist_ok=True)
            bundle_dir = _build_live_bundle_dir(records_root, title=title)
            bundle = MeetingBundle(bundle_dir)
            bundle.ensure_dirs()

            self._bundle = bundle
            self._marks = []
            self._stop_event.clear()

            self._dedup = KeyframeDeduplicator(
                bundle.frames_dir,
                frame_stabilize_sec=self.config.capture.frame_stabilize_sec,
                frame_min_gap_sec=self.config.capture.frame_min_gap_sec,
                frame_diff_threshold=self.config.capture.frame_diff_threshold,
                frame_max_width=self.config.capture.frame_max_width,
                frame_webp_quality=self.config.capture.frame_webp_quality,
            )

            self.clock.start()
            audio = self._audio_recorder_factory(
                bundle.root,
                ffmpeg_path=self.config.paths.ffmpeg_path,
                audio_mode=self._requested_audio_mode,
                clock=self.clock,
            )
            try:
                actual_mode = audio.start()
            except Exception:
                self.clock.stop()
                self._bundle = None
                self._dedup = None
                raise

            self._audio = audio
            self._actual_audio_mode = actual_mode
            self._meta = MeetingMeta(
                meeting_id=bundle.root.name,
                title=title.strip(),
                created_at=now_iso(),
                duration_sec=0.0,
                source_type="live",
                source_path="",
                audio_mode=actual_mode,
                audio_files=AudioFiles(),
                chunk_duration_sec=float(self.config.transcribe.chunk_duration_sec),
                chunk_overlap_sec=float(self.config.transcribe.chunk_overlap_sec),
                marks=[],
                frames=[],
            )
            bundle.write_meta(self._meta)
            bundle.write_status(
                "recording",
                error=None,
                stats={
                    "audio_mode": actual_mode,
                    "remote_device": audio.remote_device_name,
                    "mic_device": audio.mic_device_name,
                },
            )

            with self._live_lock:
                self._live_completed = 0
                self._live_inflight = 0
                self._live_failed = 0
                self._live_next_index = 0
                self._live_cursor_start = 0.0
                self._live_futures = []
                self._live_executor = None
                self._live_monitor_thread = None
                self._live_glossary_text = ""
                self._live_api_key = ""

            self._state = "recording"
            self._sample_thread = threading.Thread(
                target=self._sample_loop,
                name="meeting-frame-sampler",
                daemon=True,
            )
            self._sample_thread.start()

            if (
                self._live_transcribe_enabled
                and callable(getattr(audio, "get_written_duration_sec", None))
                and callable(getattr(audio, "read_remote_pcm_range", None))
            ):
                is_local_only_live = (
                    self.config.local_speech.enabled
                    and self.config.local_speech.asr_enabled
                    and self.config.local_speech.asr_fusion_mode == "local_only"
                )
                live_ready = False
                api_key = ""
                if is_local_only_live:
                    live_ready = True
                else:
                    try:
                        api_key = get_gemini_api_key()
                        live_ready = True
                    except Exception as exc:
                        print(
                            f"[record] 警告：跳过会议中实时预解析（{exc}），停录后再按配置处理。",
                            file=sys.stderr,
                        )
                if live_ready:
                    self._live_api_key = api_key
                    self._live_glossary_text = _load_glossary_text(self.config.paths.glossary_path)
                    self._live_executor = ThreadPoolExecutor(
                        max_workers=2,
                        thread_name_prefix="meeting-live-tx",
                    )
                    self._live_monitor_thread = threading.Thread(
                        target=self._live_monitor_loop,
                        name="meeting-live-monitor",
                        daemon=True,
                    )
                    self._live_monitor_thread.start()

            return bundle

    def mark(self, note: str = "") -> FrameEntry | None:
        """线程安全地立即抓取当前画面作为重点标记帧，并同步更新 meta.json。"""
        if self.state not in ("recording", "paused"):
            return None

        cap = self._capturer.capture_with_meta()
        self._last_capture_source = cap.source
        self._last_window_title = cap.window_title
        self._last_monitor_label = getattr(cap, "monitor_label", "")

        with self._frame_lock:
            if self._state not in ("recording", "paused") or self._dedup is None:
                return None
            elapsed = round(self.clock.elapsed(), 2)
            entry = self._dedup.feed(cap.image, elapsed, is_mark=True)
            mark_item = MarkEntry(
                offset_sec=elapsed,
                note=note.strip(),
                frame_file=entry.file if entry is not None else "",
            )
            self._marks.append(mark_item)
            self._sync_meta_locked()
            return entry

    def pause(self) -> float:
        """暂停计时、音频写入与定时抽帧。"""
        with self._state_lock:
            if self._state != "recording":
                return self.clock.elapsed()
            self._state = "paused"
            if self._audio is not None:
                return self._audio.pause()
            return self.clock.pause()

    def resume(self) -> float:
        """从暂停恢复计时、音频写入与定时抽帧。"""
        with self._state_lock:
            if self._state != "paused":
                return self.clock.elapsed()
            if self._audio is not None:
                elapsed = self._audio.resume()
            else:
                elapsed = self.clock.resume()
            self._state = "recording"
            return elapsed

    def stop_capture(self) -> PendingFinalization:
        """快速停止抽帧与音频流、释放 WASAPI 硬件并保存快照，交由后台执行压码与转写。"""
        with self._state_lock:
            if self._state not in ("recording", "paused"):
                raise RuntimeError("当前没有正在进行的录制会话。")

            self._state = "stopping"
            self.clock.stop()
            self._stop_event.set()
            sample_thread = self._sample_thread
            self._sample_thread = None
            live_monitor_thread = self._live_monitor_thread
            self._live_monitor_thread = None

        if sample_thread is not None and sample_thread.is_alive():
            sample_thread.join(timeout=5.0)

        if live_monitor_thread is not None and live_monitor_thread.is_alive():
            live_monitor_thread.join(timeout=2.0)

        with self._live_lock:
            inflight_live_futures = tuple(ft for ft in self._live_futures if not ft.done())
            live_executor = self._live_executor
            self._live_futures = []
            self._live_executor = None
            self._on_live_progress = None

        with self._frame_lock:
            if self._dedup is not None:
                self._dedup.flush()

        if self._audio is None or self._bundle is None or self._meta is None or self._dedup is None:
            if live_executor is not None:
                live_executor.shutdown(wait=False)
            raise RuntimeError("录制会话内部状态不完整，无法正常收尾。")

        stopped_audio: StoppedAudioTracks | None = None
        pre_finalized: AudioCaptureResult | None = None
        if hasattr(self._audio, "stop_streams"):
            stopped_audio = self._audio.stop_streams()
            self._actual_audio_mode = stopped_audio.audio_mode
            duration_sec = stopped_audio.duration_sec
        else:
            pre_finalized = self._audio.stop()
            self._actual_audio_mode = pre_finalized.audio_mode
            duration_sec = pre_finalized.duration_sec

        with self._frame_lock:
            self._meta.duration_sec = round(float(duration_sec), 2)
            self._meta.audio_mode = self._actual_audio_mode
            self._meta.frames = self._dedup.frames
            self._meta.marks = list(self._marks)
            self._bundle.write_meta(self._meta)
            frame_count = len(self._meta.frames)
            mark_count = len(self._meta.marks)

        with self._state_lock:
            self._state = "stopped"

        return PendingFinalization(
            bundle=self._bundle,
            meta=self._meta,
            stopped_audio=stopped_audio,
            config=self.config,
            frame_count=frame_count,
            mark_count=mark_count,
            audio_result=pre_finalized,
            inflight_live_futures=inflight_live_futures,
            live_executor=live_executor,
        )

    def stop(
        self,
        *,
        auto_transcribe: bool = True,
        auto_trigger: bool = True,
        auto_minutes: bool = True,
    ) -> Path:
        """停止录制与抽帧、转码压缩音轨、写入最终数据包，并按需执行转写与纪要生成/Orca 触发。"""
        with self._state_lock:
            if self._state not in ("recording", "paused"):
                if self._bundle is not None:
                    return self._bundle.root
                raise RuntimeError("当前没有正在进行的录制会话。")

        pending = self.stop_capture()
        return process_pending_recording(
            pending,
            auto_transcribe=auto_transcribe,
            auto_trigger=auto_trigger,
            auto_minutes=auto_minutes,
        )


def run_cli(args: argparse.Namespace, config: AppConfig) -> int:
    """`meeting-assistant record` 命令入口。"""
    title: str = getattr(args, "title", "") or ""
    duration: float | None = getattr(args, "duration", None)
    audio_mode: AudioCaptureMode | None = getattr(args, "audio_mode", None)
    auto_transcribe = not bool(getattr(args, "no_transcribe", False))
    auto_trigger = not bool(getattr(args, "no_trigger", False))
    auto_minutes = not bool(getattr(args, "no_minutes", False))

    session = LiveRecordingSession(
        config,
        audio_mode=audio_mode,
        live_transcribe_enabled=False if not auto_transcribe else None,
    )
    bundle = session.start(title=title)
    print(f"[record] 已开始实时录制：{bundle.root}")
    print(f"[record] 音频模式：{session.audio_mode}")

    if duration is not None and duration > 0:
        print(f"[record] 定时录制 {duration:.1f} 秒后自动结束（按 Ctrl+C 可提前停止）...")
        try:
            deadline = time.monotonic() + float(duration)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))
        except KeyboardInterrupt:
            print("\n[record] 收到中断信号，正在安全结束录制...")
    else:
        print(
            "[record] 控制台指令：输入 m [可选备注] 回车打标截帧 | "
            "p 回车暂停/继续 | s 回车查看状态 | q 回车或 Ctrl+C 结束录制"
        )
        try:
            while True:
                raw = input("record> ").strip()
                if not raw:
                    continue
                lower = raw.lower()
                if lower in ("q", "quit", "stop", "exit"):
                    break
                if lower in ("p", "pause", "resume"):
                    if session.state == "recording":
                        sec = session.pause()
                        print(f"[record] 已暂停（累计有效时长 {format_mmss(sec)}）")
                    elif session.state == "paused":
                        sec = session.resume()
                        print(f"[record] 已继续录制（累计有效时长 {format_mmss(sec)}）")
                elif lower == "m" or lower.startswith("m "):
                    note = raw[1:].strip()
                    entry = session.mark(note=note)
                    if entry is not None:
                        print(
                            f"[record] 已打标 @ {format_mmss(entry.offset_sec)} -> "
                            f"{entry.file}" + (f"（{note}）" if note else "")
                        )
                elif lower in ("s", "status"):
                    print(
                        f"[record] 状态={session.state} | 时长={format_mmss(session.elapsed_sec)} | "
                        f"关键帧={session.frame_count} | 打标={session.mark_count} | "
                        f"画面源={session.last_capture_source or '-'}"
                    )
                else:
                    print("[record] 未知指令，请输入 m [备注] / p / s / q。")
        except (KeyboardInterrupt, EOFError):
            print("\n[record] 正在安全结束录制并封装音轨...")

    out_dir = session.stop(
        auto_transcribe=auto_transcribe,
        auto_trigger=auto_trigger,
        auto_minutes=auto_minutes,
    )
    print(
        f"[record] 录制已完成：{out_dir} "
        f"（有效时长 {format_mmss(session.elapsed_sec)}，关键帧 {session.frame_count} 张，打标 {session.mark_count} 次）"
    )
    return 0
