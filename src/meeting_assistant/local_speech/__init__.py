"""本地语音引擎统一入口：sherpa-onnx 可用性探测、进程级推理串行锁与空闲自动卸载。"""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from meeting_assistant.config import AppConfig, resolve_local_models_dir
from meeting_assistant.local_speech.asr import (
    LocalAsrSegment,
    WindowLocalAsrResult,
    create_offline_recognizer,
    format_asr_draft_for_prompt,
    transcribe_segments,
)
from meeting_assistant.local_speech.audio_io import (
    decode_audio_float32,
    extract_wav_clip,
    parse_timestamp_sec,
    pcm_bytes_to_float32_16k,
)
from meeting_assistant.local_speech.models import (
    MODEL_REGISTRY,
    ModelSpec,
    download_models,
    get_required_model_keys,
    inspect_models_status,
    resolve_model_artifact,
    safe_extract_tar_bz2,
)
from meeting_assistant.local_speech.speaker import (
    LocalSpeakerProfile,
    SpeakerSegment,
    VoiceprintStore,
    WindowSpeakerData,
    cluster_cross_chunk_speakers,
    create_embedding_extractor,
    create_speaker_diarizer,
    diarize_window,
    extract_speaker_embedding,
    propagate_screen_name_hints,
)
from meeting_assistant.local_speech.vad import (
    create_vad,
    detect_speech_segments,
    find_best_split_point,
    postprocess_speech_segments,
)


def is_sherpa_available() -> bool:
    """安全探测当前 Python 环境是否已安装 `sherpa-onnx` 可选依赖。"""
    try:
        import sherpa_onnx  # noqa: F401
    except Exception:
        return False
    return True


def get_sherpa_version() -> str | None:
    """返回已安装的 `sherpa-onnx` 版本号；未安装时返回 None。"""
    try:
        import sherpa_onnx
    except Exception:
        return None
    return str(getattr(sherpa_onnx, "__version__", "unknown"))


class LocalSpeechRuntime:
    """线程安全的本地语音推理运行时（单并发推理锁 + 模型缓存 + 空闲超时自动卸载）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vad_cache: dict[tuple[Any, ...], Any] = {}
        self._diarizer_cache: dict[tuple[Any, ...], Any] = {}
        self._extractor_cache: dict[tuple[Any, ...], Any] = {}
        self._asr_cache: dict[tuple[Any, ...], Any] = {}
        self._last_used_monotonic: float = 0.0
        self._idle_unload_sec: int = 0
        self._idle_timer: threading.Timer | None = None

    def _cancel_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _touch_and_schedule_idle_locked(self, idle_unload_sec: int) -> None:
        self._last_used_monotonic = time.monotonic()
        self._idle_unload_sec = max(0, int(idle_unload_sec))
        self._cancel_timer_locked()
        if self._idle_unload_sec <= 0:
            return
        timer = threading.Timer(float(self._idle_unload_sec), self._on_idle_timeout)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        with self._lock:
            if self._idle_unload_sec <= 0:
                return
            elapsed = time.monotonic() - self._last_used_monotonic
            if elapsed + 0.05 < float(self._idle_unload_sec):
                return
            self._clear_caches_locked()

    def _clear_caches_locked(self) -> None:
        self._cancel_timer_locked()
        had_models = bool(
            self._vad_cache
            or self._diarizer_cache
            or self._extractor_cache
            or self._asr_cache
        )
        self._vad_cache.clear()
        self._diarizer_cache.clear()
        self._extractor_cache.clear()
        self._asr_cache.clear()
        if had_models:
            gc.collect()

    def unload_all(self) -> None:
        """显式释放全部已缓存的 ONNX 模型实例并触发垃圾回收。"""
        with self._lock:
            self._clear_caches_locked()

    def loaded_model_keys(self) -> list[str]:
        """返回当前内存中已缓存的模型键列表（用于状态诊断与测试验证）。"""
        with self._lock:
            keys: list[str] = []
            for prefix, store in (
                ("vad", self._vad_cache),
                ("diarizer", self._diarizer_cache),
                ("extractor", self._extractor_cache),
                ("asr", self._asr_cache),
            ):
                for cache_key in store:
                    keys.append(f"{prefix}:{cache_key[0]}")
            return keys

    def _get_or_create_vad_locked(
        self,
        *,
        models_dir: Path,
        threshold: float,
        min_silence_sec: float,
        min_speech_sec: float,
        max_segment_sec: float,
        num_threads: int,
        provider: str,
        sample_rate: int = 16000,
    ) -> tuple[Any, Path]:
        art = resolve_model_artifact(models_dir, "silero_vad")
        if art is None:
            raise FileNotFoundError(
                f"未找到 Silero VAD 模型（目录：{models_dir}）；请先运行 `meeting-assistant speech download --only vad`。"
            )
        model_path = art["model"]
        cache_key = (
            "silero_vad",
            str(models_dir.resolve()),
            int(num_threads),
            str(provider),
            int(sample_rate),
            round(float(threshold), 4),
            round(float(min_silence_sec), 4),
            round(float(min_speech_sec), 4),
            round(float(max_segment_sec), 4),
        )
        vad = self._vad_cache.get(cache_key)
        if vad is None:
            vad = create_vad(
                model_path,
                sample_rate=sample_rate,
                threshold=threshold,
                min_silence_sec=min_silence_sec,
                min_speech_sec=min_speech_sec,
                max_segment_sec=max_segment_sec,
                num_threads=num_threads,
                provider=provider,
            )
            self._vad_cache[cache_key] = vad
        return vad, model_path

    def _get_or_create_extractor_locked(
        self,
        *,
        models_dir: Path,
        num_threads: int,
        provider: str,
    ) -> tuple[Any, Path]:
        art = resolve_model_artifact(models_dir, "speaker_embedding")
        if art is None:
            raise FileNotFoundError(
                f"未找到 CAM++ 声纹模型（目录：{models_dir}）；请先运行 `meeting-assistant speech download --only speaker`。"
            )
        emb_path = art["model"]
        cache_key = (
            "speaker_embedding",
            str(models_dir.resolve()),
            int(num_threads),
            str(provider),
        )
        extractor = self._extractor_cache.get(cache_key)
        if extractor is None:
            extractor = create_embedding_extractor(
                emb_path,
                num_threads=num_threads,
                provider=provider,
            )
            self._extractor_cache[cache_key] = extractor
        return extractor, emb_path

    def _get_or_create_diarizer_locked(
        self,
        *,
        models_dir: Path,
        cluster_threshold: float,
        num_threads: int,
        provider: str,
    ) -> tuple[Any, Path, Path]:
        seg_art = resolve_model_artifact(models_dir, "speaker_segmentation")
        emb_art = resolve_model_artifact(models_dir, "speaker_embedding")
        if seg_art is None or emb_art is None:
            raise FileNotFoundError(
                f"说话人分离模型不完整（目录：{models_dir}）；请先运行 `meeting-assistant speech download --only speaker`。"
            )
        seg_path = seg_art["model"]
        emb_path = emb_art["model"]
        cache_key = (
            "speaker_diarization",
            str(models_dir.resolve()),
            int(num_threads),
            str(provider),
            round(float(cluster_threshold), 4),
        )
        diarizer = self._diarizer_cache.get(cache_key)
        if diarizer is None:
            diarizer = create_speaker_diarizer(
                seg_path,
                emb_path,
                cluster_threshold=cluster_threshold,
                num_threads=num_threads,
                provider=provider,
            )
            self._diarizer_cache[cache_key] = diarizer
        return diarizer, seg_path, emb_path

    def _get_or_create_asr_locked(
        self,
        *,
        preset: str,
        models_dir: Path,
        num_threads: int,
        provider: str,
        glossary_text: str = "",
    ) -> Any:
        normalized = str(preset).strip().lower()
        glossary_key = glossary_text if normalized == "qwen3-asr" else ""
        cache_key = (
            normalized,
            str(models_dir.resolve()),
            int(num_threads),
            str(provider),
            glossary_key,
        )
        recognizer = self._asr_cache.get(cache_key)
        if recognizer is None:
            recognizer = create_offline_recognizer(
                normalized,
                models_dir,
                num_threads=num_threads,
                provider=provider,
                glossary_text=glossary_text,
            )
            self._asr_cache[cache_key] = recognizer
        return recognizer

    def detect_speech(
        self,
        samples: np.ndarray,
        config: AppConfig,
        *,
        sample_rate: int = 16000,
        pad_sec: float = 0.25,
        merge_gap_sec: float = 0.8,
        max_segment_sec: float = 25.0,
    ) -> list[tuple[float, float]]:
        """在进程串行锁保护下运行 Silero VAD 并复用缓存模型。"""
        ls = config.local_speech
        models_dir = resolve_local_models_dir(config)
        vad_threads = min(2, int(ls.num_threads))
        with self._lock:
            vad, model_path = self._get_or_create_vad_locked(
                models_dir=models_dir,
                threshold=ls.vad_threshold,
                min_silence_sec=ls.vad_min_silence_sec,
                min_speech_sec=ls.vad_min_speech_sec,
                max_segment_sec=max_segment_sec,
                num_threads=vad_threads,
                provider=ls.provider,
                sample_rate=sample_rate,
            )
            try:
                return detect_speech_segments(
                    samples,
                    sample_rate=sample_rate,
                    model_path=model_path,
                    threshold=ls.vad_threshold,
                    min_silence_sec=ls.vad_min_silence_sec,
                    min_speech_sec=ls.vad_min_speech_sec,
                    pad_sec=pad_sec,
                    merge_gap_sec=merge_gap_sec,
                    max_segment_sec=max_segment_sec,
                    num_threads=vad_threads,
                    provider=ls.provider,
                    vad=vad,
                )
            finally:
                self._touch_and_schedule_idle_locked(ls.idle_unload_sec)

    def extract_embedding(
        self,
        samples: np.ndarray,
        config: AppConfig,
        *,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """在进程串行锁保护下运行 CAM++ 声纹提取并复用缓存模型。"""
        ls = config.local_speech
        models_dir = resolve_local_models_dir(config)
        with self._lock:
            extractor, emb_path = self._get_or_create_extractor_locked(
                models_dir=models_dir,
                num_threads=ls.num_threads,
                provider=ls.provider,
            )
            try:
                return extract_speaker_embedding(
                    samples,
                    sample_rate=sample_rate,
                    extractor=extractor,
                    embedding_model_path=emb_path,
                    num_threads=ls.num_threads,
                    provider=ls.provider,
                )
            finally:
                self._touch_and_schedule_idle_locked(ls.idle_unload_sec)

    def diarize_window(
        self,
        samples: np.ndarray,
        config: AppConfig,
        *,
        chunk_index: int = 0,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        sample_rate: int = 16000,
        voiceprint_store: VoiceprintStore | None = None,
    ) -> WindowSpeakerData:
        """在进程串行锁保护下运行单窗说话人分离、声纹提取与花名册匹配。"""
        ls = config.local_speech
        models_dir = resolve_local_models_dir(config)
        with self._lock:
            diarizer, seg_path, emb_path = self._get_or_create_diarizer_locked(
                models_dir=models_dir,
                cluster_threshold=ls.speaker_cluster_threshold,
                num_threads=ls.num_threads,
                provider=ls.provider,
            )
            extractor, _ = self._get_or_create_extractor_locked(
                models_dir=models_dir,
                num_threads=ls.num_threads,
                provider=ls.provider,
            )
            try:
                return diarize_window(
                    samples,
                    chunk_index=chunk_index,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    sample_rate=sample_rate,
                    segmentation_model_path=seg_path,
                    embedding_model_path=emb_path,
                    cluster_threshold=ls.speaker_cluster_threshold,
                    voiceprint_store=voiceprint_store,
                    voiceprint_threshold=ls.voiceprint_threshold,
                    voiceprint_min_margin=ls.voiceprint_min_margin,
                    num_threads=ls.num_threads,
                    provider=ls.provider,
                    diarizer=diarizer,
                    extractor=extractor,
                )
            finally:
                self._touch_and_schedule_idle_locked(ls.idle_unload_sec)

    def transcribe_window(
        self,
        samples: np.ndarray,
        segments: Sequence[tuple[Any, ...]],
        config: AppConfig,
        *,
        chunk_index: int = 0,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        sample_rate: int = 16000,
        max_chunk_sec: float = 25.0,
        glossary_text: str = "",
        preset: str | None = None,
    ) -> WindowLocalAsrResult:
        """在进程串行锁保护下运行单窗本地离线 ASR 识别并复用缓存识别器。"""
        ls = config.local_speech
        chosen_preset = (preset or ls.asr_preset).strip().lower()
        models_dir = resolve_local_models_dir(config)
        duration = float(np.asarray(samples).size) / float(sample_rate) if sample_rate > 0 else 0.0
        win_end = float(end_sec) if end_sec is not None else float(start_sec) + duration

        with self._lock:
            recognizer = self._get_or_create_asr_locked(
                preset=chosen_preset,
                models_dir=models_dir,
                num_threads=ls.num_threads,
                provider=ls.provider,
                glossary_text=glossary_text,
            )
            try:
                asr_segments = transcribe_segments(
                    samples,
                    segments,
                    recognizer=recognizer,
                    sample_rate=sample_rate,
                    max_chunk_sec=max_chunk_sec,
                )
                return WindowLocalAsrResult(
                    chunk_index=chunk_index,
                    start_sec=round(float(start_sec), 3),
                    end_sec=round(win_end, 3),
                    preset=chosen_preset,
                    segments=asr_segments,
                )
            finally:
                self._touch_and_schedule_idle_locked(ls.idle_unload_sec)


_RUNTIME_SINGLETON: LocalSpeechRuntime | None = None
_RUNTIME_GUARD = threading.Lock()


def get_local_speech_runtime() -> LocalSpeechRuntime:
    """获取进程级单例 `LocalSpeechRuntime`。"""
    global _RUNTIME_SINGLETON
    if _RUNTIME_SINGLETON is None:
        with _RUNTIME_GUARD:
            if _RUNTIME_SINGLETON is None:
                _RUNTIME_SINGLETON = LocalSpeechRuntime()
    return _RUNTIME_SINGLETON


__all__ = [
    "LocalAsrSegment",
    "LocalSpeakerProfile",
    "LocalSpeechRuntime",
    "MODEL_REGISTRY",
    "ModelSpec",
    "SpeakerSegment",
    "VoiceprintStore",
    "WindowLocalAsrResult",
    "WindowSpeakerData",
    "cluster_cross_chunk_speakers",
    "create_embedding_extractor",
    "create_offline_recognizer",
    "create_speaker_diarizer",
    "create_vad",
    "decode_audio_float32",
    "detect_speech_segments",
    "diarize_window",
    "download_models",
    "extract_speaker_embedding",
    "extract_wav_clip",
    "find_best_split_point",
    "format_asr_draft_for_prompt",
    "get_local_speech_runtime",
    "get_required_model_keys",
    "get_sherpa_version",
    "inspect_models_status",
    "is_sherpa_available",
    "parse_timestamp_sec",
    "pcm_bytes_to_float32_16k",
    "postprocess_speech_segments",
    "propagate_screen_name_hints",
    "resolve_model_artifact",
    "safe_extract_tar_bz2",
    "transcribe_segments",
]
