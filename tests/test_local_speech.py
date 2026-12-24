"""Phase 1 本地语音引擎（local_speech）单元测试。"""

from __future__ import annotations

import io
import json
import math
import shutil
import tarfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from meeting_assistant.cli import main as cli_main
from meeting_assistant.config import (
    AppConfig,
    LocalSpeechConfig,
    load_config,
    resolve_local_models_dir,
    resolve_local_voices_dir,
)
from meeting_assistant.local_speech import (
    LocalAsrSegment,
    LocalSpeakerProfile,
    LocalSpeechRuntime,
    MODEL_REGISTRY,
    SpeakerSegment,
    VoiceprintStore,
    WindowSpeakerData,
    cluster_cross_chunk_speakers,
    decode_audio_float32,
    detect_speech_segments,
    diarize_window,
    download_models,
    extract_wav_clip,
    find_best_split_point,
    format_asr_draft_for_prompt,
    get_required_model_keys,
    inspect_models_status,
    parse_timestamp_sec,
    pcm_bytes_to_float32_16k,
    postprocess_speech_segments,
    propagate_screen_name_hints,
    resolve_model_artifact,
    safe_extract_tar_bz2,
    transcribe_segments,
)
from meeting_assistant.local_speech.asr import extract_hotwords_from_glossary


def _write_test_wav(path: Path, *, sample_rate: int = 16000, duration_sec: float = 1.0, freq: float = 440.0) -> Path:
    n_samples = int(sample_rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    wave_data = (0.4 * np.sin(2.0 * math.pi * freq * t) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(wave_data.tobytes())
    return path


def _make_tar_bz2(path: Path, entries: list[tuple[str, bytes | None, int, str]]) -> Path:
    """构造测试用 .tar.bz2 归档：entry=(name, data_or_None, tar_type, linkname)。"""
    with tarfile.open(path, "w:bz2") as tf:
        for name, data, tar_type, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.type = tar_type
            if linkname:
                info.linkname = linkname
            if data is not None and tar_type == tarfile.REGTYPE:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                tf.addfile(info)
    return path


# ---------------------------------------------------------------------------
# 1. 配置与环境变量覆盖测试
# ---------------------------------------------------------------------------


def test_local_speech_config_defaults_and_resolvers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "LOCAL_SPEECH_ENABLED",
        "LOCAL_SPEECH_ASR_FUSION_MODE",
        "LOCAL_SPEECH_ASR_PRESET",
        "LOCAL_SPEECH_PROVIDER",
        "LOCAL_SPEECH_NUM_THREADS",
        "LOCAL_SPEECH_MODELS_DIR",
        "LOCAL_SPEECH_VOICES_DIR",
    ):
        monkeypatch.delenv(env_key, raising=False)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[paths]\nrecords_root = "{tmp_path.as_posix()}/records"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.local_speech.enabled is False
    assert cfg.local_speech.vad_enabled is True
    assert cfg.local_speech.speaker_enabled is True
    assert cfg.local_speech.asr_enabled is True
    assert cfg.local_speech.asr_fusion_mode == "hybrid"
    assert cfg.local_speech.asr_preset == "firered-asr2-ctc"
    assert cfg.local_speech.provider == "cpu"
    assert cfg.local_speech.num_threads == 4
    assert cfg.local_speech.idle_unload_sec == 300
    assert cfg.local_speech.offline_fallback is True
    assert resolve_local_models_dir(cfg) == cfg.paths.records_root / "_config" / "models"
    assert resolve_local_voices_dir(cfg) == cfg.paths.records_root / "_config" / "voices"


def test_local_speech_env_overrides_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "[local_speech]\nenabled = false\nasr_preset = 'sense-voice'\nnum_threads = 2\n",
        encoding="utf-8",
    )
    custom_models = tmp_path / "custom_models"
    custom_voices = tmp_path / "custom_voices"

    monkeypatch.setenv("LOCAL_SPEECH_ENABLED", "true")
    monkeypatch.setenv("LOCAL_SPEECH_ASR_FUSION_MODE", "local_only")
    monkeypatch.setenv("LOCAL_SPEECH_ASR_PRESET", "paraformer-zh")
    monkeypatch.setenv("LOCAL_SPEECH_PROVIDER", "cuda")
    monkeypatch.setenv("LOCAL_SPEECH_NUM_THREADS", "8")
    monkeypatch.setenv("LOCAL_SPEECH_MODELS_DIR", str(custom_models))
    monkeypatch.setenv("LOCAL_SPEECH_VOICES_DIR", str(custom_voices))

    cfg = load_config(cfg_file)
    assert cfg.local_speech.enabled is True
    assert cfg.local_speech.asr_fusion_mode == "local_only"
    assert cfg.local_speech.asr_preset == "paraformer-zh"
    assert cfg.local_speech.provider == "cuda"
    assert cfg.local_speech.num_threads == 8
    assert resolve_local_models_dir(cfg) == custom_models
    assert resolve_local_voices_dir(cfg) == custom_voices

    # 空串不覆盖
    monkeypatch.setenv("LOCAL_SPEECH_ASR_PRESET", "")
    cfg2 = load_config(cfg_file)
    assert cfg2.local_speech.asr_preset == "sense-voice"

    # 非法枚举 / 线程数应报清晰中文 ValueError
    monkeypatch.setenv("LOCAL_SPEECH_ASR_PRESET", "bad-preset")
    with pytest.raises(ValueError, match="LOCAL_SPEECH_ASR_PRESET"):
        load_config(cfg_file)

    monkeypatch.setenv("LOCAL_SPEECH_ASR_PRESET", "firered-asr2-ctc")
    monkeypatch.setenv("LOCAL_SPEECH_NUM_THREADS", "99")
    with pytest.raises(ValueError, match="LOCAL_SPEECH_NUM_THREADS"):
        load_config(cfg_file)

    monkeypatch.setenv("LOCAL_SPEECH_NUM_THREADS", "4")
    monkeypatch.setenv("LOCAL_SPEECH_PROVIDER", "tpu")
    with pytest.raises(ValueError, match="LOCAL_SPEECH_PROVIDER"):
        load_config(cfg_file)


# ---------------------------------------------------------------------------
# 2. 模型注册表、产物解析、安全解压与下载测试
# ---------------------------------------------------------------------------


def test_model_registry_and_artifact_resolution(tmp_path: Path) -> None:
    assert len(MODEL_REGISTRY) == 7
    assert get_required_model_keys("firered-asr2-ctc") == [
        "silero_vad",
        "speaker_segmentation",
        "speaker_embedding",
        "asr:firered-asr2-ctc",
    ]
    assert get_required_model_keys("qwen3-asr", components={"asr"}) == ["asr:qwen3-asr"]

    with pytest.raises(ValueError):
        get_required_model_keys("unknown-preset")
    with pytest.raises(ValueError):
        get_required_model_keys("firered-asr2-ctc", components={"invalid"})

    # 模拟单文件 + int8/fp32 目录 + qwen3-asr 目录
    (tmp_path / "silero_vad_v5.onnx").write_bytes(b"vad")
    (tmp_path / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx").write_bytes(b"emb")

    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / "model.onnx").write_bytes(b"pyannote")

    asr_dir = tmp_path / "sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25"
    asr_dir.mkdir()
    (asr_dir / "model.int8.onnx").write_bytes(b"ctc")
    (asr_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")

    qwen_dir = tmp_path / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
    (qwen_dir / "tokenizer").mkdir(parents=True)
    (qwen_dir / "conv_frontend.onnx").write_bytes(b"cf")
    (qwen_dir / "encoder.int8.onnx").write_bytes(b"enc")
    (qwen_dir / "decoder.int8.onnx").write_bytes(b"dec")

    assert resolve_model_artifact(tmp_path, "silero_vad")["model"].name == "silero_vad_v5.onnx"
    assert resolve_model_artifact(tmp_path, "speaker_segmentation")["model"].name == "model.onnx"
    assert resolve_model_artifact(tmp_path, "asr:firered-asr2-ctc")["model"].name == "model.int8.onnx"
    qwen_art = resolve_model_artifact(tmp_path, "asr:qwen3-asr")
    assert qwen_art is not None
    assert qwen_art["tokenizer"].is_dir()

    status = inspect_models_status(tmp_path, "firered-asr2-ctc")
    assert all(item["ready"] for item in status.values())
    assert status["silero_vad"]["size_bytes"] == 3


def test_safe_extract_tar_bz2_blocks_attacks(tmp_path: Path) -> None:
    # 合法归档正常解压
    good_tar = _make_tar_bz2(
        tmp_path / "good.tar.bz2",
        [
            ("pkg", None, tarfile.DIRTYPE, ""),
            ("pkg/model.int8.onnx", b"onnx-bytes", tarfile.REGTYPE, ""),
        ],
    )
    out_good = tmp_path / "out_good"
    safe_extract_tar_bz2(good_tar, out_good)
    assert (out_good / "pkg" / "model.int8.onnx").read_bytes() == b"onnx-bytes"

    # 绝对路径攻击
    abs_tar = _make_tar_bz2(
        tmp_path / "abs.tar.bz2",
        [("/etc/passwd", b"x", tarfile.REGTYPE, "")],
    )
    with pytest.raises(ValueError, match="绝对路径"):
        safe_extract_tar_bz2(abs_tar, tmp_path / "out_abs")

    # 路径穿越攻击
    trav_tar = _make_tar_bz2(
        tmp_path / "trav.tar.bz2",
        [("pkg/../../escape.txt", b"x", tarfile.REGTYPE, "")],
    )
    with pytest.raises(ValueError, match="路径穿越"):
        safe_extract_tar_bz2(trav_tar, tmp_path / "out_trav")

    # 符号链接逃逸
    sym_tar = _make_tar_bz2(
        tmp_path / "sym.tar.bz2",
        [("pkg/link", None, tarfile.SYMTYPE, "../secret")],
    )
    with pytest.raises(ValueError, match="符号链接"):
        safe_extract_tar_bz2(sym_tar, tmp_path / "out_sym")

    # 硬链接逃逸
    lnk_tar = _make_tar_bz2(
        tmp_path / "lnk.tar.bz2",
        [("pkg/hard", None, tarfile.LNKTYPE, "target.txt")],
    )
    with pytest.raises(ValueError, match="符号链接/硬链接"):
        safe_extract_tar_bz2(lnk_tar, tmp_path / "out_lnk")

    # Windows 盘符路径拦截
    drive_tar = _make_tar_bz2(
        tmp_path / "drive.tar.bz2",
        [("C:/evil.txt", b"x", tarfile.REGTYPE, "")],
    )
    with pytest.raises(ValueError, match="盘符"):
        safe_extract_tar_bz2(drive_tar, tmp_path / "out_drive")


def test_download_models_stream_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive_bytes_path = _make_tar_bz2(
        tmp_path / "seg_src.tar.bz2",
        [
            ("sherpa-onnx-pyannote-segmentation-3-0", None, tarfile.DIRTYPE, ""),
            ("sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx", b"seg-data", tarfile.REGTYPE, ""),
        ],
    )
    archive_payload = archive_bytes_path.read_bytes()

    class _FakeResponse:
        def __init__(self, payload: bytes, fail_midway: bool = False) -> None:
            self._payload = payload
            self._fail = fail_midway
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 8192):
            if self._fail:
                yield b"partial"
                raise RuntimeError("network drop")
            for idx in range(0, len(self._payload), chunk_size):
                yield self._payload[idx : idx + chunk_size]

    call_urls: list[str] = []

    def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        call_urls.append(url)
        if url.endswith("silero_vad_v5.onnx"):
            return _FakeResponse(b"silero-vad-bytes")
        if url.endswith("sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"):
            return _FakeResponse(archive_payload)
        if url.endswith(".onnx"):
            return _FakeResponse(b"campplus-bytes")
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr("meeting_assistant.local_speech.models.requests.get", _fake_get)

    models_dir = tmp_path / "models"
    installed = download_models(models_dir, components={"vad", "speaker"})
    assert set(installed.keys()) == {"silero_vad", "speaker_segmentation", "speaker_embedding"}
    assert (models_dir / "silero_vad_v5.onnx").read_bytes() == b"silero-vad-bytes"
    assert (models_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.int8.onnx").read_bytes() == b"seg-data"
    assert len(call_urls) == 3

    # 再次调用不加 force 应跳过下载
    download_models(models_dir, components={"vad", "speaker"})
    assert len(call_urls) == 3

    # 下载失败时必须清理残留 .part 文件
    monkeypatch.setattr(
        "meeting_assistant.local_speech.models.requests.get",
        lambda url, **kw: _FakeResponse(b"xxx", fail_midway=True),
    )
    with pytest.raises(RuntimeError, match="network drop"):
        download_models(models_dir, components={"vad"}, force=True)
    assert list(models_dir.glob("*.part")) == []


# ---------------------------------------------------------------------------
# 3. 音频解码与时间戳解析测试
# ---------------------------------------------------------------------------


def test_parse_timestamp_sec() -> None:
    assert parse_timestamp_sec(12) == 12.0
    assert parse_timestamp_sec(85.5) == 85.5
    assert parse_timestamp_sec("85.5") == 85.5
    assert parse_timestamp_sec("01:25") == 85.0
    assert parse_timestamp_sec("01:25.5") == 85.5
    assert parse_timestamp_sec("01:02:03.25") == 3723.25

    for bad in ("", "-5", "01:60", "1:2:3:4", "abc", -1.0, True):
        with pytest.raises(ValueError):
            parse_timestamp_sec(bad)  # type: ignore[arg-type]


def test_audio_io_pcm_and_ffmpeg(tmp_path: Path) -> None:
    # 16kHz 双声道纯 numpy 快速通道
    stereo = np.array([16384, -16384, 32767, 32767], dtype="<i2").tobytes()
    out = pcm_bytes_to_float32_16k(stereo, sample_rate=16000, channels=2, ffmpeg_path=Path("ffmpeg"))
    assert out.dtype == np.float32
    assert out.shape == (2,)
    assert abs(float(out[0]) - 0.0) < 1e-4
    assert abs(float(out[1]) - (32767.0 / 32768.0)) < 1e-4

    assert pcm_bytes_to_float32_16k(b"", 16000, 1, Path("ffmpeg")).size == 0

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        src_wav = _write_test_wav(tmp_path / "tone.wav", sample_rate=16000, duration_sec=2.0)
        decoded = decode_audio_float32(src_wav, Path(ffmpeg_bin), start_sec=0.5, duration_sec=1.0)
        assert decoded.dtype == np.float32
        assert 15000 <= decoded.size <= 17000
        assert float(np.max(np.abs(decoded))) <= 1.0

        clip_wav = extract_wav_clip(
            src_wav,
            tmp_path / "clip.wav",
            Path(ffmpeg_bin),
            start_sec=0.2,
            end_sec=1.2,
        )
        assert clip_wav.is_file() and clip_wav.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 4. VAD 后处理、弹性静音切分与 flush 测试
# ---------------------------------------------------------------------------


def test_postprocess_speech_segments_and_split_point() -> None:
    # 扩边、合并短间隙、拆分超长段
    segs = postprocess_speech_segments(
        [(1.0, 2.0), (2.5, 4.0), (10.0, 42.0)],
        total_duration=45.0,
        pad_sec=0.25,
        merge_gap_sec=0.8,
        max_segment_sec=20.0,
    )
    assert segs[0] == (0.75, 4.25)
    # (9.75, 42.25) 长度 32.5s > 20s，应拆分为 2 段且每段 <= 20s
    assert len(segs) == 3
    for s, e in segs[1:]:
        assert (e - s) <= 20.001

    # 弹性窗选最长静音中点
    speech = [(0.0, 88.0), (88.6, 98.0), (104.0, 130.0)]
    split = find_best_split_point(
        speech,
        target_sec=100.0,
        search_before_sec=20.0,
        search_after_sec=15.0,
        total_duration=150.0,
    )
    # [98.0, 104.0] 静音长达 6s，中点 101.0 远优于 [88.0, 88.6]
    assert split == pytest.approx(101.0, abs=0.01)

    # 整窗静音直接返回 target_sec
    assert find_best_split_point([(0.0, 20.0), (200.0, 220.0)], target_sec=100.0) == 100.0

    # 全程连续说话但存在分段边界 -> 选最靠近 target 的分段边界
    continuous_with_boundary = [(0.0, 96.0), (96.0, 150.0)]
    assert find_best_split_point(continuous_with_boundary, target_sec=100.0) == 96.0

    # 单个 unbroken 连续段覆盖全窗 -> 回退到 target_sec
    assert find_best_split_point([(0.0, 200.0)], target_sec=100.0) == 100.0


def test_detect_speech_segments_calls_flush_for_tail(tmp_path: Path) -> None:
    class _FakeSeg:
        def __init__(self, start: int, length: int) -> None:
            self.start = start
            self.samples = [0.0] * length

    class _FakeVad:
        def __init__(self) -> None:
            self._queue: list[_FakeSeg] = []
            self.flushed = False
            self.reset_called = False
            self.fed_samples = 0

        def reset(self) -> None:
            self.reset_called = True
            self._queue.clear()

        def accept_waveform(self, chunk: np.ndarray) -> None:
            self.fed_samples += len(chunk)

        def flush(self) -> None:
            self.flushed = True
            self._queue.append(_FakeSeg(start=16000, length=16000))

        def empty(self) -> bool:
            return len(self._queue) == 0

        @property
        def front(self) -> _FakeSeg:
            return self._queue[0]

        def pop(self) -> None:
            self._queue.pop(0)

    fake_vad = _FakeVad()
    samples = np.zeros(16000 * 3, dtype=np.float32)
    segs = detect_speech_segments(
        samples,
        sample_rate=16000,
        model_path=tmp_path / "dummy.onnx",
        pad_sec=0.0,
        merge_gap_sec=0.0,
        vad=fake_vad,
    )
    assert fake_vad.reset_called is True
    assert fake_vad.flushed is True
    assert fake_vad.fed_samples == samples.size
    assert segs == [(1.0, 2.0)]


# ---------------------------------------------------------------------------
# 5. 声纹花名册、说话人分离、跨片聚类与画面人名传播测试
# ---------------------------------------------------------------------------


def test_voiceprint_store_enroll_match_margin_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices_dir = tmp_path / "voices"
    store = VoiceprintStore(voices_dir)
    dummy_audio = tmp_path / "sample.wav"
    dummy_audio.write_bytes(b"fake")
    dummy_model = tmp_path / "campplus.onnx"
    dummy_model.write_bytes(b"fake")

    vec_map = {
        "alice_1": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "alice_2": np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32),
        "bob_1": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    current_key = {"k": "alice_1"}

    def _fake_extract_wav(src: Path, dst: Path, ffmpeg_path: Path, **kw: Any) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF-fake-wav")
        return dst

    def _fake_decode(path: Path, ffmpeg_path: Path, **kw: Any) -> np.ndarray:
        return np.ones(16000, dtype=np.float32) * 0.1

    def _fake_embed(samples: np.ndarray, **kw: Any) -> np.ndarray:
        return vec_map[current_key["k"]]

    monkeypatch.setattr("meeting_assistant.local_speech.speaker.extract_wav_clip", _fake_extract_wav)
    monkeypatch.setattr("meeting_assistant.local_speech.speaker.decode_audio_float32", _fake_decode)
    monkeypatch.setattr("meeting_assistant.local_speech.speaker.extract_speaker_embedding", _fake_embed)

    info1 = store.enroll("Alice", dummy_audio, Path("ffmpeg"), dummy_model)
    assert info1["sample_count"] == 1
    assert info1["embedding_dim"] == 4

    current_key["k"] = "alice_2"
    info2 = store.enroll("Alice", dummy_audio, Path("ffmpeg"), dummy_model)
    assert info2["sample_count"] == 2

    current_key["k"] = "bob_1"
    store.enroll("Bob", dummy_audio, Path("ffmpeg"), dummy_model)

    listed = store.list_voices()
    assert [row["name"] for row in listed] == ["Alice", "Bob"]
    assert listed[0]["sample_count"] == 2

    # 清晰命中 Alice
    matched_name, score = store.match([0.98, 0.12, 0.0, 0.0], threshold=0.58, min_margin=0.05)
    assert matched_name == "Alice"
    assert score > 0.95

    # 低于阈值不命中
    assert store.match([0.0, 0.0, 1.0, 0.0], threshold=0.58, min_margin=0.05) == ("", 0.0)

    # 处于 Alice 与 Bob 中间、分差不足 min_margin 不命中
    # Alice mean ≈ (0.99, 0.14), Bob = (0, 1); midpoint vector gives close scores to both
    mid_vec = np.array([0.65, 0.76, 0.0, 0.0], dtype=np.float32)
    assert store.match(mid_vec, threshold=0.58, min_margin=0.15) == ("", 0.0)

    # 移除 Alice 并清理样本 WAV
    assert store.remove("Alice") is True
    assert store.remove("Alice") is False
    assert [row["name"] for row in store.list_voices()] == ["Bob"]
    remaining_wavs = list((voices_dir / "samples").glob("*.wav"))
    assert len(remaining_wavs) == 1


def test_diarize_window_cluster_cross_chunk_and_name_propagation(tmp_path: Path) -> None:
    class _FakeSeg:
        def __init__(self, start: float, end: float, speaker: int) -> None:
            self.start = start
            self.end = end
            self.speaker = speaker

    class _FakeDiarResult:
        def __init__(self, segs: list[_FakeSeg]) -> None:
            self._segs = segs

        def sort_by_start_time(self) -> list[_FakeSeg]:
            return self._segs

    class _FakeDiarizer:
        def process(self, audio: np.ndarray) -> _FakeDiarResult:
            return _FakeDiarResult([_FakeSeg(0.0, 1.5, 0), _FakeSeg(1.8, 3.0, 1)])

    class _FakeStream:
        def __init__(self) -> None:
            self.buf: np.ndarray = np.zeros(0, dtype=np.float32)

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            self.buf = np.asarray(samples, dtype=np.float32)

        def input_finished(self) -> None:
            return None

    class _FakeExtractor:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def is_ready(self, stream: _FakeStream) -> bool:
            return stream.buf.size > 0

        def compute(self, stream: _FakeStream) -> list[float]:
            # 用幅值正负区分两位说话人
            mean_val = float(np.mean(stream.buf))
            return [1.0, 0.0, 0.0] if mean_val >= 0 else [0.0, 1.0, 0.0]

    samples = np.concatenate(
        [
            np.full(int(1.6 * 16000), 0.2, dtype=np.float32),
            np.full(int(1.6 * 16000), -0.2, dtype=np.float32),
        ]
    )
    win = diarize_window(
        samples,
        chunk_index=0,
        start_sec=0.0,
        diarizer=_FakeDiarizer(),
        extractor=_FakeExtractor(),
    )
    assert len(win.segments) == 2
    assert [p.local_speaker for p in win.profiles] == ["SPK_00", "SPK_01"]

    # 跨片聚类：张三已命中花名册，另外两位匿名说话人在多片中保持稳定合并
    w0 = WindowSpeakerData(
        chunk_index=0,
        start_sec=0.0,
        end_sec=60.0,
        segments=[
            SpeakerSegment(rel_start_sec=1.0, rel_end_sec=5.0, local_speaker="SPK_00", matched_name="张三", match_score=0.91),
            SpeakerSegment(rel_start_sec=6.0, rel_end_sec=12.0, local_speaker="SPK_01"),
            SpeakerSegment(rel_start_sec=15.0, rel_end_sec=20.0, local_speaker="SPK_02"),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", matched_name="张三", match_score=0.91, total_speech_sec=4.0, embedding=[1.0, 0.0, 0.0]),
            LocalSpeakerProfile(local_speaker="SPK_01", total_speech_sec=6.0, embedding=[0.0, 1.0, 0.0]),
            LocalSpeakerProfile(local_speaker="SPK_02", total_speech_sec=5.0, embedding=[0.0, 0.0, 1.0]),
        ],
    )
    w1 = WindowSpeakerData(
        chunk_index=1,
        start_sec=60.0,
        end_sec=120.0,
        segments=[
            SpeakerSegment(rel_start_sec=2.0, rel_end_sec=8.0, local_speaker="SPK_00"),
            SpeakerSegment(rel_start_sec=10.0, rel_end_sec=14.0, local_speaker="SPK_01"),
        ],
        profiles=[
            # 与 w0.SPK_02 高度相似
            LocalSpeakerProfile(local_speaker="SPK_00", total_speech_sec=6.0, embedding=[0.05, 0.05, 0.99]),
            # 与 w0.SPK_01 高度相似
            LocalSpeakerProfile(local_speaker="SPK_01", total_speech_sec=4.0, embedding=[0.05, 0.99, 0.05]),
        ],
    )
    global_map = cluster_cross_chunk_speakers([w0, w1], cluster_threshold=0.55)
    assert global_map[(0, "SPK_00")] == "张三"
    assert global_map[(0, "SPK_01")] == "发言人 1"
    assert global_map[(1, "SPK_01")] == "发言人 1"
    assert global_map[(0, "SPK_02")] == "发言人 2"
    assert global_map[(1, "SPK_00")] == "发言人 2"

    # 画面人名传播：绝对多数生效，激烈冲突不传播，忽略通用占位词
    hints = [
        ("发言人 1", "李四"),
        ("发言人 1", "李四"),
        ("发言人 1", "王五"),
        ("发言人 1", "未知"),
        ("发言人 2", "Alice"),
        ("发言人 2", "Bob"),
    ]
    propagated = propagate_screen_name_hints(hints)
    assert propagated == {"发言人 1": "李四"}


# ---------------------------------------------------------------------------
# 6. 本地 ASR 分段转写、热词提取与 Prompt 格式化测试
# ---------------------------------------------------------------------------


def test_asr_transcribe_segments_hotwords_and_prompt_format() -> None:
    glossary = """
    # 词表
    - Kubernetes：容器编排平台
    - PostgreSQL: 关系型数据库
    | 词条 | 说明 |
    | --- | --- |
    | GraphQL | 查询语言 |
    | Kubernetes | 重复项 |
    """
    hotwords = extract_hotwords_from_glossary(glossary)
    assert hotwords.splitlines() == ["Kubernetes", "PostgreSQL", "GraphQL"]

    class _FakeResult:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeAsrStream:
        def __init__(self) -> None:
            self.length = 0
            self.result = _FakeResult("")

        def accept_waveform(self, sr: int, chunk: np.ndarray) -> None:
            self.length = len(chunk)

    class _FakeRecognizer:
        def __init__(self) -> None:
            self.calls = 0

        def create_stream(self) -> _FakeAsrStream:
            return _FakeAsrStream()

        def decode_stream(self, stream: _FakeAsrStream) -> None:
            self.calls += 1
            stream.result = _FakeResult(f"第{self.calls}段文本" if self.calls != 2 else "   ")

    samples = np.ones(16000 * 40, dtype=np.float32) * 0.05
    rec = _FakeRecognizer()
    # 30s 长段超过 max_chunk_sec=15s，应自动拆分为 2 次调用；另加 1 段正常 5s
    out = transcribe_segments(
        samples,
        [(0.0, 30.0, "SPK_00", "张三"), (32.0, 37.0, "SPK_01", "")],
        recognizer=rec,
        max_chunk_sec=15.0,
    )
    assert rec.calls == 3
    # 第 2 段返回空文本应被过滤
    assert len(out) == 2
    assert out[0].matched_name == "张三"
    assert out[0].text == "第1段文本"
    assert out[1].speaker == "SPK_01"
    assert out[1].text == "第3段文本"

    draft = format_asr_draft_for_prompt(out, window_start_sec=60.0)
    assert "[01:00-01:15] 张三: 第1段文本" in draft
    assert "[01:32-01:37] SPK_01: 第3段文本" in draft


# ---------------------------------------------------------------------------
# 7. 运行时单并发锁与空闲自动卸载测试
# ---------------------------------------------------------------------------


def test_runtime_serialization_and_idle_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "silero_vad_v5.onnx").write_bytes(b"vad")

    cfg = AppConfig()
    cfg.local_speech = LocalSpeechConfig(
        enabled=True,
        models_dir=models_dir,
        idle_unload_sec=1,
    )

    active_count = 0
    max_concurrent = 0
    count_lock = threading.Lock()
    create_calls = 0

    class _DummyVad:
        def reset(self) -> None:
            return None

    def _fake_create_vad(*args: Any, **kwargs: Any) -> _DummyVad:
        nonlocal create_calls
        create_calls += 1
        return _DummyVad()

    def _fake_detect(samples: np.ndarray, **kwargs: Any) -> list[tuple[float, float]]:
        nonlocal active_count, max_concurrent
        with count_lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
        time.sleep(0.05)
        with count_lock:
            active_count -= 1
        return [(0.0, 1.0)]

    monkeypatch.setattr("meeting_assistant.local_speech.create_vad", _fake_create_vad)
    monkeypatch.setattr("meeting_assistant.local_speech.detect_speech_segments", _fake_detect)

    runtime = LocalSpeechRuntime()
    samples = np.zeros(16000, dtype=np.float32)

    threads = [
        threading.Thread(target=runtime.detect_speech, args=(samples, cfg))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 进程级串行锁保证最大并发为 1，且缓存命中仅创建 1 次模型
    assert max_concurrent == 1
    assert create_calls == 1
    assert runtime.loaded_model_keys() == ["vad:silero_vad"]

    # 等待空闲超时（1s + 裕量）后自动卸载释放
    time.sleep(1.25)
    assert runtime.loaded_model_keys() == []
    runtime.unload_all()


# ---------------------------------------------------------------------------
# 8. CLI 子命令（speech / voices）冒烟测试
# ---------------------------------------------------------------------------


def test_cli_speech_and_voices_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[paths]\nrecords_root = "{(tmp_path / "records").as_posix()}"\n',
        encoding="utf-8",
    )

    rc = cli_main(["--config", str(cfg_file), "speech", "status", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "sherpa_onnx" in payload
    assert payload["config"]["asr_preset"] == "firered-asr2-ctc"
    assert payload["voices_count"] == 0
    assert set(payload["models"].keys()) == {
        "silero_vad",
        "speaker_segmentation",
        "speaker_embedding",
        "asr:firered-asr2-ctc",
    }

    rc = cli_main(["--config", str(cfg_file), "voices", "list", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == []

    # 移除不存在的人名应返回非零退出码
    rc = cli_main(["--config", str(cfg_file), "voices", "remove", "Alice"])
    assert rc == 1
    capsys.readouterr()

    # 写入一条声纹后再验证 list 与 remove
    voices_dir = tmp_path / "records" / "_config" / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    (voices_dir / "index.json").write_text(
        json.dumps(
            {
                "version": 1,
                "voices": {
                    "Alice": {
                        "name": "Alice",
                        "samples": [],
                        "embedding": [1.0, 0.0, 0.0],
                        "updated_at": "2026-01-01T00:00:00+08:00",
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc = cli_main(["--config", str(cfg_file), "voices", "list", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1 and rows[0]["name"] == "Alice"

    rc = cli_main(["--config", str(cfg_file), "voices", "remove", "Alice"])
    assert rc == 0
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Phase 2：全链路接入 Mock 单元测试
# ---------------------------------------------------------------------------


def test_llm_client_structured_without_audio_gemini_and_openai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from meeting_assistant import llm_client
    from meeting_assistant.timeline_merger import ChunkTranscription, ScreenFact, Utterance

    frame_path = tmp_path / "f_0001_00m05s.webp"
    frame_path.write_bytes(b"RIFF-fake-webp")

    # 1) Gemini 协议：audio_path=None 时仅发送 prompt + 图片，不读音频也不上传音频
    captured_gemini_contents: list[Any] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
            captured_gemini_contents.extend(contents)
            parsed = ChunkTranscription(
                utterances=[
                    Utterance(rel_start_sec=0.0, rel_end_sec=4.0, speaker="SPK_00", text="仅图文校对完成。")
                ],
                screen_facts=[
                    ScreenFact(
                        frame_file="f_0001_00m05s.webp",
                        rel_offset_sec=5.0,
                        scene_type="文档",
                        visible_identifiers=["OrderService"],
                        summary="展示了订单服务架构图",
                    )
                ],
            )
            return type("_Resp", (), {"parsed": parsed, "text": parsed.model_dump_json()})()

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.models = _FakeModels()

        def close(self) -> None:
            return None

    fake_sdk = type("_FakeSdk", (), {"Client": _FakeClient})()
    res_g = llm_client.call_gemini_structured(
        api_key="test-key",
        model_name="gemini-test",
        prompt_text="请基于草稿与图片校对",
        audio_path=None,
        frame_items=[("[关键帧 #1]", frame_path)],
        schema_cls=ChunkTranscription,
        genai_module=fake_sdk,
        sleep_fn=lambda _: None,
    )
    assert len(res_g.utterances) == 1
    assert res_g.utterances[0].text == "仅图文校对完成。"
    # contents = [prompt_text, caption, image_part]，不含 audio/ogg part
    assert len(captured_gemini_contents) == 3
    assert captured_gemini_contents[0] == "请基于草稿与图片校对"
    assert captured_gemini_contents[1] == "[关键帧 #1]"
    assert getattr(captured_gemini_contents[2].inline_data, "mime_type", "") == "image/webp"

    # 2) OpenAI 兼容协议：audio_path=None 时不调用 ffmpeg 转码且 payload 中不含 input_audio
    captured_openai_payload: dict[str, Any] = {}

    def _fail_transcode(*args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("audio_path=None 时不应触发 MP3 转码")

    def _fake_post(*, url: str, api_key: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        captured_openai_payload.update(payload)
        parsed = ChunkTranscription(
            utterances=[
                Utterance(rel_start_sec=1.0, rel_end_sec=3.0, speaker="SPK_01", text="OpenAI 图文校对完成。")
            ],
            screen_facts=[],
        )
        return {"choices": [{"message": {"content": parsed.model_dump_json()}}]}

    monkeypatch.setattr(llm_client, "transcode_audio_to_mp3_bytes", _fail_transcode)
    monkeypatch.setattr(llm_client, "_post_openai_chat", _fake_post)

    res_o = llm_client.call_openai_structured(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model_name="gpt-test",
        prompt_text="请基于草稿与图片校对",
        audio_path=None,
        frame_items=[("[关键帧 #1]", frame_path)],
        schema_cls=ChunkTranscription,
        sleep_fn=lambda _: None,
    )
    assert res_o.utterances[0].text == "OpenAI 图文校对完成。"
    msg_content = captured_openai_payload["messages"][0]["content"]
    content_types = [item["type"] for item in msg_content]
    assert "input_audio" not in content_types
    assert content_types == ["text", "text", "image_url"]


def test_plan_chunks_vad_pause_and_cached_window_reuse() -> None:
    from meeting_assistant.transcriber import plan_chunks

    # 1) 结合 speech_segments 在 [target-20, target+15] 找最长静音中点切分
    # target_end = 480.0；搜索窗 [460, 495] 中 468~476 有 8 秒最长静音（中点 472.0）
    speech = [
        (0.0, 468.0),
        (476.0, 955.0),
        (960.0, 1000.0),
    ]
    plans = plan_chunks(
        1000.0,
        chunk_duration_sec=480.0,
        chunk_overlap_sec=5.0,
        speech_segments=speech,
    )
    assert len(plans) == 3
    assert plans[0].start_sec == 0.0
    assert plans[0].end_sec == pytest.approx(472.0, abs=0.1)
    assert plans[1].start_sec == pytest.approx(467.0, abs=0.1)
    # 第二片目标结束 467 + 480 = 947，[927, 962] 中 955~960 有 5 秒静音（中点 957.5）
    assert plans[1].end_sec == pytest.approx(957.5, abs=0.1)
    assert plans[2].start_sec == pytest.approx(952.5, abs=0.1)
    assert plans[2].end_sec == pytest.approx(1000.0, abs=0.1)

    # 2) cached_chunk_windows 优先复用已实时预解析的非均匀窗口，不破坏缓存命中
    cached_wins = {
        0: (0.0, 471.5),
        1: (466.5, 950.0),
    }
    reused = plan_chunks(
        962.0,
        chunk_duration_sec=480.0,
        chunk_overlap_sec=5.0,
        speech_segments=speech,
        cached_chunk_windows=cached_wins,
    )
    assert [(p.index, p.start_sec, p.end_sec) for p in reused] == [
        (0, 0.0, 471.5),
        (1, 466.5, 950.0),
        (2, 945.0, 962.0),
    ]


def test_merge_chunks_cross_chunk_speakers_overlap_alignment_and_name_propagation() -> None:
    from meeting_assistant.bundle import MeetingMeta
    from meeting_assistant.timeline_merger import (
        AbsoluteUtterance,
        ChunkResult,
        Utterance,
        merge_chunks,
        render_timeline_markdown,
    )

    emb_a = [1.0, 0.0, 0.0, 0.0]
    emb_b = [0.0, 1.0, 0.0, 0.0]
    emb_b_chunk1 = [0.05, 0.998, 0.0, 0.0]

    # Chunk 0: SPK_00 命中声纹花名册“张三”，SPK_01 未命中花名册但本片带画面提示“李四”
    # Chunk 1: SPK_00 声纹与 Chunk 0 的 SPK_01 相同（跨片同一人），且 LLM 输出了通用名 "Speaker 1" 且无 hint
    win0 = WindowSpeakerData(
        chunk_index=0,
        start_sec=0.0,
        end_sec=60.0,
        segments=[
            SpeakerSegment(rel_start_sec=0.0, rel_end_sec=10.0, local_speaker="SPK_00", matched_name="张三", match_score=0.88),
            SpeakerSegment(rel_start_sec=12.0, rel_end_sec=25.0, local_speaker="SPK_01", matched_name="", match_score=0.0),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", matched_name="张三", match_score=0.88, total_speech_sec=10.0, embedding=emb_a),
            LocalSpeakerProfile(local_speaker="SPK_01", matched_name="", match_score=0.0, total_speech_sec=13.0, embedding=emb_b),
        ],
    )
    win1 = WindowSpeakerData(
        chunk_index=1,
        start_sec=55.0,
        end_sec=120.0,
        segments=[
            SpeakerSegment(rel_start_sec=10.0, rel_end_sec=22.0, local_speaker="SPK_00", matched_name="", match_score=0.0),
            SpeakerSegment(rel_start_sec=25.0, rel_end_sec=35.0, local_speaker="SPK_01", matched_name="张三", match_score=0.86),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", matched_name="", match_score=0.0, total_speech_sec=12.0, embedding=emb_b_chunk1),
            LocalSpeakerProfile(local_speaker="SPK_01", matched_name="张三", match_score=0.86, total_speech_sec=10.0, embedding=emb_a),
        ],
    )

    chunk0 = ChunkResult(
        chunk_index=0,
        start_sec=0.0,
        end_sec=60.0,
        audio_file="audio_chunk_000.ogg",
        utterances=[
            # 命中声纹真名且同时带相同 speaker_name_hint，应清空冗余 hint
            Utterance(rel_start_sec=1.0, rel_end_sec=9.0, speaker="SPK_00", speaker_name_hint="张三", text="我先同步一下接口进度。"),
            # 未命中花名册，但有画面人名提示“李四”
            Utterance(rel_start_sec=13.0, rel_end_sec=24.0, speaker="SPK_01", speaker_name_hint="李四", text="好的，我这边补充前端联调情况。"),
        ],
    )
    chunk1 = ChunkResult(
        chunk_index=1,
        start_sec=55.0,
        end_sec=120.0,
        audio_file="audio_chunk_001.ogg",
        utterances=[
            # LLM 输出了 Speaker 1（未直接命中 SPK_00），应通过时间重叠对齐到 win1 的 SPK_00 -> 全局“发言人 1”并传播“李四”
            Utterance(rel_start_sec=11.0, rel_end_sec=21.0, speaker="Speaker 1", speaker_name_hint="", text="下午三点发测试包。"),
            Utterance(rel_start_sec=26.0, rel_end_sec=34.0, speaker="Speaker 2", speaker_name_hint="张三", text="没问题，我来验收。"),
        ],
    )
    mic_utts = [
        AbsoluteUtterance(
            abs_start_sec=30.0,
            abs_end_sec=35.0,
            speaker="[我]",
            speaker_name_hint="",
            text="我也确认一下回归清单。",
            source="mic",
            chunk_index=0,
        )
    ]

    merged = merge_chunks(
        [chunk0, chunk1],
        mic_utterances=mic_utts,
        speaker_windows=[win0, win1],
        speaker_cluster_threshold=0.55,
    )

    by_text = {u.text: u for u in merged.utterances}
    # 声纹花名册真名，无冗余 hint
    assert by_text["我先同步一下接口进度。"].speaker == "张三"
    assert by_text["我先同步一下接口进度。"].speaker_name_hint == ""
    assert by_text["没问题，我来验收。"].speaker == "张三"
    assert by_text["没问题，我来验收。"].speaker_name_hint == ""

    # 跨片聚类为同一全局“发言人 1”，且画面提示“李四”成功传播到第二片
    assert by_text["好的，我这边补充前端联调情况。"].speaker == "发言人 1"
    assert by_text["好的，我这边补充前端联调情况。"].speaker_name_hint == "李四"
    assert by_text["下午三点发测试包。"].speaker == "发言人 1"
    assert by_text["下午三点发测试包。"].speaker_name_hint == "李四"

    # 麦克风 [我] 永远不受影响
    assert by_text["我也确认一下回归清单。"].speaker == "[我]"
    assert by_text["我也确认一下回归清单。"].source == "mic"

    meta = MeetingMeta(meeting_id="2026-01-20_10-00-00", duration_sec=120.0, audio_mode="dual_track")
    md = render_timeline_markdown(meta, merged, chunk_count=2)
    assert "张三（疑似：张三）" not in md
    assert "发言人 1（疑似：李四）" in md
    assert "[我]**：我也确认一下回归清单。" in md


def _prepare_mock_models_dir(models_dir: Path, preset: str = "firered-asr2-ctc") -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "silero_vad_v5.onnx").write_bytes(b"vad")
    (models_dir / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx").write_bytes(b"emb")
    seg_dir = models_dir / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir(exist_ok=True)
    (seg_dir / "model.int8.onnx").write_bytes(b"seg")
    spec = MODEL_REGISTRY[f"asr:{preset}"]
    asr_dir = models_dir / spec.extract_dir
    asr_dir.mkdir(exist_ok=True)
    (asr_dir / "model.int8.onnx").write_bytes(b"asr")
    (asr_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    return models_dir


def _prepare_mock_bundle(tmp_path: Path, name: str, *, dual_track: bool = True) -> Any:
    from meeting_assistant.bundle import AudioFiles, FrameEntry, MeetingBundle, MeetingMeta

    bundle = MeetingBundle(tmp_path / name)
    bundle.ensure_dirs()
    (bundle.root / "audio_remote.opus").write_bytes(b"OggS-remote")
    if dual_track:
        (bundle.root / "audio_mic.opus").write_bytes(b"OggS-mic")
    frame_file = "frames/f_0001_00m05s.webp"
    (bundle.frames_dir / "f_0001_00m05s.webp").write_bytes(b"RIFF-webp")
    meta = MeetingMeta(
        meeting_id=name,
        title="全链路测试会议",
        duration_sec=30.0,
        source_type="live",
        audio_mode="dual_track" if dual_track else "remote_only",
        audio_files=AudioFiles(
            remote="audio_remote.opus",
            mic="audio_mic.opus" if dual_track else None,
        ),
        frames=[FrameEntry(file=frame_file, offset_sec=5.0, is_mark=False)],
    )
    bundle.write_meta(meta)
    return bundle


def test_transcribe_bundle_four_fusion_modes_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from meeting_assistant import transcriber as tr_mod
    from meeting_assistant.config import PathsConfig, TranscribeConfig
    from meeting_assistant.local_speech import WindowLocalAsrResult
    from meeting_assistant.timeline_merger import (
        ChunkTranscription,
        MicTranscription,
        MicUtterance,
        ScreenFact,
        Utterance,
    )

    models_dir = _prepare_mock_models_dir(tmp_path / "models")
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    class _FakeRuntime:
        def detect_speech(self, samples: np.ndarray, config: AppConfig, **kwargs: Any) -> list[tuple[float, float]]:
            return [(1.0, 12.0)]

        def diarize_window(
            self,
            samples: np.ndarray,
            config: AppConfig,
            *,
            chunk_index: int = 0,
            start_sec: float = 0.0,
            end_sec: float | None = None,
            **kwargs: Any,
        ) -> WindowSpeakerData:
            return WindowSpeakerData(
                chunk_index=chunk_index,
                start_sec=start_sec,
                end_sec=end_sec if end_sec is not None else start_sec + 30.0,
                segments=[
                    SpeakerSegment(
                        rel_start_sec=1.0,
                        rel_end_sec=10.0,
                        local_speaker="SPK_00",
                        matched_name="王芳",
                        match_score=0.91,
                    )
                ],
                profiles=[
                    LocalSpeakerProfile(
                        local_speaker="SPK_00",
                        matched_name="王芳",
                        match_score=0.91,
                        total_speech_sec=9.0,
                        embedding=[1.0, 0.0, 0.0],
                    )
                ],
            )

        def transcribe_window(
            self,
            samples: np.ndarray,
            segments: Any,
            config: AppConfig,
            *,
            chunk_index: int = 0,
            start_sec: float = 0.0,
            end_sec: float | None = None,
            preset: str | None = None,
            **kwargs: Any,
        ) -> WindowLocalAsrResult:
            first = segments[0] if segments else (1.0, 8.0, "SPK_00", "")
            speaker = str(first[2]) if len(first) >= 3 else "SPK_00"
            matched = str(first[3]) if len(first) >= 4 else ""
            text = "本地麦克风草稿文本" if speaker == "[我]" else "本地远端中文草稿文本"
            return WindowLocalAsrResult(
                chunk_index=chunk_index,
                start_sec=start_sec,
                end_sec=end_sec if end_sec is not None else start_sec + 30.0,
                preset=preset or config.local_speech.asr_preset,
                segments=[
                    LocalAsrSegment(
                        rel_start_sec=1.0,
                        rel_end_sec=9.0,
                        text=text,
                        speaker=speaker,
                        matched_name=matched,
                    )
                ],
            )

    fake_rt = _FakeRuntime()

    def _fake_slice(ffmpeg: Path, src: Path, dst: Path, start: float, dur: float) -> Path:
        dst.write_bytes(b"OggS-sliced")
        return dst

    monkeypatch.setattr(tr_mod, "is_sherpa_available", lambda: True)
    monkeypatch.setattr(tr_mod, "get_local_speech_runtime", lambda: fake_rt)
    monkeypatch.setattr(tr_mod, "decode_audio_float32", lambda *a, **kw: np.ones(16000 * 30, dtype=np.float32) * 0.1)
    monkeypatch.setattr(tr_mod, "_slice_audio_ogg", _fake_slice)
    monkeypatch.setattr(tr_mod, "get_gemini_api_key", lambda: "mock-api-key")

    def _make_cfg(mode: str, *, enabled: bool = True, offline_fallback: bool = True) -> AppConfig:
        return AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            transcribe=TranscribeConfig(chunk_duration_sec=480, chunk_overlap_sec=5, max_concurrency=1),
            local_speech=LocalSpeechConfig(
                enabled=enabled,
                asr_fusion_mode=mode,  # type: ignore[arg-type]
                offline_fallback=offline_fallback,
                models_dir=models_dir,
                voices_dir=voices_dir,
            ),
        )

    # --- 场景 1：hybrid（草稿注入 Prompt + 传音频） ---
    calls_hybrid: list[dict[str, Any]] = []

    def _fake_llm_hybrid(**kwargs: Any) -> Any:
        calls_hybrid.append(kwargs)
        if kwargs["schema_cls"] is ChunkTranscription:
            return ChunkTranscription(
                utterances=[Utterance(rel_start_sec=1.0, rel_end_sec=9.0, speaker="SPK_00", text="云端与本地互校后的远端结论。")],
                screen_facts=[
                    ScreenFact(
                        frame_file="f_0001_00m05s.webp",
                        rel_offset_sec=5.0,
                        scene_type="文档",
                        visible_identifiers=["CacheService"],
                        summary="缓存方案说明",
                    )
                ],
            )
        return MicTranscription(
            utterances=[MicUtterance(rel_start_sec=0.0, rel_end_sec=5.0, text="互校后的我的发言。")]
        )

    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fake_llm_hybrid)
    b_hybrid = _prepare_mock_bundle(tmp_path, "meeting_hybrid")
    _, merged_h = tr_mod.transcribe_bundle(b_hybrid.root, _make_cfg("hybrid"))
    assert len(calls_hybrid) == 2
    remote_call = [c for c in calls_hybrid if c["schema_cls"] is ChunkTranscription][0]
    mic_call = [c for c in calls_hybrid if c["schema_cls"] is MicTranscription][0]
    assert remote_call["audio_path"] is not None
    assert "本地远端中文草稿文本" in remote_call["prompt_text"]
    assert "王芳" in remote_call["prompt_text"]
    assert mic_call["audio_path"] is not None
    assert "本地麦克风草稿文本" in mic_call["prompt_text"]
    assert (b_hybrid.chunks_dir / "spk_000.json").is_file()
    assert (b_hybrid.chunks_dir / "asr_remote_000.json").is_file()
    assert (b_hybrid.chunks_dir / "asr_mic_000.json").is_file()
    assert any(u.speaker == "王芳" and u.text == "云端与本地互校后的远端结论。" for u in merged_h.utterances)
    st_h = b_hybrid.read_status()
    assert st_h is not None and st_h.stats["local_speech_enabled"] is True
    assert st_h.stats["asr_fusion_mode"] == "hybrid"
    assert st_h.stats["asr_preset"] == "firered-asr2-ctc"

    # --- 场景 2：hybrid 云端异常 -> 自动 offline_fallback 不中断 ---
    def _fail_llm(**kwargs: Any) -> Any:
        raise RuntimeError("模拟 503 云端超时")

    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fail_llm)
    b_fb = _prepare_mock_bundle(tmp_path, "meeting_fallback")
    _, merged_fb = tr_mod.transcribe_bundle(b_fb.root, _make_cfg("hybrid", offline_fallback=True))
    texts_fb = [u.text for u in merged_fb.utterances]
    assert "本地远端中文草稿文本" in texts_fb
    assert "本地麦克风草稿文本" in texts_fb
    assert b_fb.read_status().stage == "ready_for_minutes"  # type: ignore[union-attr]

    # --- 场景 3：local_asr_llm_vision（audio_path=None 零音频上传） ---
    calls_vision: list[dict[str, Any]] = []

    def _fake_llm_vision(**kwargs: Any) -> Any:
        calls_vision.append(kwargs)
        assert kwargs["audio_path"] is None
        if kwargs["schema_cls"] is ChunkTranscription:
            assert len(kwargs["frame_items"]) == 1
            assert "不附带原始音频" in kwargs["prompt_text"]
            return ChunkTranscription(
                utterances=[Utterance(rel_start_sec=1.0, rel_end_sec=9.0, speaker="SPK_00", text="纯草稿加视觉校对结果。")],
                screen_facts=[],
            )
        return MicTranscription(
            utterances=[MicUtterance(rel_start_sec=0.0, rel_end_sec=4.0, text="纯草稿轻校后的麦克风发言。")]
        )

    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fake_llm_vision)
    b_vis = _prepare_mock_bundle(tmp_path, "meeting_vision")
    _, merged_vis = tr_mod.transcribe_bundle(b_vis.root, _make_cfg("local_asr_llm_vision"))
    assert len(calls_vision) == 2
    assert any(u.text == "纯草稿加视觉校对结果。" for u in merged_vis.utterances)
    assert any(u.speaker == "[我]" and u.text == "纯草稿轻校后的麦克风发言。" for u in merged_vis.utterances)

    # --- 场景 4：local_only（无需 API Key、零云端调用） ---
    def _fail_key() -> str:
        raise RuntimeError("local_only 不应读取云端 API Key")

    def _fail_cloud(**kwargs: Any) -> Any:
        raise AssertionError("local_only 不应发起任何云端请求")

    monkeypatch.setattr(tr_mod, "get_gemini_api_key", _fail_key)
    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fail_cloud)
    b_local = _prepare_mock_bundle(tmp_path, "meeting_local_only")
    _, merged_loc = tr_mod.transcribe_bundle(b_local.root, _make_cfg("local_only"))
    assert any(u.speaker == "王芳" and u.text == "本地远端中文草稿文本" for u in merged_loc.utterances)
    assert any(u.speaker == "[我]" and u.text == "本地麦克风草稿文本" for u in merged_loc.utterances)
    assert b_local.read_status().stats["asr_fusion_mode"] == "local_only"  # type: ignore[union-attr]

    # --- 场景 5：cloud_only 与未安装 sherpa-onnx 优雅回退 ---
    monkeypatch.setattr(tr_mod, "get_gemini_api_key", lambda: "mock-api-key")
    monkeypatch.setattr(tr_mod, "is_sherpa_available", lambda: False)

    # 显式要求 local_only 但缺依赖/模型应抛清晰中文 RuntimeError
    b_err = _prepare_mock_bundle(tmp_path, "meeting_missing_dep", dual_track=False)
    with pytest.raises(RuntimeError, match="speech download"):
        tr_mod.transcribe_bundle(b_err.root, _make_cfg("local_only"))

    # hybrid 在未安装 sherpa-onnx 时平滑回退 cloud_only，不抛异常
    cloud_calls: list[dict[str, Any]] = []

    def _fake_llm_cloud(**kwargs: Any) -> Any:
        cloud_calls.append(kwargs)
        return ChunkTranscription(
            utterances=[Utterance(rel_start_sec=0.0, rel_end_sec=5.0, speaker="Speaker 1", text="回退纯云端转写成功。")],
            screen_facts=[],
        )

    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fake_llm_cloud)
    b_deg = _prepare_mock_bundle(tmp_path, "meeting_degrade", dual_track=False)
    _, merged_deg = tr_mod.transcribe_bundle(b_deg.root, _make_cfg("hybrid"))
    assert len(cloud_calls) == 1
    assert cloud_calls[0]["audio_path"] is not None
    assert merged_deg.utterances[0].text == "回退纯云端转写成功。"
    assert b_deg.read_status().stats["asr_fusion_mode"] == "cloud_only"  # type: ignore[union-attr]


def test_cli_transcribe_fusion_mode_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from meeting_assistant import cli as cli_mod

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[paths]\nrecords_root = "{(tmp_path / "records").as_posix()}"\n',
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "records" / "2026-01-20_11-00-00"
    bundle_dir.mkdir(parents=True)

    captured: dict[str, Any] = {}

    def _fake_transcribe(
        bdir: Path | str,
        config: AppConfig,
        *,
        force: bool = False,
        fusion_mode: str | None = None,
    ) -> tuple[Any, Any]:
        captured["bundle_dir"] = Path(bdir)
        captured["force"] = force
        captured["fusion_mode"] = fusion_mode
        return None, None

    monkeypatch.setattr(cli_mod, "transcribe_bundle", _fake_transcribe)

    rc = cli_main(
        [
            "--config",
            str(cfg_file),
            "transcribe",
            str(bundle_dir),
            "--fusion-mode",
            "local_asr_llm_vision",
            "--force",
        ]
    )
    assert rc == 0
    assert captured["bundle_dir"] == bundle_dir
    assert captured["force"] is True
    assert captured["fusion_mode"] == "local_asr_llm_vision"


def test_recorder_live_local_only_and_vad_pause_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from meeting_assistant import recorder as rec_mod
    from meeting_assistant.audio_capture import AudioCaptureResult, SessionClock
    from meeting_assistant.config import CaptureConfig, OrcaConfig, PathsConfig, TranscribeConfig
    from meeting_assistant.window_capture import CaptureResult

    models_dir = _prepare_mock_models_dir(tmp_path / "models")
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"")

    dispatched_plans: list[Any] = []
    dispatched_event = threading.Event()

    class _FakeCapturer:
        capture_target = "auto"

        def capture_with_meta(self) -> CaptureResult:
            return CaptureResult(
                image=Image.new("RGB", (16, 16), color=(10, 20, 30)),
                source="screen",
                window_title="",
            )

    class _FakeAudio:
        remote_device_name = "mock-remote"
        mic_device_name = "mock-mic"

        def __init__(self, output_dir: Path, **kwargs: Any) -> None:
            self.output_dir = output_dir
            self.duration_sec = 80.0

        def start(self) -> str:
            return "remote_only"

        def get_written_duration_sec(self) -> float:
            return 80.0

        def read_remote_pcm_range(self, start_sec: float, end_sec: float) -> tuple[bytes, int, int]:
            n = max(160, int(round((end_sec - start_sec) * 16000)))
            return (np.zeros(n, dtype="<i2").tobytes(), 16000, 1)

        def stop(self) -> AudioCaptureResult:
            return AudioCaptureResult(
                duration_sec=80.0,
                audio_mode="remote_only",
                remote_file="audio_remote.opus",
                mic_file=None,
            )

    class _FakeVadRuntime:
        def detect_speech(self, samples: np.ndarray, config: AppConfig, **kwargs: Any) -> list[tuple[float, float]]:
            # probe 窗口 [target_end-20, target_end+15] = [10, 45]（时长 35s），
            # 相对 [0, 12] 与 [18, 35] 有声 -> 相对 12~18s 静音（中点 15s）-> 绝对切点 10 + 15 = 25.0s
            return [(0.0, 12.0), (18.0, 35.0)]

    def _fail_api_key() -> str:
        raise RuntimeError("local_only 实时预解析不应强依赖云端 API Key")

    def _fake_transcode(pcm: bytes, *, sample_rate: int, channels: int, opus_path: Path, ffmpeg_path: Path) -> Path:
        opus_path.write_bytes(b"OggS-live")
        return opus_path

    def _fake_live_remote(**kwargs: Any) -> Any:
        dispatched_plans.append(kwargs["plan"])
        if len(dispatched_plans) >= 1:
            dispatched_event.set()
        return None

    monkeypatch.setattr(rec_mod, "get_gemini_api_key", _fail_api_key)
    monkeypatch.setattr(rec_mod, "is_sherpa_available", lambda: True)
    monkeypatch.setattr(rec_mod, "get_local_speech_runtime", lambda: _FakeVadRuntime())
    monkeypatch.setattr(rec_mod, "transcode_pcm_bytes_to_opus", _fake_transcode)
    monkeypatch.setattr(rec_mod, "transcribe_live_remote_window", _fake_live_remote)

    cfg = AppConfig(
        paths=PathsConfig(records_root=tmp_path, ffmpeg_path=fake_ffmpeg),
        capture=CaptureConfig(audio_mode="remote_only", frame_sample_interval_sec=5.0),
        transcribe=TranscribeConfig(chunk_duration_sec=30, chunk_overlap_sec=5, live_transcribe_enabled=True),
        orca=OrcaConfig(auto_trigger=False),
        local_speech=LocalSpeechConfig(
            enabled=True,
            vad_enabled=True,
            asr_enabled=True,
            asr_fusion_mode="local_only",
            models_dir=models_dir,
        ),
    )

    session = rec_mod.LiveRecordingSession(
        cfg,
        capturer=_FakeCapturer(),  # type: ignore[arg-type]
        clock=SessionClock(),
        audio_recorder_factory=_FakeAudio,  # type: ignore[arg-type]
        live_buffer_sec=0.0,
        live_poll_interval_sec=0.05,
    )
    session.start(title="离线VAD实时测试")
    try:
        assert dispatched_event.wait(timeout=5.0)
    finally:
        session.stop(auto_transcribe=False, auto_trigger=False, auto_minutes=False)

    assert len(dispatched_plans) >= 1
    first_plan = dispatched_plans[0]
    assert first_plan.index == 0
    assert first_plan.start_sec == 0.0
    assert first_plan.end_sec == pytest.approx(25.0, abs=0.1)
    if len(dispatched_plans) >= 2:
        assert dispatched_plans[1].start_sec == pytest.approx(20.0, abs=0.1)


def test_transcribe_live_remote_window_filters_missing_frames_from_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """磁盘缺失的关键帧不得写入 Prompt 清单，且实际随附关键帧序号从 1 连续递增。"""
    from PIL import Image

    from meeting_assistant import transcriber as tr_mod
    from meeting_assistant.bundle import FrameEntry, MeetingBundle
    from meeting_assistant.config import PathsConfig, TranscribeConfig
    from meeting_assistant.timeline_merger import ChunkTranscription, Utterance
    from meeting_assistant.transcriber import ChunkPlan, transcribe_live_remote_window

    bundle = MeetingBundle(tmp_path / "20260401_1400_missing_frames")
    bundle.ensure_dirs()
    chunk_audio = bundle.chunks_dir / "audio_chunk_000.ogg"
    chunk_audio.write_bytes(b"OggS-mock")

    # 仅创建第 2、4 张关键帧文件，第 1、3 张刻意缺失
    for fname in ("f_0002_00m15s.webp", "f_0004_00m45s.webp"):
        Image.new("RGB", (16, 16), color=(64, 128, 192)).save(bundle.frames_dir / fname)

    frames = [
        FrameEntry(index=1, offset_sec=5.0, file="frames/f_0001_00m05s.webp"),
        FrameEntry(index=2, offset_sec=15.0, file="frames/f_0002_00m15s.webp"),
        FrameEntry(index=3, offset_sec=30.0, file="frames/f_0003_00m30s.webp"),
        FrameEntry(index=4, offset_sec=45.0, file="frames/f_0004_00m45s.webp"),
    ]
    plan = ChunkPlan(index=0, start_sec=0.0, end_sec=60.0)
    cfg = AppConfig(
        paths=PathsConfig(records_root=tmp_path),
        transcribe=TranscribeConfig(chunk_duration_sec=60, chunk_overlap_sec=5),
        local_speech=LocalSpeechConfig(enabled=False),
    )

    calls: list[dict[str, Any]] = []

    def _fake_call(**kwargs: Any) -> ChunkTranscription:
        calls.append(
            {
                "prompt_text": kwargs["prompt_text"],
                "frame_items": list(kwargs["frame_items"]),
            }
        )
        return ChunkTranscription(
            utterances=[Utterance(rel_start_sec=1.0, rel_end_sec=4.0, speaker="Speaker 1", text="测试内容。")],
            screen_facts=[],
        )

    monkeypatch.setattr(tr_mod, "_call_gemini_structured", _fake_call)

    res = transcribe_live_remote_window(
        bundle=bundle,
        plan=plan,
        frames=frames,
        chunk_audio_path=chunk_audio,
        glossary_text="",
        config=cfg,
        api_key="mock-key",
        force=True,
    )

    assert len(calls) == 1
    prompt_text = calls[0]["prompt_text"]
    frame_items = calls[0]["frame_items"]

    assert res.selected_frames == ["f_0002_00m15s.webp", "f_0004_00m45s.webp"]
    assert len(frame_items) == 2
    assert frame_items[0][0].startswith("[关键帧 #1 | 文件名: f_0002_00m15s.webp")
    assert frame_items[1][0].startswith("[关键帧 #2 | 文件名: f_0004_00m45s.webp")
    assert "f_0001_00m05s.webp" not in prompt_text
    assert "f_0003_00m30s.webp" not in prompt_text
    assert "  1. 文件名=`f_0002_00m15s.webp`" in prompt_text
    assert "  2. 文件名=`f_0004_00m45s.webp`" in prompt_text

    # 全缺失场景：Prompt 明确提示无关键帧，不列出任何不存在文件名
    missing_only_frames = [
        FrameEntry(index=1, offset_sec=5.0, file="frames/f_0001_00m05s.webp"),
        FrameEntry(index=3, offset_sec=30.0, file="frames/f_0003_00m30s.webp"),
    ]
    res_empty = transcribe_live_remote_window(
        bundle=bundle,
        plan=plan,
        frames=missing_only_frames,
        chunk_audio_path=chunk_audio,
        glossary_text="",
        config=cfg,
        api_key="mock-key",
        force=True,
    )
    assert len(calls) == 2
    assert res_empty.selected_frames == []
    assert calls[1]["frame_items"] == []
    assert "（本切片无关键帧截图）" in calls[1]["prompt_text"]
    assert "f_0001_00m05s.webp" not in calls[1]["prompt_text"]
    assert "f_0003_00m30s.webp" not in calls[1]["prompt_text"]


def test_merge_chunks_high_confidence_cluster_name_override_and_guard() -> None:
    """同声纹簇主导真名次数>=2且占比>=0.7时覆盖纠偏零星误标，不足阈值或单次出现仅补空不覆盖。"""
    from meeting_assistant.timeline_merger import ChunkResult, Utterance, merge_chunks

    emb_1 = [1.0, 0.0, 0.0, 0.0]
    emb_2 = [0.0, 1.0, 0.0, 0.0]
    emb_3 = [0.0, 0.0, 1.0, 0.0]

    win0 = WindowSpeakerData(
        chunk_index=0,
        start_sec=0.0,
        end_sec=60.0,
        segments=[
            SpeakerSegment(rel_start_sec=0.0, rel_end_sec=20.0, local_speaker="SPK_00"),
            SpeakerSegment(rel_start_sec=22.0, rel_end_sec=40.0, local_speaker="SPK_01"),
            SpeakerSegment(rel_start_sec=42.0, rel_end_sec=55.0, local_speaker="SPK_02"),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", total_speech_sec=20.0, embedding=emb_1),
            LocalSpeakerProfile(local_speaker="SPK_01", total_speech_sec=18.0, embedding=emb_2),
            LocalSpeakerProfile(local_speaker="SPK_02", total_speech_sec=13.0, embedding=emb_3),
        ],
    )
    win1 = WindowSpeakerData(
        chunk_index=1,
        start_sec=55.0,
        end_sec=120.0,
        segments=[
            SpeakerSegment(rel_start_sec=6.0, rel_end_sec=25.0, local_speaker="SPK_00"),
            SpeakerSegment(rel_start_sec=28.0, rel_end_sec=45.0, local_speaker="SPK_01"),
            SpeakerSegment(rel_start_sec=48.0, rel_end_sec=58.0, local_speaker="SPK_02"),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", total_speech_sec=19.0, embedding=emb_1),
            LocalSpeakerProfile(local_speaker="SPK_01", total_speech_sec=17.0, embedding=emb_2),
            LocalSpeakerProfile(local_speaker="SPK_02", total_speech_sec=10.0, embedding=emb_3),
        ],
    )

    chunk0 = ChunkResult(
        chunk_index=0,
        start_sec=0.0,
        end_sec=60.0,
        audio_file="audio_chunk_000.ogg",
        utterances=[
            # 簇1（发言人 1）：3 次“陈一” + 1 次零星误标“赵二” + 1 次留空 -> 3/4=0.75>=0.7 且 >=2，全部纠偏为“陈一”
            Utterance(rel_start_sec=1.0, rel_end_sec=5.0, speaker="SPK_00", speaker_name_hint="陈一", text="一簇第一句。"),
            Utterance(rel_start_sec=6.0, rel_end_sec=10.0, speaker="SPK_00", speaker_name_hint="陈一", text="一簇第二句。"),
            Utterance(rel_start_sec=11.0, rel_end_sec=18.0, speaker="SPK_00", speaker_name_hint="赵二", text="赵二你看一下这个接口。"),
            # 簇2（发言人 2）：2 次“孙三” + 1 次“周四” + 1 次留空 -> 2/3=0.667<0.7，仅补空不覆盖“周四”
            Utterance(rel_start_sec=23.0, rel_end_sec=28.0, speaker="SPK_01", speaker_name_hint="孙三", text="二簇第一句。"),
            Utterance(rel_start_sec=30.0, rel_end_sec=38.0, speaker="SPK_01", speaker_name_hint="周四", text="二簇疑似误标句。"),
            # 簇3（发言人 3）：仅 1 次“吴五” + 1 次“未知” + 1 次留空 -> 次数=1<2，仅补空不覆盖“未知”
            Utterance(rel_start_sec=43.0, rel_end_sec=50.0, speaker="SPK_02", speaker_name_hint="吴五", text="三簇首句。"),
        ],
    )
    chunk1 = ChunkResult(
        chunk_index=1,
        start_sec=55.0,
        end_sec=120.0,
        audio_file="audio_chunk_001.ogg",
        utterances=[
            Utterance(rel_start_sec=7.0, rel_end_sec=14.0, speaker="SPK_00", speaker_name_hint="陈一", text="一簇第三句。"),
            Utterance(rel_start_sec=15.0, rel_end_sec=22.0, speaker="SPK_00", speaker_name_hint="", text="一簇无提示句。"),
            Utterance(rel_start_sec=29.0, rel_end_sec=36.0, speaker="SPK_01", speaker_name_hint="孙三", text="二簇第二句。"),
            Utterance(rel_start_sec=37.0, rel_end_sec=44.0, speaker="SPK_01", speaker_name_hint="", text="二簇无提示句。"),
            Utterance(rel_start_sec=49.0, rel_end_sec=53.0, speaker="SPK_02", speaker_name_hint="未知", text="三簇通用提示句。"),
            Utterance(rel_start_sec=54.0, rel_end_sec=57.0, speaker="SPK_02", speaker_name_hint="", text="三簇无提示句。"),
        ],
    )

    merged = merge_chunks(
        [chunk0, chunk1],
        speaker_windows=[win0, win1],
        speaker_cluster_threshold=0.55,
    )
    by_text = {u.text: u for u in merged.utterances}

    # 簇1：零星误标“赵二”与留空均被统一纠偏为“陈一”
    for t in ("一簇第一句。", "一簇第二句。", "赵二你看一下这个接口。", "一簇第三句。", "一簇无提示句。"):
        assert by_text[t].speaker == "发言人 1"
        assert by_text[t].speaker_name_hint == "陈一"

    # 簇2：占比 2/3 < 0.7，补全空值但不覆盖已有非空提示“周四”
    assert by_text["二簇无提示句。"].speaker == "发言人 2"
    assert by_text["二簇无提示句。"].speaker_name_hint == "孙三"
    assert by_text["二簇疑似误标句。"].speaker == "发言人 2"
    assert by_text["二簇疑似误标句。"].speaker_name_hint == "周四"

    # 簇3：单次出现“吴五”（count=1 < 2），仅补全空值，不覆盖“未知”
    assert by_text["三簇无提示句。"].speaker == "发言人 3"
    assert by_text["三簇无提示句。"].speaker_name_hint == "吴五"
    assert by_text["三簇通用提示句。"].speaker == "发言人 3"
    assert by_text["三簇通用提示句。"].speaker_name_hint == "未知"
