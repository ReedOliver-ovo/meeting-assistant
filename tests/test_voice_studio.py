"""团队声纹可视化标注工作台（Voice Studio）与 VoiceprintStore 增强单元测试。"""

from __future__ import annotations

import base64
import json
import math
import shutil
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from meeting_assistant.bundle import AudioFiles, FrameEntry, MeetingBundle, MeetingMeta
from meeting_assistant.config import AppConfig, LocalSpeechConfig, PathsConfig
from meeting_assistant.local_speech import (
    LocalSpeakerProfile,
    LocalSpeechRuntime,
    SpeakerSegment,
    VoiceprintStore,
    WindowSpeakerData,
)
import meeting_assistant.tray as tray_mod
import meeting_assistant.voice_studio as vs_mod
from meeting_assistant.voice_studio import (
    VoiceStudioServer,
    build_meeting_recommendations,
)


def _write_tone_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    segments: list[tuple[float, float, float]] | None = None,
) -> Path:
    """生成由多个 (duration_sec, freq_hz, amp) 拼接的单声道 16-bit WAV 文件。"""
    if segments is None:
        segments = [(2.0, 440.0, 0.5)]
    parts: list[np.ndarray] = []
    for dur, freq, amp in segments:
        n = int(round(sample_rate * dur))
        if n <= 0:
            continue
        if amp <= 0.0 or freq <= 0.0:
            parts.append(np.zeros(n, dtype="<i2"))
        else:
            t = np.arange(n, dtype=np.float32) / float(sample_rate)
            sig = (amp * np.sin(2.0 * math.pi * freq * t) * 32767.0).astype("<i2")
            parts.append(sig)
    data = np.concatenate(parts) if parts else np.zeros(0, dtype="<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return path


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _make_config(tmp_path: Path) -> AppConfig:
    records_root = tmp_path / "records"
    records_root.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        paths=PathsConfig(
            records_root=records_root,
            glossary_path=records_root / "_config" / "glossary.md",
            template_path=records_root / "_config" / "templates" / "default.md",
        ),
        local_speech=LocalSpeechConfig(
            enabled=True,
            voiceprint_threshold=0.58,
            voiceprint_min_margin=0.05,
        ),
    )


class _DummyStream:
    def __init__(self) -> None:
        self.samples: np.ndarray = np.zeros(0, dtype=np.float32)

    def accept_waveform(self, _sr: int, samples: np.ndarray) -> None:
        self.samples = np.asarray(samples, dtype=np.float32)

    def input_finished(self) -> None:
        return None


class _FixedVectorExtractor:
    def __init__(self, vec: list[float]) -> None:
        self._vec = np.asarray(vec, dtype=np.float32)

    def create_stream(self) -> _DummyStream:
        return _DummyStream()

    def is_ready(self, stream: _DummyStream) -> bool:
        return stream.samples.size > 0

    def compute(self, _stream: _DummyStream) -> np.ndarray:
        return self._vec.copy()


# ---------------------------------------------------------------------------
# 1. VoiceprintStore: list_voices / remove_sample / verify_embedding
# ---------------------------------------------------------------------------


def test_voiceprint_store_remove_sample_and_verify_embedding(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("需要 ffmpeg 以执行真实音频片段截取测试")

    voices_dir = tmp_path / "voices"
    store = VoiceprintStore(voices_dir)
    wav_a = _write_tone_wav(tmp_path / "a.wav", segments=[(1.2, 440.0, 0.5)])
    wav_b = _write_tone_wav(tmp_path / "b.wav", segments=[(1.5, 880.0, 0.5)])
    fake_model = tmp_path / "cam.onnx"
    fake_model.write_bytes(b"mock")

    # 空花名册校验
    empty_res = store.verify_embedding([1.0, 0.0, 0.0, 0.0])
    assert empty_res["matched"] is False
    assert empty_res["reason"] == "empty_roster"
    assert empty_res["candidates"] == []

    # 注册张三两条样本（v1=[1,0,0,0], v2=[0,1,0,0]），均值归一化为 [0.7071, 0.7071, 0, 0]
    store.enroll(
        "张三",
        wav_a,
        Path(ffmpeg),
        fake_model,
        extractor=_FixedVectorExtractor([1.0, 0.0, 0.0, 0.0]),
    )
    store.enroll(
        "张三",
        wav_b,
        Path(ffmpeg),
        fake_model,
        extractor=_FixedVectorExtractor([0.0, 1.0, 0.0, 0.0]),
    )
    # 注册李四一条样本 [0, 0, 1, 0]
    store.enroll(
        "李四",
        wav_a,
        Path(ffmpeg),
        fake_model,
        extractor=_FixedVectorExtractor([0.0, 0.0, 1.0, 0.0]),
    )

    listed = {row["name"]: row for row in store.list_voices()}
    assert listed["张三"]["sample_count"] == 2
    assert len(listed["张三"]["sample_details"]) == 2
    assert listed["张三"]["total_duration_sec"] == pytest.approx(2.7, abs=0.15)
    first_detail = listed["张三"]["sample_details"][0]
    second_detail = listed["张三"]["sample_details"][1]
    assert first_detail["file"].startswith("samples/")
    assert first_detail["filename"].endswith(".wav")
    assert first_detail["duration_sec"] > 1.0
    assert first_detail["added_at"]

    # 删除非法穿越路径被拒绝
    bad_rm = store.remove_sample("张三", "../index.json")
    assert bad_rm["removed"] is False

    # 用纯文件名删除张三第二条样本 -> 均值应精确恢复为 [1, 0, 0, 0]
    second_disk = voices_dir / second_detail["file"]
    assert second_disk.is_file()
    rm1 = store.remove_sample("张三", second_detail["filename"])
    assert rm1["removed"] is True
    assert rm1["person_removed"] is False
    assert rm1["remaining_samples"] == 1
    assert not second_disk.exists()

    # verify_embedding 命中张三
    hit = store.verify_embedding([0.99, 0.1, 0.0, 0.0], threshold=0.58, min_margin=0.05, top_k=5)
    assert hit["matched"] is True
    assert hit["matched_name"] == "张三"
    assert hit["reason"] == "matched"
    assert hit["matched_score"] > 0.98
    assert hit["candidates"][0]["name"] == "张三"
    assert len(hit["candidates"]) == 2

    # 低于阈值
    low = store.verify_embedding([0.1, 0.0, 0.1, 0.99], threshold=0.58, min_margin=0.05)
    assert low["matched"] is False
    assert low["matched_name"] == ""
    assert low["reason"] == "below_threshold"

    # 冠亚军分差不足（张三 [1,0,0,0] 与李四 [0,0,1,0] 夹角相近）
    amb = store.verify_embedding([0.72, 0.0, 0.69, 0.0], threshold=0.58, min_margin=0.05)
    assert amb["matched"] is False
    assert amb["reason"] == "ambiguous_margin"
    assert len(amb["candidates"]) == 2

    # 删除张三最后一条样本 -> 自动移除该人
    rm2 = store.remove_sample("张三", first_detail["file"])
    assert rm2["removed"] is True
    assert rm2["person_removed"] is True
    assert rm2["remaining_samples"] == 0
    assert [row["name"] for row in store.list_voices()] == ["李四"]


# ---------------------------------------------------------------------------
# 2. VoiceStudioServer 安全校验、响应头、静态页与路径穿越拦截
# ---------------------------------------------------------------------------


def test_voice_studio_security_auth_headers_and_traversal(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    # 在 _config 下放一个敏感测试文件确保不能穿越读出
    secret_file = cfg.paths.records_root / "_config" / "secret.txt"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    # 建一个合法会议目录
    m_dir = cfg.paths.records_root / "2026-01-01_10-00-00_demo"
    (m_dir / "frames").mkdir(parents=True, exist_ok=True)
    (m_dir / "meta.json").write_text("{}", encoding="utf-8")

    server = VoiceStudioServer(cfg, port=0)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.port}"

        # 无 token / 错 token 访问首页均 403
        st, hdrs, _ = _http_request(f"{base}/")
        assert st == 403
        assert hdrs["x-content-type-options"] == "nosniff"
        assert hdrs["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in hdrs["content-security-policy"]
        assert hdrs["cross-origin-resource-policy"] == "same-origin"
        assert hdrs["referrer-policy"] == "no-referrer"

        st, _, _ = _http_request(f"{base}/?token=wrong-token")
        assert st == 403

        # 正确 token 访问首页返回 200 HTML 且符合现代主题/弹窗/防 XSS 规范
        st, hdrs, body = _http_request(server.url)
        assert st == 200
        assert "text/html" in hdrs["content-type"]
        html_text = body.decode("utf-8")
        assert '<meta name="color-scheme" content="light dark">' in html_text
        assert "light-dark(" in html_text
        assert "<dialog" in html_text
        assert "overscroll-behavior: contain" in html_text
        assert "innerHTML" not in html_text
        assert "outerHTML" not in html_text
        assert "insertAdjacentHTML" not in html_text

        # API 无 token / 错 token / cross-site 均返回 403
        st, _, _ = _http_request(f"{base}/api/bootstrap")
        assert st == 403

        st, _, _ = _http_request(f"{base}/api/bootstrap", headers={"X-Studio-Token": "bad"})
        assert st == 403

        st, _, _ = _http_request(
            f"{base}/api/bootstrap",
            headers={"X-Studio-Token": server.token, "Sec-Fetch-Site": "cross-site"},
        )
        assert st == 403

        # 路径穿越测试（frames / samples / load-meeting）
        for bad_url in (
            f"{base}/api/meetings/..%2F_config/frames/secret.txt?token={server.token}",
            f"{base}/api/meetings/2026-01-01_10-00-00_demo/frames/..%2Fmeta.json?token={server.token}",
            f"{base}/api/voices/samples/..%2Findex.json?token={server.token}",
            f"{base}/api/voices/samples/..%5Cindex.json?token={server.token}",
        ):
            st, _, raw = _http_request(bad_url)
            assert st in (403, 404)
            assert b"TOP_SECRET" not in raw

        st, _, _ = _http_request(
            f"{base}/api/media/load-meeting",
            method="POST",
            headers={"X-Studio-Token": server.token},
            json_body={"meeting_id": "../_config"},
        )
        assert st == 403
    finally:
        server.stop()
        assert server.is_running is False


# ---------------------------------------------------------------------------
# 3. 媒体 206 Range 流式播放、会议加载、关键帧与推荐独白
# ---------------------------------------------------------------------------


def test_voice_studio_range_streaming_meeting_load_and_recommendations(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    # 写入 glossary.md 测试人名建议
    cfg.paths.glossary_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.glossary_path.write_text(
        "# 花名册\n\n## 参会人员\n\n| 姓名 | 角色 |\n| --- | --- |\n"
        "| 本机录制人（[我]） | 主持人 |\n| 张伟 | 架构 |\n| Alice | 前端 |\n",
        encoding="utf-8",
    )

    # 构造一个完整会议目录（含音频、关键帧、spk_000.json 与 timeline.md）
    meeting_id = "2026-04-01_14-00-00_weekly"
    bundle = MeetingBundle(cfg.paths.records_root / meeting_id)
    bundle.ensure_dirs()
    audio_path = _write_tone_wav(
        bundle.root / "audio_remote.opus",
        segments=[(2.0, 440.0, 0.5)],
    )
    # 写两张真实 WebP 关键帧
    f1 = bundle.frames_dir / "f_0001_00m05s.webp"
    f2 = bundle.frames_dir / "f_0002_00m18s_MARK.webp"
    Image.new("RGB", (64, 36), (30, 80, 150)).save(f1, format="WEBP")
    Image.new("RGB", (64, 36), (180, 70, 40)).save(f2, format="WEBP")

    meta = MeetingMeta(
        meeting_id=meeting_id,
        title="周会同步",
        duration_sec=45.0,
        audio_mode="dual_track",
        audio_files=AudioFiles(remote="audio_remote.opus"),
        frames=[
            FrameEntry(offset_sec=5.0, file="frames/f_0001_00m05s.webp", is_mark=False),
            FrameEntry(offset_sec=18.0, file="frames/f_0002_00m18s_MARK.webp", is_mark=True),
        ],
    )
    bundle.write_meta(meta)

    # 构造 spk_000.json：SPK_00 在 [2, 11] 干净独白 9s，在 [15, 22] 与 SPK_01 [16, 18] 部分重叠
    spk_data = WindowSpeakerData(
        chunk_index=0,
        start_sec=0.0,
        end_sec=45.0,
        segments=[
            SpeakerSegment(rel_start_sec=2.0, rel_end_sec=11.0, local_speaker="SPK_00"),
            SpeakerSegment(rel_start_sec=15.0, rel_end_sec=22.0, local_speaker="SPK_00"),
            SpeakerSegment(rel_start_sec=16.0, rel_end_sec=18.0, local_speaker="SPK_01"),
            SpeakerSegment(rel_start_sec=25.0, rel_end_sec=35.0, local_speaker="SPK_01"),
        ],
        profiles=[
            LocalSpeakerProfile(local_speaker="SPK_00", total_speech_sec=16.0, embedding=[1.0, 0.0, 0.0, 0.0]),
            LocalSpeakerProfile(local_speaker="SPK_01", total_speech_sec=12.0, embedding=[0.0, 1.0, 0.0, 0.0]),
        ],
    )
    (bundle.chunks_dir / "spk_000.json").write_text(spk_data.model_dump_json(indent=2), encoding="utf-8")
    bundle.write_timeline(
        "# 会议音画时间轴\n\n## 完整音画时间轴\n\n"
        "- **[00:02-00:11] 发言人 1（疑似：张伟）**：今天先过一下接口重构进度和排期。\n"
        "- **[00:12-00:14] [我]**：好的我记录一下。\n"
        "- **[00:25-00:35] 发言人 2（疑似：Alice）**：前端波形时间轴和声纹花名册已经联调完成。\n"
    )

    server = VoiceStudioServer(cfg, port=0)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        hdr = {"X-Studio-Token": server.token}

        # bootstrap 检查
        st, _, raw = _http_request(f"{base}/api/bootstrap", headers=hdr)
        assert st == 200
        boot = json.loads(raw.decode("utf-8"))
        assert "张伟" in boot["name_suggestions"]
        assert "Alice" in boot["name_suggestions"]
        assert len(boot["meetings"]) == 1
        assert boot["meetings"][0]["meeting_id"] == meeting_id
        assert boot["meetings"][0]["has_spk_data"] is True

        # 加载会议
        st, _, raw = _http_request(
            f"{base}/api/media/load-meeting",
            method="POST",
            headers=hdr,
            json_body={"meeting_id": meeting_id},
        )
        assert st == 200
        loaded = json.loads(raw.decode("utf-8"))
        media_id = loaded["media"]["media_id"]
        assert len(loaded["frames"]) == 2
        assert loaded["frames"][1]["is_mark"] is True

        recs = loaded["recommendations"]
        assert len(recs) >= 2
        # 第一位发言人最佳推荐应为纯净 9s 段 [2.0, 11.0]
        spk1_recs = [r for r in recs if r["speaker"] == "发言人 1"]
        assert spk1_recs[0]["start_sec"] == pytest.approx(2.0, abs=0.1)
        assert spk1_recs[0]["end_sec"] == pytest.approx(11.0, abs=0.1)
        assert spk1_recs[0]["name_hint"] == "张伟"
        assert "接口重构" in spk1_recs[0]["text_preview"]

        # 关键帧图片访问
        st, f_hdrs, img_bytes = _http_request(f"{base}{loaded['frames'][0]['url']}")
        assert st == 200
        assert f_hdrs["content-type"] == "image/webp"
        assert img_bytes == f1.read_bytes()

        # 完整 200 流式下载 & 206 Range 精确字节切片
        full_bytes = audio_path.read_bytes()
        st, s_hdrs, body_full = _http_request(f"{base}/api/media/{media_id}/stream?token={server.token}")
        assert st == 200
        assert s_hdrs["accept-ranges"] == "bytes"
        assert body_full == full_bytes

        st, r_hdrs, body_part = _http_request(
            f"{base}/api/media/{media_id}/stream?token={server.token}",
            headers={"Range": "bytes=0-99"},
        )
        assert st == 206
        assert r_hdrs["content-range"] == f"bytes 0-99/{len(full_bytes)}"
        assert len(body_part) == 100
        assert body_part == full_bytes[:100]

        # 越界 Range 返回 416
        st, _, _ = _http_request(
            f"{base}/api/media/{media_id}/stream?token={server.token}",
            headers={"Range": f"bytes={len(full_bytes) + 10}-{len(full_bytes) + 20}"},
        )
        assert st == 416
    finally:
        server.stop()

    # 额外测试无 spk_*.json 时的 timeline.md 兜底推荐
    old_bundle = MeetingBundle(cfg.paths.records_root / "2025-12-01_09-00-00_legacy")
    old_bundle.ensure_dirs()
    old_bundle.write_timeline(
        "# 时间轴\n\n"
        "- **[00:05-00:13] Speaker 1（疑似：陈明）**：旧版会议没有声纹缓存也可以推荐独白段。\n"
        "- **[00:14-00:20] [我]**：本机麦克风发言不会出现在远端推荐中。\n"
    )
    fallback_recs = build_meeting_recommendations(old_bundle.root, cfg)
    assert len(fallback_recs) == 1
    assert fallback_recs[0]["speaker"] == "Speaker 1"
    assert fallback_recs[0]["name_hint"] == "陈明"
    assert fallback_recs[0]["duration_sec"] == pytest.approx(8.0, abs=0.1)


# ---------------------------------------------------------------------------
# 4. 波形提取、人声检测、批量入库、试测认人、样本回听与删除全闭环
# ---------------------------------------------------------------------------


def test_voice_studio_waveform_batch_enroll_verify_and_delete_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("需要 ffmpeg 以执行波形提取与声纹裁切测试")

    cfg = _make_config(tmp_path)
    # 构造 6 秒音频：0~2.2s 440Hz(张三)，2.2~3.5s 静音，3.5~5.8s 1200Hz(Alice)
    wav_path = _write_tone_wav(
        tmp_path / "meeting_sample.wav",
        segments=[
            (2.2, 440.0, 0.55),
            (1.3, 0.0, 0.0),
            (2.3, 1200.0, 0.55),
        ],
    )

    fake_model = tmp_path / "campplus.onnx"
    fake_model.write_bytes(b"fake-onnx")

    # 按音频主频区分不同“说话人”向量（低频 -> 张三 [1,0,0,0]，高频 -> Alice [0,1,0,0]）
    def _mock_extract_embedding(
        _self: LocalSpeechRuntime,
        samples: np.ndarray,
        _config: AppConfig,
        *,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        spectrum = np.abs(np.fft.rfft(arr))
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sample_rate))
        dom_freq = float(freqs[int(np.argmax(spectrum))]) if spectrum.size > 0 else 0.0
        if dom_freq < 800.0:
            return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    runtime = LocalSpeechRuntime()
    monkeypatch.setattr(vs_mod, "is_sherpa_available", lambda: True)
    monkeypatch.setattr(
        vs_mod,
        "resolve_model_artifact",
        lambda _dir, key: {"model": fake_model} if key == "speaker_embedding" else None,
    )
    monkeypatch.setattr(LocalSpeechRuntime, "extract_embedding", _mock_extract_embedding)

    server = VoiceStudioServer(cfg, port=0, runtime=runtime)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        hdr = {"X-Studio-Token": server.token}

        # 测试 POST /api/media/pick（先取消再选中）
        monkeypatch.setattr(vs_mod, "pick_local_media_file", lambda: None)
        st, _, raw = _http_request(f"{base}/api/media/pick", method="POST", headers=hdr, json_body={})
        assert st == 200
        assert json.loads(raw.decode("utf-8"))["cancelled"] is True

        monkeypatch.setattr(vs_mod, "pick_local_media_file", lambda: wav_path)
        st, _, raw = _http_request(f"{base}/api/media/pick", method="POST", headers=hdr, json_body={})
        assert st == 200
        pick_data = json.loads(raw.decode("utf-8"))
        assert pick_data["cancelled"] is False
        media_id = pick_data["media"]["media_id"]

        # GET /api/media/<id>/waveform
        st, _, raw = _http_request(f"{base}/api/media/{media_id}/waveform?bins=120", headers=hdr)
        assert st == 200
        wf = json.loads(raw.decode("utf-8"))
        assert wf["num_bins"] == 120
        assert len(wf["peaks"]) == 120
        assert all(0.0 <= p <= 1.0 for p in wf["peaks"])
        assert max(wf["peaks"]) >= 0.9
        # 中间静音段峰值应接近 0
        assert min(wf["peaks"][48:68]) < 0.05

        # POST /api/media/<id>/detect-speech（Silero 未就绪 -> 回退 ffmpeg silencedetect）
        st, _, raw = _http_request(
            f"{base}/api/media/{media_id}/detect-speech",
            method="POST",
            headers=hdr,
            json_body={},
        )
        assert st == 200
        vad_data = json.loads(raw.decode("utf-8"))
        assert vad_data["engine"] == "ffmpeg_silencedetect"
        assert len(vad_data["segments"]) >= 1

        # POST /api/voices/batch-enroll（一次批量注册张三 2 条 + Alice 1 条）
        st, _, raw = _http_request(
            f"{base}/api/voices/batch-enroll",
            method="POST",
            headers=hdr,
            json_body={
                "media_id": media_id,
                "items": [
                    {"name": "张三", "start_sec": 0.1, "end_sec": 1.0},
                    {"name": "张三", "start_sec": 1.1, "end_sec": 2.0},
                    {"name": "Alice", "start_sec": 3.7, "end_sec": 5.5},
                ],
            },
        )
        assert st == 200
        enrolled = json.loads(raw.decode("utf-8"))
        assert enrolled["enrolled_count"] == 3
        assert enrolled["failed_count"] == 0
        voices_by_name = {v["name"]: v for v in enrolled["voices"]}
        assert voices_by_name["张三"]["sample_count"] == 2
        assert voices_by_name["Alice"]["sample_count"] == 1

        # POST /api/voices/verify（试测低频段 -> 命中张三；试测高频段 -> 命中 Alice）
        st, _, raw = _http_request(
            f"{base}/api/voices/verify",
            method="POST",
            headers=hdr,
            json_body={"media_id": media_id, "start_sec": 0.2, "end_sec": 1.5},
        )
        assert st == 200
        ver1 = json.loads(raw.decode("utf-8"))
        assert ver1["matched"] is True
        assert ver1["matched_name"] == "张三"
        assert ver1["candidates"][0]["name"] == "张三"

        st, _, raw = _http_request(
            f"{base}/api/voices/verify",
            method="POST",
            headers=hdr,
            json_body={"media_id": media_id, "start_sec": 3.8, "end_sec": 5.2},
        )
        assert st == 200
        ver2 = json.loads(raw.decode("utf-8"))
        assert ver2["matched"] is True
        assert ver2["matched_name"] == "Alice"

        # GET /api/voices/samples/<file>（200 与 206 回听）
        sample_filename = voices_by_name["张三"]["sample_details"][0]["filename"]
        st, s_hdrs, wav_bytes = _http_request(
            f"{base}/api/voices/samples/{sample_filename}?token={server.token}"
        )
        assert st == 200
        assert s_hdrs["content-type"] == "audio/wav"
        assert wav_bytes[:4] == b"RIFF"

        st, _, wav_part = _http_request(
            f"{base}/api/voices/samples/{sample_filename}?token={server.token}",
            headers={"Range": "bytes=0-43"},
        )
        assert st == 206
        assert len(wav_part) == 44

        # DELETE /api/voices/sample（删除张三 1 条，仍保留 1 条）
        st, _, raw = _http_request(
            f"{base}/api/voices/sample",
            method="DELETE",
            headers=hdr,
            json_body={"name": "张三", "sample_file": sample_filename},
        )
        assert st == 200
        del_s = json.loads(raw.decode("utf-8"))
        assert del_s["result"]["removed"] is True
        assert del_s["result"]["person_removed"] is False
        assert del_s["result"]["remaining_samples"] == 1

        # DELETE /api/voices/person（整人删除 Alice）
        st, _, raw = _http_request(
            f"{base}/api/voices/person",
            method="DELETE",
            headers=hdr,
            json_body={"name": "Alice"},
        )
        assert st == 200
        del_p = json.loads(raw.decode("utf-8"))
        assert del_p["removed"] is True
        assert [v["name"] for v in del_p["voices"]] == ["张三"]
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 5. tray.py 展开面板按钮与按需懒启动校验
# ---------------------------------------------------------------------------


def test_tray_voice_studio_button_and_lazy_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, en: bool(en))

    opened_urls: list[str] = []
    monkeypatch.setattr(vs_mod.webbrowser, "open", lambda url: opened_urls.append(url) or True)

    app = tray_mod.MeetingTrayApp(cfg, self_test=True)
    try:
        app._build_overlay_ui()
        # 展开面板必须包含 _btn_voice_studio 且启动时不提前启动 HTTP 服务
        assert app._btn_voice_studio is not None
        assert "声纹库" in str(app._btn_voice_studio.cget("text"))
        assert app._voice_studio is None

        # 显式触发 open_voice_studio 后按需启动并调用浏览器
        app._handle_event("open_voice_studio", None)
        assert app._voice_studio is not None
        assert app._voice_studio.is_running is True
        assert len(opened_urls) == 1
        assert opened_urls[0] == app._voice_studio.url

        studio_ref = app._voice_studio
        app._shutdown()
        assert app._voice_studio is None
        assert studio_ref.is_running is False
    finally:
        app._shutdown()


def test_voice_studio_html_favicon_matches_asset() -> None:
    """校验 voice_studio.html 内嵌 Favicon 与 favicon-64.png 完全一致。"""
    assets_dir = Path(vs_mod.__file__).resolve().parent / "assets"
    favicon_png = assets_dir / "favicon-64.png"
    html_path = assets_dir / "voice_studio.html"

    assert favicon_png.is_file()
    assert html_path.is_file()

    expected_b64 = base64.b64encode(favicon_png.read_bytes()).decode("ascii")
    expected_tag = f'<link rel="icon" type="image/png" href="data:image/png;base64,{expected_b64}">'
    expected_brand_icon = f'<img class="brand-icon" src="data:image/png;base64,{expected_b64}"'
    html_text = html_path.read_text(encoding="utf-8")
    assert expected_tag in html_text
    assert expected_brand_icon in html_text
    assert '<span class="brand-dot"' not in html_text
