"""核心管线单元测试：关键帧分块去重、时间轴跨片重叠去重、数据包状态流转与 CLI 预检。"""

from __future__ import annotations

import base64
import json
import math
import ssl
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from google.genai import errors as genai_errors
from PIL import Image

from meeting_assistant import transcriber as transcriber_mod
from meeting_assistant.audio_capture import (
    DriftCompensatedTrackWriter,
    DualTrackAudioRecorder,
    SessionClock,
    transcode_pcm_bytes_to_opus,
)
from meeting_assistant.bundle import (
    AudioFiles,
    FrameEntry,
    MarkEntry,
    MeetingBundle,
    MeetingMeta,
    claim_next_pending_bundle,
    scan_pending_bundles,
)
from meeting_assistant.cli import main as cli_main
from meeting_assistant.config import (
    PROJECT_ROOT,
    AppConfig,
    LlmConfig,
    MinutesConfig,
    OrcaConfig,
    PathsConfig,
    PublishConfig,
    TranscribeConfig,
    get_llm_api_key,
    load_config,
    normalize_thinking_level,
    redact_secret,
    resolve_minutes_base_url,
    resolve_minutes_delivery,
    resolve_minutes_model,
    resolve_minutes_protocol,
    resolve_minutes_thinking_level,
)
from meeting_assistant.frame_dedup import KeyframeDeduplicator
from meeting_assistant import config as config_mod
from meeting_assistant import html_renderer as html_renderer_mod
from meeting_assistant import llm_client as llm_client_mod
from meeting_assistant import minutes_generator as minutes_mod
from meeting_assistant import publisher as publisher_mod
from meeting_assistant.html_renderer import (
    render_bundle_html,
    render_minutes_markdown_to_html,
)
from meeting_assistant.publisher import (
    generate_share_id,
    is_valid_share_id,
    publish_bundle,
    unpublish_bundle,
)
from meeting_assistant.llm_client import (
    build_gemini_http_options,
    build_gemini_thinking_config,
    build_openai_reasoning_effort,
    call_llm_markdown,
    call_openai_structured,
    extract_json_text,
    resolve_openai_chat_completions_url,
    strip_markdown_fences,
)
from meeting_assistant.minutes_generator import DEFAULT_MINUTES_TEMPLATE, generate_minutes
from meeting_assistant.timeline_merger import (
    AbsoluteUtterance,
    ChunkResult,
    ChunkTranscription,
    MicTranscription,
    MicUtterance,
    ScreenFact,
    Utterance,
    merge_and_write_timeline,
    merge_chunks,
)
from meeting_assistant.transcriber import (
    API_HTTP_TIMEOUT_MS,
    MAX_API_RETRIES,
    _call_gemini_structured,
    _transcribe_mic_track,
    compute_chunk_window,
    extract_speech_segments_from_silencedetect,
    get_global_api_semaphore,
    group_mic_speech_windows,
    plan_chunks,
    select_frames_for_chunk,
    transcribe_bundle,
    transcribe_live_mic_window,
    transcribe_live_remote_window,
)


def _solid_image(width: int, height: int, gray: int) -> Image.Image:
    arr = np.full((height, width, 3), gray, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _image_with_block_patch(
    width: int,
    height: int,
    base_gray: int,
    patch_gray: int,
    *,
    row_slice: slice,
    col_slice: slice,
) -> Image.Image:
    arr = np.full((height, width, 3), base_gray, dtype=np.uint8)
    arr[row_slice, col_slice, :] = patch_gray
    return Image.fromarray(arr, mode="RGB")


class TestKeyframeDeduplicator:
    def test_black_frame_skipped_and_first_valid_saved(self, tmp_path: Path) -> None:
        dedup = KeyframeDeduplicator(tmp_path / "frames")

        black = _solid_image(320, 180, 2)
        assert dedup.feed(black, offset_sec=0.0) is None
        assert len(dedup.frames) == 0

        first = _solid_image(320, 180, 120)
        entry = dedup.feed(first, offset_sec=2.0)
        assert entry is not None
        assert entry.file == "f_0001_00m02s.webp"
        assert (tmp_path / "frames" / entry.file).is_file()

    def test_block_change_detection_and_stabilize_debounce(self, tmp_path: Path) -> None:
        dedup = KeyframeDeduplicator(
            tmp_path / "frames",
            frame_stabilize_sec=1.5,
            frame_min_gap_sec=5.0,
            frame_diff_threshold=0.035,
            frame_max_width=1920,
        )

        base = _solid_image(320, 180, 40)
        # 仅修改左上 1/16 子块（全局差约 0.8/16 = 0.05，或更精细控制全局差 ~0.025 但单块差 ~0.4 -> 0.4*0.6=0.24 >= 0.035）
        # 单块 4x4 之一高 45 宽 80：像素差 100/255 ≈ 0.392，全局均值差 0.392/16 ≈ 0.0245 (<0.035)，但子块得分 0.392*0.6 ≈ 0.235 (>=0.035)
        local_changed_1 = _image_with_block_patch(
            320, 180, 40, 140, row_slice=slice(0, 45), col_slice=slice(0, 80)
        )
        local_changed_2 = _image_with_block_patch(
            320, 180, 40, 220, row_slice=slice(0, 45), col_slice=slice(0, 80)
        )

        # t=0s 首帧保存
        e1 = dedup.feed(base, offset_sec=0.0)
        assert e1 is not None

        # t=4s 在 min_gap_sec(5s) 内，变化不触发
        assert dedup.feed(local_changed_1, offset_sec=4.0) is None

        # t=6s 超过 min_gap_sec，局部子块变化触发候选，但尚未停稳不立即落盘
        assert dedup.feed(local_changed_1, offset_sec=6.0) is None

        # t=8s 仍在滚动/变化（与上一帧差异大），继续等待防抖不落盘
        assert dedup.feed(local_changed_2, offset_sec=8.0) is None

        # t=10s 与上一帧一致（停稳）且距候选触发(6s) >= 1.5s -> 落盘清晰稳定帧
        e2 = dedup.feed(local_changed_2, offset_sec=10.0)
        assert e2 is not None
        assert e2.file == "f_0002_00m10s.webp"
        assert e2.diff_score >= 0.035

    def test_mark_frame_immediate_and_flush_and_resize(self, tmp_path: Path) -> None:
        dedup = KeyframeDeduplicator(
            tmp_path / "frames",
            frame_max_width=1920,
            frame_min_gap_sec=5.0,
            frame_stabilize_sec=1.5,
        )

        wide_img = _solid_image(2560, 1440, 80)
        e1 = dedup.feed(wide_img, offset_sec=0.0)
        assert e1 is not None
        with Image.open(tmp_path / "frames" / e1.file) as saved:
            assert saved.width == 1920
            assert saved.height == 1080

        # 距离首帧仅 1 秒且画面无变化，但 is_mark=True 必须无条件立即落盘
        e_mark = dedup.feed(wide_img, offset_sec=1.0, is_mark=True)
        assert e_mark is not None
        assert e_mark.is_mark is True
        assert e_mark.file == "f_0002_00m01s_MARK.webp"

        # 触发候选后立即结束流，flush() 应收尾落盘
        changed = _solid_image(320, 180, 200)
        assert dedup.feed(changed, offset_sec=10.0) is None
        e_flush = dedup.flush()
        assert e_flush is not None
        assert e_flush.file == "f_0003_00m10s.webp"


class TestTimelineMergerAndPlanning:
    def test_plan_chunks_overlap_and_tail_merge(self) -> None:
        # 20分钟 -> 2片：0~720, 715~1200.0
        plans = plan_chunks(1200.0, chunk_duration_sec=720, chunk_overlap_sec=5)
        assert len(plans) == 2
        assert (plans[0].start_sec, plans[0].end_sec) == (0.0, 720.0)
        assert (plans[1].start_sec, plans[1].end_sec) == (715.0, 1200.0)

        # 尾片 < 30s 合并入上一片
        short_tail = plan_chunks(740.0, chunk_duration_sec=720, chunk_overlap_sec=5)
        assert len(short_tail) == 1
        assert (short_tail[0].start_sec, short_tail[0].end_sec) == (0.0, 740.0)

    def test_merge_chunks_overlap_dedup_and_absolute_time(self, tmp_path: Path) -> None:
        c0 = ChunkResult(
            chunk_index=0,
            start_sec=0.0,
            end_sec=720.0,
            audio_file="audio_chunk_000.ogg",
            utterances=[
                Utterance(
                    rel_start_sec=10.0,
                    rel_end_sec=18.0,
                    speaker="Speaker 1",
                    speaker_name_hint="Alice",
                    text="今天重点评审一下 StreamFileParser 的流式解析改造方案。",
                ),
                # 落在 715~720 重叠区，且在片尾被轻微截断
                Utterance(
                    rel_start_sec=716.0,
                    rel_end_sec=719.8,
                    speaker="Speaker 2",
                    text="那 PluginRegistry 的注册逻辑我们就放到",
                ),
            ],
            screen_facts=[
                ScreenFact(
                    frame_file="f_0001_00m10s.webp",
                    rel_offset_sec=10.0,
                    scene_type="IDE代码",
                    visible_identifiers=["StreamFileParser", "PluginRegistry"],
                    summary="展示结构化文件解析器源码",
                ),
                ScreenFact(
                    frame_file="f_0002_11m56s.webp",
                    rel_offset_sec=716.0,
                    scene_type="IDE代码",
                    visible_identifiers=["PluginRegistry"],
                    summary="切换至注册表实现",
                ),
            ],
        )

        c1 = ChunkResult(
            chunk_index=1,
            start_sec=715.0,
            end_sec=1200.0,
            audio_file="audio_chunk_001.ogg",
            utterances=[
                # 与上一片 716s 重叠但本片完整，应替换截断句而非重复输出
                Utterance(
                    rel_start_sec=1.0,
                    rel_end_sec=7.5,
                    speaker="Speaker 2",
                    text="那 PluginRegistry 的注册逻辑我们就放到 SPI 扩展点里面统一托管。",
                ),
                Utterance(
                    rel_start_sec=15.0,
                    rel_end_sec=22.0,
                    speaker="Speaker 1",
                    text="可以，顺便把 SQLite 的兼容性单测补上。",
                ),
            ],
            screen_facts=[
                # 同一关键帧落在重叠区，应自动去重合并标识符
                ScreenFact(
                    frame_file="f_0002_11m56s.webp",
                    rel_offset_sec=1.0,
                    scene_type="IDE代码",
                    visible_identifiers=["PluginRegistry", "PluginProvider"],
                    summary="切换至注册表实现并展示 SPI Provider 接口定义",
                ),
            ],
        )

        meta = MeetingMeta(
            meeting_id="2026-01-15_10-00-00",
            duration_sec=1200.0,
            source_type="imported_video",
            audio_mode="single_mixed",
            audio_files=AudioFiles(mix="audio_mix.opus"),
            marks=[MarkEntry(offset_sec=12.0, note="核心接口评审", frame_file="f_0001_00m10s.webp")],
            frames=[
                FrameEntry(offset_sec=10.0, file="f_0001_00m10s.webp"),
                FrameEntry(offset_sec=716.0, file="f_0002_11m56s.webp"),
            ],
        )
        mic_utts = [
            AbsoluteUtterance(
                abs_start_sec=725.0,
                abs_end_sec=728.0,
                speaker="[我]",
                text="好的，我记一下待办。",
                source="mic",
                chunk_index=0,
            )
        ]

        merged = merge_chunks([c0, c1], meta=meta, mic_utterances=mic_utts)
        # 共 4 条发言（c0第1句 + c1完整替换句 + mic句 + c1第2句），重叠截断句无重复
        assert len(merged.utterances) == 4
        assert merged.utterances[0].abs_start_sec == 10.0
        assert merged.utterances[1].abs_start_sec == 716.0
        assert "SPI 扩展点" in merged.utterances[1].text
        assert merged.utterances[2].speaker == "[我]"
        assert merged.utterances[3].abs_start_sec == 730.0

        # 关键帧去重合并：2 张不重复，标识符去重汇总包含 3 个
        assert len(merged.screen_facts) == 2
        assert set(merged.visible_identifiers) == {
            "StreamFileParser",
            "PluginRegistry",
            "PluginProvider",
        }

        bundle = MeetingBundle(tmp_path / "2026-01-15_10-00-00")
        _, tl_path = merge_and_write_timeline(bundle, meta, [c0, c1], mic_utterances=mic_utts)
        md = tl_path.read_text(encoding="utf-8")
        assert "`StreamFileParser`" in md
        assert "`PluginProvider`" in md
        assert "[11:56-12:02]" in md
        assert "frames/f_0002_11m56s.webp" in md
        assert "[我]" in md

    def test_select_frames_preserves_marks_under_limit(self) -> None:
        frames = [
            FrameEntry(offset_sec=float(i * 10), file=f"f_{i:04d}.webp", is_mark=(i in (2, 15)))
            for i in range(20)
        ]
        chosen = select_frames_for_chunk(frames, 0.0, 200.0, max_frames=12)
        assert len(chosen) == 12
        chosen_files = {f.file for f in chosen}
        assert "f_0002.webp" in chosen_files
        assert "f_0015.webp" in chosen_files

    def test_mic_vad_silencedetect_parsing(self) -> None:
        stderr = "\n".join(
            [
                "[silencedetect @ 0x1] silence_start: 0.0",
                "[silencedetect @ 0x1] silence_end: 5.0 | silence_duration: 5.0",
                "[silencedetect @ 0x1] silence_start: 8.0",
                "[silencedetect @ 0x1] silence_end: 9.0 | silence_duration: 1.0",
                "[silencedetect @ 0x1] silence_start: 12.0",
                "[silencedetect @ 0x1] silence_end: 30.0 | silence_duration: 18.0",
                "[silencedetect @ 0x1] silence_start: 30.1",
                "[silencedetect @ 0x1] silence_end: 40.0 | silence_duration: 9.9",
            ]
        )
        # 5~8 与 9~12 扩边 0.3s 后间距 0.4s < 1.5s 应合并为 (4.7, 12.3)；30.0~30.1 扩边后 0.7s >= 0.5s 保留或检查
        segs = extract_speech_segments_from_silencedetect(
            stderr, total_duration=40.0, pad_sec=0.3, merge_gap_sec=1.5, min_duration_sec=0.8
        )
        assert segs == [(4.7, 12.3)]


class TestBundleAndCliPrecheck:
    def test_bundle_state_flow_and_precheck_exit_codes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records_root = tmp_path / "records"
        records_root.mkdir()
        (records_root / "_config").mkdir()

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            f"[paths]\nrecords_root = '{records_root}'\n\n[orca]\nautomation_id = ''\n",
            encoding="utf-8",
        )

        # 初始无 ready_for_minutes -> precheck 静默退出码 1
        rc = cli_main(["precheck", "--config", str(cfg_file)])
        captured = capsys.readouterr()
        assert rc == 1
        assert captured.out == ""

        # 创建一个 imported 数据包 -> precheck 仍为 1
        b1 = MeetingBundle(records_root / "2026-01-15_10-00-00")
        b1.write_meta(MeetingMeta(meeting_id="2026-01-15_10-00-00", duration_sec=60.0))
        b1.write_status("imported", stats={"keyframe_count": 3})
        assert cli_main(["precheck", "--config", str(cfg_file)]) == 1
        assert capsys.readouterr().out == ""

        # 流转到 transcribing -> ready_for_minutes，stats 应保留合并
        b1.write_status("transcribing", stats={"chunk_count": 1})
        st = b1.write_status("ready_for_minutes", stats={"utterance_count": 12})
        assert st.stage == "ready_for_minutes"
        assert st.stats["keyframe_count"] == 3
        assert st.stats["utterance_count"] == 12
        assert len(scan_pending_bundles(records_root)) == 1

        # precheck 返回 0 并打印数据包路径
        rc_ok = cli_main(["precheck", "--config", str(cfg_file)])
        out_ok = capsys.readouterr().out.strip()
        assert rc_ok == 0
        assert out_ok == str(b1.root)

        # list-pending --json 返回结构化 JSON
        rc_lp = cli_main(["list-pending", "--json", "--config", str(cfg_file)])
        lp_data = json.loads(capsys.readouterr().out)
        assert rc_lp == 0
        assert len(lp_data) == 1
        assert lp_data[0]["meta"]["meeting_id"] == "2026-01-15_10-00-00"

        # trigger-bot 未配置 automation_id 时安全跳过并返回 0
        rc_tb = cli_main(["trigger-bot", "--config", str(cfg_file)])
        assert rc_tb == 0
        assert "跳过" in capsys.readouterr().out


class TestMicBatchingAndGeminiRetry:
    def test_group_mic_speech_windows_empty_and_merge_and_split(self) -> None:
        # 空输入
        assert group_mic_speech_windows([]) == []

        # 近距离短句（间隔 <= 90s）合并为一个大块；超出 90s 长静音自动切分
        segs = [
            (10.0, 14.0),
            (40.0, 45.0),   # 间隔 26s <= 90s -> 合并
            (135.0, 140.0), # 间隔 90s <= 90s -> 合并，总长 130s <= 480s
            (230.1, 235.0), # 间隔 90.1s > 90s -> 切分新大块
            (260.0, 265.0), # 间隔 25s <= 90s -> 合并入第二大块
        ]
        windows = group_mic_speech_windows(segs, max_window_sec=480.0, max_internal_gap_sec=90.0)
        assert windows == [(10.0, 140.0), (230.1, 265.0)]

        # 间隔 <= 90s 但合并后总时长超过 max_window_sec(480s) 时自动切分
        long_segs = [
            (0.0, 5.0),
            (80.0, 85.0),
            (160.0, 165.0),
            (240.0, 245.0),
            (320.0, 325.0),
            (400.0, 405.0),
            (475.0, 480.0), # 总长 480s <= 480s -> 仍在第 1 大块
            (490.0, 495.0), # 间隔 10s，但总长 495s > 480s -> 切分为第 2 大块
        ]
        long_windows = group_mic_speech_windows(
            long_segs, max_window_sec=480.0, max_internal_gap_sec=90.0
        )
        assert long_windows == [(0.0, 480.0), (490.0, 495.0)]

    def test_group_mic_speech_windows_85min_200_fragments_compressed(self) -> None:
        # 模拟 85 分钟（5100s）会议中 200 个零碎发言（每 ~25.5s 出现一段 3s 发言）
        fragments = [(round(i * 25.5, 2), round(i * 25.5 + 3.0, 2)) for i in range(200)]
        windows = group_mic_speech_windows(fragments)
        assert 1 <= len(windows) <= 15
        for start_s, end_s in windows:
            assert (end_s - start_s) <= 480.0 + 1e-6
        assert windows[0][0] == 0.0
        assert windows[-1][1] == fragments[-1][1]

    def test_transcribe_mic_track_reuses_batch_cache_and_writes_segments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundle = MeetingBundle(tmp_path / "2026-01-15_10-30-00")
        bundle.ensure_dirs()
        mic_audio = bundle.root / "audio_mic.opus"
        mic_audio.write_bytes(b"fake-mic-audio")

        # 构造两段间隔 > 90s 的有声区间，对应 2 个大块：batch 0 (10~20s) 与 batch 1 (200~215s)
        silencedetect_stderr = "\n".join(
            [
                "[silencedetect @ 0x1] silence_start: 0.0",
                "[silencedetect @ 0x1] silence_end: 10.3 | silence_duration: 10.3",
                "[silencedetect @ 0x1] silence_start: 19.7",
                "[silencedetect @ 0x1] silence_end: 200.3 | silence_duration: 180.6",
                "[silencedetect @ 0x1] silence_start: 214.7",
                "[silencedetect @ 0x1] silence_end: 300.0 | silence_duration: 85.3",
            ]
        )

        # 预置 mic_batch_000.json 模拟断点续传场景
        cached_utt = AbsoluteUtterance(
            abs_start_sec=11.0,
            abs_end_sec=15.0,
            speaker="[我]",
            text="这是已缓存的第一大块发言。",
            source="mic",
            chunk_index=0,
        )
        (bundle.chunks_dir / "mic_batch_000.json").write_text(
            json.dumps(
                {
                    "batch_index": 0,
                    "start_sec": 10.0,
                    "end_sec": 20.0,
                    "audio_file": "mic_batch_000.ogg",
                    "utterances": [cached_utt.model_dump()],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=silencedetect_stderr)

        sliced_files: list[str] = []

        def fake_slice(
            ffmpeg_path: Path, src_audio: Path, dst_audio: Path, start_sec: float, duration_sec: float
        ) -> Path:
            sliced_files.append(dst_audio.name)
            dst_audio.write_bytes(b"fake-ogg-chunk")
            return dst_audio

        called_audios: list[str] = []

        def fake_call_gemini(**kwargs: Any) -> MicTranscription:
            called_audios.append(Path(kwargs["audio_path"]).name)
            return MicTranscription(
                utterances=[
                    MicUtterance(
                        rel_start_sec=2.0,
                        rel_end_sec=6.5,
                        text="这是第二大块新转写的发言。",
                    )
                ]
            )

        monkeypatch.setattr(transcriber_mod.subprocess, "run", fake_run)
        monkeypatch.setattr(transcriber_mod, "_slice_audio_ogg", fake_slice)
        monkeypatch.setattr(transcriber_mod, "_call_gemini_structured", fake_call_gemini)

        cfg = AppConfig()
        cfg.transcribe.max_concurrency = 2

        result = _transcribe_mic_track(
            bundle=bundle,
            mic_audio=mic_audio,
            total_duration=300.0,
            glossary_text="",
            config=cfg,
            api_key="test-key",
            force=False,
        )

        # batch 0 已命中缓存应被跳过，仅切片并请求 batch 1
        assert sliced_files == ["mic_batch_001.ogg"]
        assert called_audios == ["mic_batch_001.ogg"]
        assert len(result) == 2
        assert result[0].text == "这是已缓存的第一大块发言。"
        assert result[0].abs_start_sec == 11.0
        assert result[1].text == "这是第二大块新转写的发言。"
        assert result[1].abs_start_sec == 202.0
        assert result[1].chunk_index == 1

        # 核验批次缓存与汇总缓存均已落盘
        batch1_data = json.loads((bundle.chunks_dir / "mic_batch_001.json").read_text(encoding="utf-8"))
        assert batch1_data["batch_index"] == 1
        assert batch1_data["start_sec"] == 200.0
        assert batch1_data["end_sec"] == 215.0
        assert len(batch1_data["utterances"]) == 1

        merged_raw = json.loads((bundle.chunks_dir / "mic_segments.json").read_text(encoding="utf-8"))
        assert len(merged_raw) == 2

    def test_call_gemini_rebuilds_client_on_ssl_eof_and_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio_path = tmp_path / "mic_batch_000.ogg"
        audio_path.write_bytes(b"fake-opus-bytes")

        assert MAX_API_RETRIES >= 5
        assert API_HTTP_TIMEOUT_MS == 300_000

        created_clients: list[Any] = []
        sleep_calls: list[float] = []

        class FakeClient:
            def __init__(self, *, api_key: str, http_options: Any = None) -> None:
                self.api_key = api_key
                self.http_options = http_options
                self.closed = False
                self.attempt_no = len(created_clients) + 1
                created_clients.append(self)
                self.models = SimpleNamespace(generate_content=self._generate_content)
                self.files = SimpleNamespace(delete=lambda **kw: None)

            def _generate_content(self, **kwargs: Any) -> Any:
                if self.attempt_no <= 2:
                    raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
                return SimpleNamespace(
                    parsed=MicTranscription(
                        utterances=[MicUtterance(rel_start_sec=0.5, rel_end_sec=2.0, text="重试后成功")]
                    )
                )

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr(transcriber_mod.genai, "Client", FakeClient)
        monkeypatch.setattr(transcriber_mod.time, "sleep", lambda sec: sleep_calls.append(sec))

        res = _call_gemini_structured(
            api_key="secret-api-key",
            model_name="gemini-3.8-flash",
            prompt_text="请转写",
            audio_path=audio_path,
            frame_items=[],
            schema_cls=MicTranscription,
        )

        assert isinstance(res, MicTranscription)
        assert len(res.utterances) == 1
        assert res.utterances[0].text == "重试后成功"
        # 共 3 次尝试，每次重建独立 Client 并配置 300_000ms 超时，且均在 finally 关闭
        assert len(created_clients) == 3
        assert len({id(c) for c in created_clients}) == 3
        assert all(c.closed for c in created_clients)
        assert all(c.http_options.timeout == 300_000 for c in created_clients)
        assert len(sleep_calls) == 2
        assert all(0.0 < s <= 30.0 for s in sleep_calls)

    @pytest.mark.parametrize("status_code", [401, 404])
    def test_call_gemini_fails_fast_on_non_retryable_client_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status_code: int
    ) -> None:
        audio_path = tmp_path / "mic_batch_000.ogg"
        audio_path.write_bytes(b"fake-opus-bytes")

        created_clients: list[Any] = []
        sleep_calls: list[float] = []

        class FailingClient:
            def __init__(self, *, api_key: str, http_options: Any = None) -> None:
                self.closed = False
                created_clients.append(self)
                self.models = SimpleNamespace(generate_content=self._generate_content)
                self.files = SimpleNamespace(delete=lambda **kw: None)

            def _generate_content(self, **kwargs: Any) -> Any:
                raise genai_errors.ClientError(
                    status_code, {"error": {"message": f"http {status_code} secret-api-key"}}
                )

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr(transcriber_mod.genai, "Client", FailingClient)
        monkeypatch.setattr(transcriber_mod.time, "sleep", lambda sec: sleep_calls.append(sec))

        with pytest.raises(RuntimeError) as exc_info:
            _call_gemini_structured(
                api_key="secret-api-key",
                model_name="gemini-3.8-flash",
                prompt_text="请转写",
                audio_path=audio_path,
                frame_items=[],
                schema_cls=MicTranscription,
            )

        assert "不可重试错误" in str(exc_info.value)
        assert "secret-api-key" not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)
        assert len(created_clients) == 1
        assert created_clients[0].closed is True
        assert sleep_calls == []

    def test_call_gemini_retries_on_429_client_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio_path = tmp_path / "mic_batch_000.ogg"
        audio_path.write_bytes(b"fake-opus-bytes")

        created_clients: list[Any] = []
        sleep_calls: list[float] = []

        class RateLimitedClient:
            def __init__(self, *, api_key: str, http_options: Any = None) -> None:
                self.closed = False
                self.attempt_no = len(created_clients) + 1
                created_clients.append(self)
                self.models = SimpleNamespace(generate_content=self._generate_content)
                self.files = SimpleNamespace(delete=lambda **kw: None)

            def _generate_content(self, **kwargs: Any) -> Any:
                if self.attempt_no == 1:
                    raise genai_errors.ClientError(429, {"error": {"message": "rate limited"}})
                return SimpleNamespace(
                    parsed=MicTranscription(
                        utterances=[MicUtterance(rel_start_sec=0.0, rel_end_sec=1.0, text="限流后恢复")]
                    )
                )

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr(transcriber_mod.genai, "Client", RateLimitedClient)
        monkeypatch.setattr(transcriber_mod.time, "sleep", lambda sec: sleep_calls.append(sec))

        res = _call_gemini_structured(
            api_key="secret-api-key",
            model_name="gemini-3.8-flash",
            prompt_text="请转写",
            audio_path=audio_path,
            frame_items=[],
            schema_cls=MicTranscription,
        )

        assert res.utterances[0].text == "限流后恢复"
        assert len(created_clients) == 2
        assert all(c.closed for c in created_clients)
        assert len(sleep_calls) == 1


class TestPhase1LiveWindowSemaphoreAndAtomicClaim:
    def test_transcribe_config_phase1_defaults(self) -> None:
        cfg = AppConfig()
        assert cfg.transcribe.chunk_duration_sec == 480
        assert cfg.transcribe.chunk_overlap_sec == 5
        assert cfg.transcribe.live_transcribe_enabled is True
        assert cfg.transcribe.max_concurrent_meetings == 3
        assert cfg.transcribe.global_max_api_concurrency == 6

        project_cfg = load_config(Path(__file__).resolve().parent.parent / "config.example.toml")
        assert project_cfg.transcribe.chunk_duration_sec == 480
        assert project_cfg.transcribe.chunk_overlap_sec == 5
        assert project_cfg.transcribe.live_transcribe_enabled is True
        assert project_cfg.transcribe.max_concurrent_meetings == 3
        assert project_cfg.transcribe.global_max_api_concurrency == 6
        assert project_cfg.orca.automation_id == ""
        assert not project_cfg.paths.records_root.is_absolute()

    def test_paths_config_sanitized_defaults_and_which_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ORCA_CLI_COMMAND", raising=False)
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        monkeypatch.setattr(
            "meeting_assistant.config.shutil.which",
            lambda name: r"C:\tools\bin\ffmpeg.exe" if name == "ffmpeg" else None,
        )

        defaults = PathsConfig()
        assert defaults.records_root == PROJECT_ROOT / "records"
        assert defaults.glossary_path == PROJECT_ROOT / "records" / "_config" / "glossary.md"
        assert (
            defaults.template_path
            == PROJECT_ROOT / "records" / "_config" / "templates" / "default.md"
        )

        assert defaults.ffmpeg_path == Path(r"C:\tools\bin\ffmpeg.exe")
        assert defaults.orca_cli_path == Path("orca")

        explicit = PathsConfig(ffmpeg_path=r"C:\custom\ffmpeg.exe")
        assert explicit.ffmpeg_path == Path(r"C:\custom\ffmpeg.exe")

    def test_lockless_pcm_read_before_close_and_transcode_to_opus(self, tmp_path: Path) -> None:
        sample_rate = 16000
        channels = 2
        wav_path = tmp_path / "live_remote.wav"
        writer = DriftCompensatedTrackWriter(
            wav_path,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=2,
        )

        # 生成 3 秒确定性 s16le 立体声 PCM（每秒 440Hz/880Hz 不同振幅便于逐字节校验）
        total_sec = 3
        total_frames = sample_rate * total_sec
        samples: list[int] = []
        for idx in range(total_frames):
            left = int(12000 * math.sin(2.0 * math.pi * 440.0 * idx / sample_rate))
            right = int(8000 * math.cos(2.0 * math.pi * 660.0 * idx / sample_rate))
            samples.append(left)
            samples.append(right)
        full_pcm = struct.pack(f"<{len(samples)}h", *samples)

        try:
            # 分段写入 3 秒数据，此时故意不调用 writer.close()
            step_frames = sample_rate // 10  # 100ms
            bytes_per_step = step_frames * writer.bytes_per_frame
            for step_idx in range(total_sec * 10):
                chunk = full_pcm[step_idx * bytes_per_step : (step_idx + 1) * bytes_per_step]
                writer.write_pcm(chunk, target_elapsed_sec=(step_idx + 1) * 0.1)

            assert writer.written_duration_sec == pytest.approx(3.0, abs=1e-4)

            # 在 WAV 句柄尚未 close() 前精确读取 [0.5s, 2.25s] 区间字节并逐字节比对
            pcm_slice = writer.read_pcm_range(0.5, 2.25)
            start_byte = int(round(0.5 * sample_rate)) * writer.bytes_per_frame
            end_byte = int(round(2.25 * sample_rate)) * writer.bytes_per_frame
            assert pcm_slice == full_pcm[start_byte:end_byte]

            # 通过 DualTrackAudioRecorder 实时只读访问器读取同样区间
            cfg = load_config()
            recorder = DualTrackAudioRecorder(
                tmp_path,
                ffmpeg_path=cfg.paths.ffmpeg_path,
                audio_mode="remote_only",
                clock=SessionClock(),
            )
            recorder._remote_writer = writer
            assert recorder.get_written_duration_sec() == pytest.approx(3.0, abs=1e-4)
            r_pcm, r_sr, r_ch = recorder.read_remote_pcm_range(0.5, 2.25)
            assert (r_sr, r_ch) == (sample_rate, channels)
            assert r_pcm == pcm_slice
            assert recorder.read_mic_pcm_range(0.5, 2.25) is None

            # 实际调用 ffmpeg 管道将读取到的裸 PCM 压出有效非空 Opus (.ogg) 文件
            ffmpeg_path = cfg.paths.ffmpeg_path
            assert ffmpeg_path.is_file(), f"缺少本机 ffmpeg：{ffmpeg_path}"
            opus_out = tmp_path / "chunks" / "audio_chunk_000.ogg"
            res_path = transcode_pcm_bytes_to_opus(
                pcm_slice,
                sample_rate=sample_rate,
                channels=channels,
                opus_path=opus_out,
                ffmpeg_path=ffmpeg_path,
            )
            assert res_path == opus_out
            assert opus_out.is_file()
            raw_opus = opus_out.read_bytes()
            assert len(raw_opus) > 100
            assert raw_opus.startswith(b"OggS")
        finally:
            writer.close()

    def test_live_window_cache_reuse_and_short_tail_preservation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 模拟 2.15 个窗口（chunk_duration=100, overlap=5 -> 窗0: 0~100, 窗1: 95~195, 总长 215 -> 尾片 20s < 30s）
        bundle = MeetingBundle(tmp_path / "2026-01-15_16-00-00")
        bundle.ensure_dirs()
        (bundle.root / "audio_remote.opus").write_bytes(b"OggS-remote-full")
        (bundle.root / "audio_mic.opus").write_bytes(b"OggS-mic-full")

        # 写入 3 张关键帧分别落在窗 0、窗 1、短尾片窗 2
        frames = [
            FrameEntry(offset_sec=20.0, file="f_0001_00m20s.webp"),
            FrameEntry(offset_sec=120.0, file="f_0002_02m00s.webp"),
            FrameEntry(offset_sec=205.0, file="f_0003_03m25s.webp"),
        ]
        for fr in frames:
            (bundle.frames_dir / fr.file).write_bytes(b"fake-webp")

        meta = MeetingMeta(
            meeting_id="2026-01-15_16-00-00",
            duration_sec=215.0,
            source_type="live",
            audio_mode="dual_track",
            audio_files=AudioFiles(remote="audio_remote.opus", mic="audio_mic.opus"),
            chunk_duration_sec=100.0,
            chunk_overlap_sec=5.0,
            frames=frames,
        )
        bundle.write_meta(meta)

        cfg = AppConfig()
        cfg.transcribe.chunk_duration_sec = 480  # 故意与 meta 不同，验证 meta 锁定的窗口步长生效
        cfg.transcribe.chunk_overlap_sec = 5
        cfg.transcribe.max_concurrency = 2

        win0 = compute_chunk_window(0, chunk_duration_sec=100.0, chunk_overlap_sec=5.0)
        win1 = compute_chunk_window(1, chunk_duration_sec=100.0, chunk_overlap_sec=5.0)
        assert (win0.start_sec, win0.end_sec) == (0.0, 100.0)
        assert (win1.start_sec, win1.end_sec) == (95.0, 195.0)

        api_calls: list[tuple[str, str]] = []

        def fake_silencedetect(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            # 每个麦克风窗口都在片内 5s~12s 有一段清晰发言
            stderr = "\n".join(
                [
                    "[silencedetect @ 0x1] silence_start: 0.0",
                    "[silencedetect @ 0x1] silence_end: 5.3 | silence_duration: 5.3",
                    "[silencedetect @ 0x1] silence_start: 11.7",
                    "[silencedetect @ 0x1] silence_end: 100.0 | silence_duration: 88.3",
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

        def fake_slice(
            ffmpeg_path: Path, src_audio: Path, dst_audio: Path, start_sec: float, duration_sec: float
        ) -> Path:
            dst_audio.write_bytes(f"slice:{dst_audio.name}:{start_sec:.1f}:{duration_sec:.1f}".encode())
            return dst_audio

        def fake_call_gemini(**kwargs: Any) -> Any:
            audio_name = Path(kwargs["audio_path"]).name
            schema_cls = kwargs["schema_cls"]
            api_calls.append((schema_cls.__name__, audio_name))
            if schema_cls is ChunkTranscription:
                if "000" in audio_name:
                    return ChunkTranscription(
                        utterances=[
                            Utterance(rel_start_sec=10.0, rel_end_sec=15.0, speaker="Speaker 1", text="窗口零远端发言。")
                        ]
                    )
                if "001" in audio_name:
                    return ChunkTranscription(
                        utterances=[
                            Utterance(rel_start_sec=20.0, rel_end_sec=25.0, speaker="Speaker 1", text="窗口一远端发言。")
                        ]
                    )
                return ChunkTranscription(
                    utterances=[
                        Utterance(rel_start_sec=15.0, rel_end_sec=22.0, speaker="Speaker 2", text="短尾片最后十几秒的关键结论。")
                    ]
                )
            if "000" in audio_name:
                return MicTranscription(
                    utterances=[MicUtterance(rel_start_sec=1.0, rel_end_sec=3.0, text="窗口零我的发言。")]
                )
            if "001" in audio_name:
                return MicTranscription(
                    utterances=[MicUtterance(rel_start_sec=1.0, rel_end_sec=3.0, text="窗口一我的发言。")]
                )
            return MicTranscription(
                utterances=[MicUtterance(rel_start_sec=1.0, rel_end_sec=3.5, text="短尾片最后几秒我的补充。")]
            )

        monkeypatch.setattr(transcriber_mod.subprocess, "run", fake_silencedetect)
        monkeypatch.setattr(transcriber_mod, "_slice_audio_ogg", fake_slice)
        monkeypatch.setattr(transcriber_mod, "_call_gemini_structured", fake_call_gemini)
        monkeypatch.setattr(transcriber_mod, "get_gemini_api_key", lambda: "test-key")

        # 阶段 1：模拟会议进行中，实时预解析第 0 窗与第 1 窗
        for plan in (win0, win1):
            remote_ogg = bundle.chunks_dir / f"audio_chunk_{plan.index:03d}.ogg"
            remote_ogg.write_bytes(b"OggS-live-remote")
            transcribe_live_remote_window(
                plan=plan,
                bundle=bundle,
                frames=frames,
                chunk_audio_path=remote_ogg,
                glossary_text="",
                config=cfg,
                api_key="test-key",
            )
            mic_ogg = bundle.chunks_dir / f"mic_window_{plan.index:03d}.ogg"
            mic_ogg.write_bytes(b"OggS-live-mic")
            transcribe_live_mic_window(
                plan=plan,
                bundle=bundle,
                window_audio_path=mic_ogg,
                glossary_text="",
                config=cfg,
                api_key="test-key",
            )

        assert (bundle.chunks_dir / "remote_000.json").is_file()
        assert (bundle.chunks_dir / "remote_001.json").is_file()
        assert (bundle.chunks_dir / "mic_window_000.json").is_file()
        assert (bundle.chunks_dir / "mic_window_001.json").is_file()

        # 清空计数，进入阶段 2：停录后执行 transcribe_bundle 收尾
        api_calls.clear()
        _, merged = transcribe_bundle(bundle.root, cfg, force=False)

        # 第 0、1 窗必须 100% 命中缓存，仅对第 2 窗短尾片调用 1 次远端 + 1 次麦克风 API
        remote_calls = [name for cls_name, name in api_calls if cls_name == "ChunkTranscription"]
        mic_calls = [name for cls_name, name in api_calls if cls_name == "MicTranscription"]
        assert remote_calls == ["audio_chunk_002.ogg"]
        assert mic_calls == ["mic_window_002_speech.ogg"]

        # 验证三窗发言（尤其是最后十几秒短尾片）全部完整归并进时间轴
        all_texts = [u.text for u in merged.utterances]
        assert "窗口零远端发言。" in all_texts
        assert "窗口一远端发言。" in all_texts
        assert "短尾片最后十几秒的关键结论。" in all_texts
        assert "窗口零我的发言。" in all_texts
        assert "窗口一我的发言。" in all_texts
        assert "短尾片最后几秒我的补充。" in all_texts

        tail_remote = [u for u in merged.utterances if u.text == "短尾片最后十几秒的关键结论。"][0]
        assert tail_remote.abs_start_sec == pytest.approx(205.0, abs=0.1)
        assert bundle.read_status() is not None
        assert bundle.read_status().stage == "ready_for_minutes"  # type: ignore[union-attr]

    def test_live_mic_window_full_silence_zero_api_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundle = MeetingBundle(tmp_path / "2026-01-15_16-10-00")
        bundle.ensure_dirs()
        win_audio = bundle.chunks_dir / "mic_window_000.ogg"
        win_audio.write_bytes(b"OggS-silent")

        plan = compute_chunk_window(0, chunk_duration_sec=480.0, chunk_overlap_sec=5.0)
        full_silence_stderr = (
            "[silencedetect @ 0x1] silence_start: 0.0\n"
            "[silencedetect @ 0x1] silence_end: 480.0 | silence_duration: 480.0\n"
        )

        api_called = False

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=full_silence_stderr)

        def fail_if_called(**kwargs: Any) -> Any:
            nonlocal api_called
            api_called = True
            raise AssertionError("全静音麦克风窗口不应调用 Gemini API")

        monkeypatch.setattr(transcriber_mod.subprocess, "run", fake_run)
        monkeypatch.setattr(transcriber_mod, "_call_gemini_structured", fail_if_called)

        utts = transcribe_live_mic_window(
            plan=plan,
            bundle=bundle,
            window_audio_path=win_audio,
            glossary_text="",
            config=AppConfig(),
            api_key="test-key",
        )

        assert utts == []
        assert api_called is False
        cache_file = bundle.chunks_dir / "mic_window_000.json"
        assert cache_file.is_file()
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        assert cached["window_index"] == 0
        assert cached["start_sec"] == 0.0
        assert cached["end_sec"] == 480.0
        assert cached["utterances"] == []

    def test_global_api_semaphore_caps_concurrent_in_flight_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio_path = tmp_path / "chunk.ogg"
        audio_path.write_bytes(b"fake-opus")

        limit = 3
        total_workers = 8
        get_global_api_semaphore(limit)

        state_lock = threading.Lock()
        in_flight = 0
        peak_in_flight = 0
        completed = 0

        class SlowClient:
            def __init__(self, *, api_key: str, http_options: Any = None) -> None:
                self.models = SimpleNamespace(generate_content=self._generate_content)
                self.files = SimpleNamespace(delete=lambda **kw: None)

            def _generate_content(self, **kwargs: Any) -> Any:
                nonlocal in_flight, peak_in_flight, completed
                with state_lock:
                    in_flight += 1
                    peak_in_flight = max(peak_in_flight, in_flight)
                try:
                    time.sleep(0.08)
                finally:
                    with state_lock:
                        in_flight -= 1
                        completed += 1
                return SimpleNamespace(
                    parsed=MicTranscription(
                        utterances=[MicUtterance(rel_start_sec=0.0, rel_end_sec=1.0, text="ok")]
                    )
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(transcriber_mod.genai, "Client", SlowClient)

        def _invoke(i: int) -> str:
            res = _call_gemini_structured(
                api_key="secret",
                model_name="gemini-3.8-flash",
                prompt_text=f"req-{i}",
                audio_path=audio_path,
                frame_items=[],
                schema_cls=MicTranscription,
                global_api_concurrency=limit,
            )
            return res.utterances[0].text

        try:
            with ThreadPoolExecutor(max_workers=total_workers) as pool:
                results = list(pool.map(_invoke, range(total_workers)))

            assert results == ["ok"] * total_workers
            assert completed == total_workers
            assert 1 <= peak_in_flight <= limit
        finally:
            get_global_api_semaphore(AppConfig().transcribe.global_max_api_concurrency)

    def test_claim_next_pending_bundle_concurrent_race_and_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records_root = tmp_path / "records"
        records_root.mkdir()
        (records_root / "_config").mkdir()

        # 准备 2 个待处理数据包（按时间顺序）+ 1 个已处理数据包
        b1 = MeetingBundle(records_root / "2026-01-15_09-00-00")
        b1.write_meta(MeetingMeta(meeting_id="2026-01-15_09-00-00", duration_sec=60.0))
        b1.write_status("ready_for_minutes", stats={"utterance_count": 10})

        b2 = MeetingBundle(records_root / "2026-01-15_10-00-00")
        b2.write_meta(MeetingMeta(meeting_id="2026-01-15_10-00-00", duration_sec=120.0))
        b2.write_status("ready_for_minutes", stats={"utterance_count": 20})

        b_done = MeetingBundle(records_root / "2026-01-15_08-00-00")
        b_done.write_meta(MeetingMeta(meeting_id="2026-01-15_08-00-00", duration_sec=30.0))
        b_done.write_status("done")

        # 6 个并发线程同时抢认领，必须严格恰好 2 个成功且不重复，其余 4 个返回 None
        barrier = threading.Barrier(6)

        def _worker(_idx: int) -> Path | None:
            barrier.wait()
            claimed = claim_next_pending_bundle(records_root)
            return claimed.root if claimed is not None else None

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(_worker, range(6)))

        claimed_paths = [p for p in outcomes if p is not None]
        none_count = sum(1 for p in outcomes if p is None)
        assert len(claimed_paths) == 2
        assert none_count == 4
        assert set(claimed_paths) == {b1.root, b2.root}

        # 认领后状态原子更新为 generating_minutes，并保留原有 stats
        st1 = b1.read_status()
        st2 = b2.read_status()
        assert st1 is not None and st1.stage == "generating_minutes"
        assert st1.stats["utterance_count"] == 10
        assert st2 is not None and st2.stage == "generating_minutes"
        assert st2.stats["utterance_count"] == 20

        # 验证 CLI claim-next（普通模式 & --json 模式）
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            f"[paths]\nrecords_root = '{records_root}'\n",
            encoding="utf-8",
        )

        # 无待处理时：--json 输出 null 退出 0，普通模式静默退出 1
        rc_empty_json = cli_main(["claim-next", "--json", "--config", str(cfg_file)])
        assert rc_empty_json == 0
        assert capsys.readouterr().out.strip() == "null"

        rc_empty_plain = cli_main(["claim-next", "--config", str(cfg_file)])
        assert rc_empty_plain == 1
        assert capsys.readouterr().out == ""

        # 新增第 3、4 个待处理包：验证 CLI 升序认领
        b3 = MeetingBundle(records_root / "2026-01-15_11-00-00")
        b3.write_meta(MeetingMeta(meeting_id="2026-01-15_11-00-00", duration_sec=45.0))
        b3.write_status("ready_for_minutes")

        b4 = MeetingBundle(records_root / "2026-01-15_12-00-00")
        b4.write_meta(MeetingMeta(meeting_id="2026-01-15_12-00-00", duration_sec=50.0))
        b4.write_status("ready_for_minutes")

        rc_json = cli_main(["claim-next", "--json", "--config", str(cfg_file)])
        assert rc_json == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload == {
            "bundle_dir": str(b3.root),
            "meeting_id": "2026-01-15_11-00-00",
            "stage": "generating_minutes",
        }

        rc_plain = cli_main(["claim-next", "--config", str(cfg_file)])
        assert rc_plain == 0
        assert capsys.readouterr().out.strip() == str(b4.root)
        assert b4.read_status() is not None and b4.read_status().stage == "generating_minutes"  # type: ignore[union-attr]


class TestVendorAgnosticConfigAndDualProtocolLlm:
    @staticmethod
    def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
        for name in (
            "LLM_API_PROTOCOL",
            "LLM_BASE_URL",
            "LLM_API_KEY",
            "GEMINI_API_KEY",
            "TRANSCRIBE_MODEL",
            "TRANSCRIBE_THINKING_LEVEL",
            "MINUTES_MODEL",
            "MINUTES_THINKING_LEVEL",
            "MINUTES_API_PROTOCOL",
            "MINUTES_BASE_URL",
            "MINUTES_API_KEY",
            "MAX_CONCURRENT_MEETINGS",
        ):
            monkeypatch.delenv(name, raising=False)

    def test_config_env_priority_legacy_compat_and_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clear_llm_env(monkeypatch)
        monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
        monkeypatch.chdir(tmp_path)

        # 1) 旧 config.toml 字段 gemini_model 向后兼容
        legacy_cfg_path = tmp_path / "legacy.toml"
        legacy_cfg_path.write_text(
            '[transcribe]\ngemini_model = "gemini-2.5-pro"\nmax_concurrent_meetings = 2\n',
            encoding="utf-8",
        )
        legacy_cfg = load_config(legacy_cfg_path)
        assert legacy_cfg.transcribe.transcribe_model == "gemini-2.5-pro"
        assert legacy_cfg.transcribe.gemini_model == "gemini-2.5-pro"
        assert legacy_cfg.transcribe.max_concurrent_meetings == 2
        assert legacy_cfg.llm.api_protocol == "gemini"
        assert legacy_cfg.minutes.mode == "auto"

        # 直接实例化 TranscribeConfig(gemini_model=...) 向后兼容
        direct_legacy = TranscribeConfig(gemini_model="gemini-3.0-flash")
        assert direct_legacy.transcribe_model == "gemini-3.0-flash"
        assert direct_legacy.gemini_model == "gemini-3.0-flash"

        # 2) .env 与系统环境变量覆盖优先级：系统 env > .env > config.toml > default（空串不覆盖）
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            "\n".join(
                [
                    "[llm]",
                    'api_protocol = "gemini"',
                    'base_url = "https://toml-gateway.example/v1"',
                    "[transcribe]",
                    'transcribe_model = "toml-transcribe-model"',
                    'transcribe_thinking_level = "low"',
                    "max_concurrent_meetings = 2",
                    "[minutes]",
                    'mode = "local"',
                    'minutes_model = "toml-minutes-model"',
                    'minutes_thinking_level = "medium"',
                    'api_protocol = "gemini"',
                    'base_url = "https://toml-minutes.example/v1"',
                ]
            ),
            encoding="utf-8",
        )
        (tmp_path / ".env").write_text(
            "\n".join(
                [
                    "LLM_API_PROTOCOL=openai",
                    "LLM_BASE_URL=https://dotenv-gateway.example/v1",
                    "LLM_API_KEY=dotenv-llm-secret",
                    "TRANSCRIBE_MODEL=dotenv-transcribe",
                    "TRANSCRIBE_THINKING_LEVEL=HIGH",
                    "MINUTES_MODEL=",
                    "MINUTES_THINKING_LEVEL=2048",
                    "MINUTES_API_PROTOCOL=openai",
                    "MINUTES_BASE_URL=https://dotenv-minutes.example/v1",
                    "MINUTES_API_KEY=dotenv-minutes-secret",
                    "MAX_CONCURRENT_MEETINGS=5",
                ]
            ),
            encoding="utf-8",
        )
        # 系统环境变量高于 .env
        monkeypatch.setenv("TRANSCRIBE_MODEL", "sysenv-transcribe")
        monkeypatch.setenv("LLM_BASE_URL", "   ")  # 纯空白不覆盖

        loaded = load_config(cfg_file)
        assert loaded.llm.api_protocol == "openai"
        # LLM_BASE_URL 系统 env 为空白，dotenv 不覆盖已存在环境变量，因此保留 toml 值
        assert loaded.llm.base_url == "https://toml-gateway.example/v1"
        assert loaded.transcribe.transcribe_model == "sysenv-transcribe"
        assert loaded.transcribe.transcribe_thinking_level == "high"
        # MINUTES_MODEL 在 .env 为空串，不覆盖 toml
        assert loaded.minutes.minutes_model == "toml-minutes-model"
        assert loaded.minutes.minutes_thinking_level == "2048"
        assert loaded.minutes.api_protocol == "openai"
        assert loaded.minutes.base_url == "https://dotenv-minutes.example/v1"
        assert loaded.transcribe.max_concurrent_meetings == 5

        # 密钥优先级与脱敏
        assert get_llm_api_key(purpose="transcribe") == "dotenv-llm-secret"
        assert get_llm_api_key(purpose="minutes") == "dotenv-minutes-secret"
        monkeypatch.setenv("GEMINI_API_KEY", "legacy-gemini-secret")
        redacted = redact_secret(
            "err dotenv-llm-secret & dotenv-minutes-secret & legacy-gemini-secret"
        )
        assert "dotenv-llm-secret" not in redacted
        assert "dotenv-minutes-secret" not in redacted
        assert "legacy-gemini-secret" not in redacted
        assert redacted.count("[REDACTED]") == 3

        # 仅配旧 GEMINI_API_KEY 时两者都兼容回退
        self._clear_llm_env(monkeypatch)
        (tmp_path / ".env").unlink()
        monkeypatch.setenv("GEMINI_API_KEY", "only-legacy-key")
        assert get_llm_api_key(purpose="transcribe") == "only-legacy-key"
        assert get_llm_api_key(purpose="minutes") == "only-legacy-key"

        # 3) 非法思考程度、非法协议、非法并发数均报清晰中文 ValueError
        for bad_level in ("ultra", "-1", "fast", True):
            with pytest.raises(ValueError, match="思考程度"):
                normalize_thinking_level(bad_level)  # type: ignore[arg-type]

        monkeypatch.setenv("LLM_API_PROTOCOL", "anthropic")
        with pytest.raises(ValueError, match="LLM_API_PROTOCOL"):
            load_config(cfg_file)
        monkeypatch.delenv("LLM_API_PROTOCOL")

        monkeypatch.setenv("TRANSCRIBE_THINKING_LEVEL", "super_high")
        with pytest.raises(ValueError, match="思考程度"):
            load_config(cfg_file)
        monkeypatch.delenv("TRANSCRIBE_THINKING_LEVEL")

        for bad_conc in ("0", "-3", "abc"):
            monkeypatch.setenv("MAX_CONCURRENT_MEETINGS", bad_conc)
            with pytest.raises(ValueError, match="MAX_CONCURRENT_MEETINGS"):
                load_config(cfg_file)
        monkeypatch.delenv("MAX_CONCURRENT_MEETINGS")

    def test_resolve_minutes_delivery_and_cross_vendor_resolution(self) -> None:
        # auto + 无 automation_id -> local
        cfg_local = AppConfig(minutes=MinutesConfig(mode="auto"), orca=OrcaConfig(automation_id=""))
        assert resolve_minutes_delivery(cfg_local) == "local"

        # auto + 有 automation_id 且 auto_trigger=True -> orca
        cfg_orca = AppConfig(
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id="auto-001", auto_trigger=True),
        )
        assert resolve_minutes_delivery(cfg_orca) == "orca"

        # auto + 有 automation_id 但 auto_trigger=False -> local
        cfg_orca_off = AppConfig(
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id="auto-001", auto_trigger=False),
        )
        assert resolve_minutes_delivery(cfg_orca_off) == "local"

        # 显式模式覆盖
        assert resolve_minutes_delivery(
            AppConfig(minutes=MinutesConfig(mode="local"), orca=OrcaConfig(automation_id="auto-001"))
        ) == "local"
        assert resolve_minutes_delivery(AppConfig(minutes=MinutesConfig(mode="orca"))) == "orca"
        assert resolve_minutes_delivery(AppConfig(minutes=MinutesConfig(mode="none"))) == "none"

        # 跨厂商混搭：Gemini 多模态转写 + OpenAI/DeepSeek 写纪要
        hybrid = AppConfig(
            llm=LlmConfig(api_protocol="gemini", base_url="https://proxy.example/gemini"),
            transcribe=TranscribeConfig(
                transcribe_model="gemini-3.8-flash",
                transcribe_thinking_level="low",
            ),
            minutes=MinutesConfig(
                minutes_model="deepseek-chat",
                minutes_thinking_level="high",
                api_protocol="openai",
                base_url="https://api.deepseek.example/v1",
            ),
        )
        assert resolve_minutes_protocol(hybrid) == "openai"
        assert resolve_minutes_base_url(hybrid) == "https://api.deepseek.example/v1"
        assert resolve_minutes_model(hybrid) == "deepseek-chat"
        assert resolve_minutes_thinking_level(hybrid) == "high"

        # 纪要字段留空时自动复用转写与全局连接配置
        inherited = AppConfig(
            llm=LlmConfig(api_protocol="gemini", base_url="https://proxy.example/gemini"),
            transcribe=TranscribeConfig(
                transcribe_model="gemini-3.8-flash",
                transcribe_thinking_level="medium",
            ),
        )
        assert resolve_minutes_protocol(inherited) == "gemini"
        assert resolve_minutes_base_url(inherited) == "https://proxy.example/gemini"
        assert resolve_minutes_model(inherited) == "gemini-3.8-flash"
        assert resolve_minutes_thinking_level(inherited) == "medium"

    def test_gemini_http_options_and_thinking_config_injection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from google.genai import types

        opt_default = build_gemini_http_options()
        assert opt_default.timeout == API_HTTP_TIMEOUT_MS
        assert not getattr(opt_default, "base_url", None)

        opt_custom = build_gemini_http_options(base_url="https://relay.example/gemini/")
        assert opt_custom.base_url == "https://relay.example/gemini"

        assert build_gemini_thinking_config("") is None
        assert build_gemini_thinking_config("auto") is None
        assert build_gemini_thinking_config("off") == types.ThinkingConfig(thinking_budget=0)
        assert build_gemini_thinking_config("2048") == types.ThinkingConfig(thinking_budget=2048)
        assert build_gemini_thinking_config("low") == types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW
        )
        assert build_gemini_thinking_config("high") == types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.HIGH
        )
        assert build_gemini_thinking_config("xhigh") == types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.XHIGH
        )

        # 验证通过 _call_gemini_structured 正确注入 Client(http_options) 与 GenerateContentConfig(thinking_config)
        audio_path = tmp_path / "sample.ogg"
        audio_path.write_bytes(b"OggS-sample")
        captured: dict[str, Any] = {}

        class InspectClient:
            def __init__(self, *, api_key: str, http_options: Any = None) -> None:
                captured["http_options"] = http_options
                self.models = SimpleNamespace(generate_content=self._generate_content)
                self.files = SimpleNamespace(delete=lambda **kw: None)

            def _generate_content(self, **kwargs: Any) -> Any:
                captured["gen_config"] = kwargs["config"]
                return SimpleNamespace(
                    parsed=MicTranscription(
                        utterances=[MicUtterance(rel_start_sec=0.0, rel_end_sec=1.5, text="已注入思考参数")]
                    )
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(transcriber_mod.genai, "Client", InspectClient)
        res = _call_gemini_structured(
            api_key="test-key",
            model_name="gemini-3.8-flash",
            prompt_text="请转写",
            audio_path=audio_path,
            frame_items=[],
            schema_cls=MicTranscription,
            base_url="https://relay.example/gemini/",
            thinking_level="xhigh",
        )
        assert res.utterances[0].text == "已注入思考参数"
        assert captured["http_options"].base_url == "https://relay.example/gemini"
        assert captured["gen_config"].thinking_config.thinking_level == types.ThinkingLevel.XHIGH

    def test_openai_protocol_structured_fallback_and_markdown_text_downgrade(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1) URL 归一化与 reasoning_effort 映射
        assert resolve_openai_chat_completions_url("") == "https://api.openai.com/v1/chat/completions"
        assert (
            resolve_openai_chat_completions_url("https://dashscope.aliyuncs.com/compatible-mode/v1/")
            == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        )
        assert (
            resolve_openai_chat_completions_url("https://gateway.example/api/v3/chat/completions")
            == "https://gateway.example/api/v3/chat/completions"
        )
        assert build_openai_reasoning_effort("") is None
        assert build_openai_reasoning_effort("0") is None
        assert build_openai_reasoning_effort("2048") is None
        assert build_openai_reasoning_effort("low") == "low"
        assert build_openai_reasoning_effort("xhigh") == "high"

        assert extract_json_text('```json\n{"utterances": []}\n```') == '{"utterances": []}'
        assert strip_markdown_fences("```markdown\n# 会议纪要\n内容\n```") == "# 会议纪要\n内容"

        # 2) OpenAI 结构化转写：MP3 base64 + 图片 + reasoning_effort + 400 移除 response_format 降级
        audio_path = tmp_path / "chunk_000.ogg"
        audio_path.write_bytes(b"OggS-fake")
        frame_path = tmp_path / "f_0001.webp"
        frame_path.write_bytes(b"RIFF-webp-fake")

        monkeypatch.setattr(llm_client_mod, "transcode_audio_to_mp3_bytes", lambda _a, _f: b"ID3-mp3-data")

        sent_payloads: list[dict[str, Any]] = []
        sent_urls: list[str] = []

        class FakeResponse:
            def __init__(self, status_code: int, body: dict[str, Any] | None = None, text: str = "") -> None:
                self.status_code = status_code
                self._body = body
                self.text = text or (json.dumps(body, ensure_ascii=False) if body else "")
                self.reason = "Bad Request" if status_code >= 400 else "OK"

            def json(self) -> Any:
                return self._body

        class FakeSessionStructured:
            def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResponse:
                sent_urls.append(url)
                sent_payloads.append(json)
                assert headers["Authorization"] == "Bearer test-openai-key"
                if len(sent_payloads) == 1:
                    return FakeResponse(400, text='{"error": "response_format json_object is not supported"}')
                return FakeResponse(
                    200,
                    body={
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        '```json\n{"utterances": [{"rel_start_sec": 1.0, '
                                        '"rel_end_sec": 4.0, "speaker": "Speaker 1", '
                                        '"speaker_name_hint": "", "text": "OpenAI 多模态转写成功"}], '
                                        '"screen_facts": []}\n```'
                                    )
                                }
                            }
                        ]
                    },
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(llm_client_mod.requests, "Session", FakeSessionStructured)

        res = call_openai_structured(
            api_key="test-openai-key",
            base_url="https://api.example.com/v1",
            model_name="gpt-4o-audio-preview",
            thinking_level="xhigh",
            prompt_text="请转写此切片",
            audio_path=audio_path,
            frame_items=[("[关键帧 #1]", frame_path)],
            schema_cls=ChunkTranscription,
        )
        assert isinstance(res, ChunkTranscription)
        assert len(res.utterances) == 1
        assert res.utterances[0].text == "OpenAI 多模态转写成功"
        assert sent_urls == [
            "https://api.example.com/v1/chat/completions",
            "https://api.example.com/v1/chat/completions",
        ]
        # 首次带 response_format，二次降级移除；两次均带 reasoning_effort="high" 与 input_audio/image_url
        assert "response_format" in sent_payloads[0]
        assert "response_format" not in sent_payloads[1]
        assert sent_payloads[0]["reasoning_effort"] == "high"
        msg_content = sent_payloads[0]["messages"][0]["content"]
        assert any(p.get("type") == "input_audio" and p["input_audio"]["format"] == "mp3" for p in msg_content)
        assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/webp;base64,") for p in msg_content)

        # 3) OpenAI 写纪要：带图 400 自动降级为纯文本重试成功（如 DeepSeek 纯文本模型）
        md_payloads: list[dict[str, Any]] = []

        class FakeSessionMarkdown:
            def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResponse:
                md_payloads.append(json)
                if len(md_payloads) == 1:
                    return FakeResponse(400, text='{"error": "image_url is not supported by deepseek-chat"}')
                return FakeResponse(
                    200,
                    body={
                        "choices": [
                            {
                                "message": {
                                    "content": "```markdown\n# 会议纪要\n\n## 一、会议主题\n- 纯文本降级成功\n```"
                                }
                            }
                        ]
                    },
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(llm_client_mod.requests, "Session", FakeSessionMarkdown)
        md_out = call_llm_markdown(
            protocol="openai",
            api_key="test-ds-key",
            base_url="https://api.deepseek.example/v1",
            model_name="deepseek-chat",
            thinking_level="medium",
            system_prompt="你是纪要专家",
            user_prompt="时间轴正文",
            frame_items=[("[关键帧 #1]", frame_path)],
        )
        assert md_out == "# 会议纪要\n\n## 一、会议主题\n- 纯文本降级成功"
        assert len(md_payloads) == 2
        assert isinstance(md_payloads[0]["messages"][1]["content"], list)
        assert md_payloads[1]["messages"][1]["content"] == "时间轴正文"

    def test_local_minutes_generator_lifecycle_cache_force_and_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._clear_llm_env(monkeypatch)
        monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)

        records_root = tmp_path / "records"
        bundle = MeetingBundle(records_root / "2026-02-01_14-00-00_架构讨论")
        bundle.ensure_dirs()

        # 构造 12 张帧，其中 2 张为 MARK 帧，测试 max_keyframes=4 时必须保留全部 MARK 帧
        frames: list[FrameEntry] = []
        for idx in range(12):
            is_mark = idx in (3, 9)
            fname = f"f_{idx + 1:04d}_{idx:02d}m00s{'_MARK' if is_mark else ''}.webp"
            (bundle.frames_dir / fname).write_bytes(b"RIFF-webp")
            frames.append(FrameEntry(offset_sec=float(idx * 60), file=fname, is_mark=is_mark))

        bundle.write_meta(
            MeetingMeta(
                meeting_id="2026-02-01_14-00-00_架构讨论",
                title="架构讨论",
                duration_sec=720.0,
                frames=frames,
            )
        )
        bundle.write_status("ready_for_minutes", stats={"utterance_count": 25})

        cfg = AppConfig(
            paths=PathsConfig(records_root=records_root),
            llm=LlmConfig(api_protocol="gemini", base_url=""),
            transcribe=TranscribeConfig(transcribe_model="gemini-3.8-flash"),
            minutes=MinutesConfig(
                mode="local",
                minutes_model="deepseek-chat",
                minutes_thinking_level="high",
                api_protocol="openai",
                base_url="https://api.deepseek.example/v1",
                include_keyframes=True,
                max_keyframes=4,
            ),
        )

        # 缺少 timeline.md 时报错
        with pytest.raises(FileNotFoundError, match="timeline.md"):
            generate_minutes(bundle.root, cfg)

        bundle.write_timeline("# 会议时间轴\n\n- [00:10-00:25] Speaker 1：确认采用双协议客户端方案。\n")

        monkeypatch.setenv("LLM_API_KEY", "transcribe-key")
        monkeypatch.setenv("MINUTES_API_KEY", "minutes-secret-key")

        observed_calls: list[dict[str, Any]] = []
        stage_during_call: list[str] = []

        def _fake_call_markdown(**kwargs: Any) -> str:
            st = bundle.read_status()
            stage_during_call.append(st.stage if st else "")
            observed_calls.append(kwargs)
            return "# 会议纪要\n\n## 一、会议主题\n- 架构讨论\n\n## 二、关键结论\n- 采用双协议客户端\n"

        monkeypatch.setattr(minutes_mod, "call_llm_markdown", _fake_call_markdown)

        # 1) 首次生成：ready_for_minutes -> generating_minutes -> done，优先保留 MARK 帧，跨厂商参数正确
        out_path = generate_minutes(bundle.root, cfg)
        assert out_path == bundle.root / "minutes.md"
        assert out_path.is_file()
        assert stage_during_call == ["generating_minutes"]
        assert len(observed_calls) == 1

        call_kw = observed_calls[0]
        assert call_kw["protocol"] == "openai"
        assert call_kw["base_url"] == "https://api.deepseek.example/v1"
        assert call_kw["model_name"] == "deepseek-chat"
        assert call_kw["thinking_level"] == "high"
        assert call_kw["api_key"] == "minutes-secret-key"
        assert DEFAULT_MINUTES_TEMPLATE.splitlines()[2] in call_kw["user_prompt"]

        selected_names = [Path(p).name for _, p in call_kw["frame_items"]]
        assert len(selected_names) == 4
        assert "f_0004_03m00s_MARK.webp" in selected_names
        assert "f_0010_09m00s_MARK.webp" in selected_names

        done_status = bundle.read_status()
        assert done_status is not None
        assert done_status.stage == "done"
        assert done_status.stats["utterance_count"] == 25
        assert done_status.stats["minutes_file"] == "minutes.md"
        assert done_status.stats["minutes_model"] == "deepseek-chat"
        assert done_status.stats["minutes_protocol"] == "openai"
        assert done_status.stats["minutes_source"] == "local_llm"
        assert done_status.stats["minutes_bytes"] > 0

        # 2) 再次调用（force=False）直接复用缓存，零 API 调用
        out_cached = generate_minutes(bundle.root, cfg, force=False)
        assert out_cached == out_path
        assert len(observed_calls) == 1

        # 3) CLI `minutes --force` 触发强制重新生成
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            f"[paths]\nrecords_root = '{records_root}'\n\n[minutes]\nmode = 'local'\nminutes_model = 'deepseek-chat'\napi_protocol = 'openai'\n",
            encoding="utf-8",
        )
        rc = cli_main(["minutes", str(bundle.root), "--force", "--config", str(cfg_file)])
        assert rc == 0
        assert str(out_path) in capsys.readouterr().out
        assert len(observed_calls) == 2

        # 4) 生成异常时状态置为 failed 且脱敏密钥
        def _boom(**kwargs: Any) -> str:
            raise RuntimeError("boom with minutes-secret-key")

        monkeypatch.setattr(minutes_mod, "call_llm_markdown", _boom)
        with pytest.raises(RuntimeError, match="boom"):
            generate_minutes(bundle.root, cfg, force=True)
        failed_st = bundle.read_status()
        assert failed_st is not None
        assert failed_st.stage == "failed"
        assert failed_st.error is not None
        assert "minutes-secret-key" not in failed_st.error
        assert "[REDACTED]" in failed_st.error


class TestHtmlRenderAndPublish:
    @staticmethod
    def _clear_publish_env(monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "PUBLISH_AUTO",
            "PUBLISH_PROVIDER",
            "PUBLISH_SSH_TARGET",
            "PUBLISH_REMOTE_DIR",
            "PUBLISH_PUBLIC_BASE_URL",
            "PUBLISH_INCLUDE_MARK_FRAMES",
            "LLM_API_KEY",
            "MINUTES_API_KEY",
            "GEMINI_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_publish_config_env_overrides_and_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clear_publish_env(monkeypatch)
        monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            "[publish]\n"
            "auto_publish = false\n"
            "provider = 'LOCAL_ONLY'\n"
            "ssh_target = '  toml-vps  '\n"
            "remote_dir = ' /srv/notes/m '\n"
            "public_base_url = 'https://toml.example.com/m///'\n"
            "include_mark_frames = true\n"
            "mark_image_max_width = 1024\n"
            "mark_image_quality = 75\n"
            "max_mark_frames = 6\n",
            encoding="utf-8",
        )

        # 1) config.toml 规范化加载
        cfg = load_config(cfg_file)
        assert cfg.publish.auto_publish is False
        assert cfg.publish.provider == "local_only"
        assert cfg.publish.ssh_target == "toml-vps"
        assert cfg.publish.remote_dir == "/srv/notes/m"
        assert cfg.publish.public_base_url == "https://toml.example.com/m"
        assert cfg.publish.include_mark_frames is True
        assert cfg.publish.mark_image_max_width == 1024
        assert cfg.publish.mark_image_quality == 75
        assert cfg.publish.max_mark_frames == 6

        # 2) .env 覆盖 config.toml；空串不覆盖；系统环境变量优先于 .env
        (tmp_path / ".env").write_text(
            "PUBLISH_AUTO=yes\n"
            "PUBLISH_PROVIDER=SSH\n"
            "PUBLISH_SSH_TARGET=my-vps\n"
            "PUBLISH_REMOTE_DIR=\n"
            "PUBLISH_PUBLIC_BASE_URL=https://notes.example.com/m/\n"
            "PUBLISH_INCLUDE_MARK_FRAMES=0\n",
            encoding="utf-8",
        )
        cfg_env = load_config(cfg_file)
        assert cfg_env.publish.auto_publish is True
        assert cfg_env.publish.provider == "ssh"
        assert cfg_env.publish.ssh_target == "my-vps"
        assert cfg_env.publish.remote_dir == "/srv/notes/m"  # 空串未覆盖
        assert cfg_env.publish.public_base_url == "https://notes.example.com/m"
        assert cfg_env.publish.include_mark_frames is False

        # 3) 非法值校验
        with pytest.raises(ValueError, match="publish.provider"):
            PublishConfig(provider="ftp")  # type: ignore[arg-type]

        monkeypatch.setenv("PUBLISH_AUTO", "maybe")
        with pytest.raises(ValueError, match="PUBLISH_AUTO"):
            load_config(cfg_file)

        monkeypatch.setenv("PUBLISH_AUTO", "on")
        monkeypatch.setenv("PUBLISH_PROVIDER", "s3")
        with pytest.raises(ValueError, match="PUBLISH_PROVIDER"):
            load_config(cfg_file)

    def test_render_minutes_html_granola_xss_and_mark_frames(self, tmp_path: Path) -> None:
        sample_md = """# 订单引擎流式重构评审

> 2026-03-10 · 42 分钟 · 参会：Alice、Bob

## 一、会议主题
评审 `StreamFileParser` 与事件总线解耦方案，明确首期灰度范围与风险边界。

## 二、关键结论

### 解析器流水线拆分
- 将大文件解析拆分为流式分片与异步落库两阶段
  - 使用 `ChunkBuffer` 控制峰值内存不超过 256MB
  - 保留兼容开关 `legacy_parser_enabled` 方便回滚
- 严禁未转义脚本执行：<script>alert('xss')</script> 与 <img src=x onerror=alert(1)>
  - 危险链接 [点我](javascript:alert(1)) 与 [内联页](data:text/html,<script>1</script>) 应被过滤
  - 正常外链 [架构文档](https://docs.example.com/arch) 应保留

```python
def parse(chunk: bytes) -> int:
    # ## 代码块里的假标题不应切分章节
    return len(chunk)
```

## 三、待办任务清单
> 统一截止日期：2026-03-15

| 优先级 | 待办 | 责任人 | 产出物/验收方式 | 会议依据 |
| --- | --- | --- | --- | --- |
| P0 | 完成 `ChunkBuffer` 压测脚本 | Alice | 压测报告与单测全绿 | 05:12 |
| P1 | 补齐兼容开关配置 | Bob | `config.toml` 示例更新 | 12:40 |
| P2 | 归档旧版接口文档 | 待确认 | 变更说明合并 | 28:05 |

## 四、建议实施顺序
1. 先合入基础流式接口与单元测试
2. 在测试环境开启灰度并压测内存水位
3. 确认指标达标后再切换默认开关

## 五、待确认
- 灰度放量比例是否从 10% 起步（定位 `[31:20]`）
"""
        # 构造两张宽 1920 的打标帧，测试缩放到 max_width=640 并内联 WebP
        mark_1 = tmp_path / "f_0001_01m15s_MARK.webp"
        mark_2 = tmp_path / "f_0002_05m30s_MARK.webp"
        _solid_image(1920, 1080, 90).save(mark_1, format="WEBP", quality=85)
        _solid_image(800, 450, 160).save(mark_2, format="WEBP", quality=85)

        html_out, embedded = render_minutes_markdown_to_html(
            sample_md,
            mark_frames=[
                (mark_1, 75.0, "流水线架构图"),
                (mark_2, 330.0, ""),
            ],
            mark_image_max_width=640,
            mark_image_quality=75,
        )

        assert embedded == 2
        assert '<meta name="robots" content="noindex, nofollow, noarchive" />' in html_out
        assert "<title>订单引擎流式重构评审 · Meeting Notes</title>" in html_out
        assert 'id="sec-1"' in html_out and 'id="sec-5"' in html_out
        assert 'id="sec-6"' not in html_out  # 代码块内的 "## " 不得错误切分章节
        assert 'class="theme-lead"' in html_out
        assert 'class="topic-title"' in html_out
        assert 'class="granola-tree"' in html_out
        assert 'class="tree-main"' in html_out
        assert 'class="tree-sub"' in html_out
        assert 'class="note-banner"' in html_out
        assert 'class="table-wrap"' in html_out
        assert 'class="prio-badge prio-p0"' in html_out
        assert 'class="prio-badge prio-p1"' in html_out
        assert 'class="prio-badge prio-p2"' in html_out
        assert 'class="step-list"' in html_out and 'class="step-num"' in html_out
        assert "section-confirm" in html_out and 'class="confirm-list"' in html_out
        assert "<code>ChunkBuffer</code>" in html_out
        assert "<pre><code" in html_out

        # XSS 防护断言：正文里的 <script> 与 onerror= 必须被转义，危险协议不可出现在 href 中
        assert "<script>alert('xss')</script>" not in html_out
        assert "&lt;script&gt;alert('xss')&lt;/script&gt;" in html_out
        assert "<img src=x onerror=alert(1)>" not in html_out
        assert "&lt;img src=x onerror=alert(1)&gt;" in html_out
        body_lower = html_out.split("<body>", 1)[1].lower()
        assert "href=\"javascript:" not in html_out.lower()
        assert "href=\"data:" not in body_lower
        assert 'href="https://docs.example.com/arch"' in html_out
        assert 'rel="noopener noreferrer"' in html_out

        # 内嵌 raw-markdown JSON 可 100% 还原原始 Markdown 正文
        raw_marker = '<script type="application/json" id="raw-markdown">'
        start_idx = html_out.index(raw_marker) + len(raw_marker)
        end_idx = html_out.index("</script>", start_idx)
        assert json.loads(html_out[start_idx:end_idx]) == sample_md.strip()

        # 打标帧内联、灯箱与备注兜底
        assert 'id="sec-frames"' in html_out
        assert 'href="#sec-frames"' in html_out
        assert "data:image/webp;base64," in html_out
        assert "流水线架构图" in html_out
        assert "重点标记画面" in html_out
        assert 'id="lightbox"' in html_out

        # 无首行元信息时使用 meta.json 回退；不传打标帧时自动隐藏图片区块和锚点
        minimal_md = "# 简洁纪要\n\n## 一、会议主题\n确认发布排期。\n"
        meta = MeetingMeta(
            meeting_id="2026-03-11_09-00-00",
            created_at="2026-03-11T09:00:00+08:00",
            duration_sec=125.0,
        )
        html_no_img, embedded_none = render_minutes_markdown_to_html(
            minimal_md,
            meta=meta,
            mark_frames=[],
        )
        assert embedded_none == 0
        assert "2026-03-11" in html_no_img
        assert "02:05" in html_no_img
        assert 'id="sec-frames"' not in html_no_img
        assert 'href="#sec-frames"' not in html_no_img

        # bundle 渲染与 include_mark_frames=False 验证
        bundle = MeetingBundle(tmp_path / "bundle_render")
        bundle.ensure_dirs()
        (bundle.root / "minutes.md").write_text(sample_md, encoding="utf-8")
        _solid_image(1600, 900, 120).save(bundle.frames_dir / "f_0001_00m45s_MARK.webp", format="WEBP")
        _solid_image(1600, 900, 80).save(bundle.frames_dir / "f_0002_01m30s_MARK.webp", format="WEBP")
        bundle.write_meta(
            MeetingMeta(
                meeting_id="bundle_render",
                duration_sec=180.0,
                frames=[
                    FrameEntry(offset_sec=45.0, file="f_0001_00m45s_MARK.webp", is_mark=True),
                ],
                marks=[
                    MarkEntry(offset_sec=45.0, note="重点架构图", frame_file="f_0001_00m45s_MARK.webp"),
                ],
            )
        )
        cfg = AppConfig(publish=PublishConfig(include_mark_frames=True, mark_image_max_width=640))
        res_with_imgs = render_bundle_html(bundle.root, cfg)
        assert res_with_imgs.html_path == bundle.root / "minutes.html"
        assert res_with_imgs.html_path.is_file()
        assert res_with_imgs.title == "订单引擎流式重构评审"
        # 1 张来自 meta.frames + 1 张来自 frames/*_MARK.webp 兜底扫描
        assert res_with_imgs.mark_frames_embedded == 2
        assert "重点架构图" in res_with_imgs.html_path.read_text(encoding="utf-8")

        res_no_imgs = render_bundle_html(bundle.root, cfg, include_mark_frames=False)
        assert res_no_imgs.mark_frames_embedded == 0
        assert 'id="sec-frames"' not in res_no_imgs.html_path.read_text(encoding="utf-8")

    def test_publish_and_unpublish_local_only_and_ssh_atomic(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clear_publish_env(monkeypatch)
        assert len(generate_share_id()) == 24
        assert is_valid_share_id(generate_share_id())
        assert not is_valid_share_id("../etc/passwd")
        assert not is_valid_share_id("short")
        assert not is_valid_share_id("abc;rm -rf /")

        bundle = MeetingBundle(tmp_path / "2026-03-12_10-00-00_发布测试")
        bundle.ensure_dirs()
        (bundle.root / "minutes.md").write_text(
            "# 发布测试\n\n## 一、会议主题\n验证静态发布。\n",
            encoding="utf-8",
        )
        bundle.write_meta(MeetingMeta(meeting_id="2026-03-12_10-00-00_发布测试", duration_sec=60.0))
        bundle.write_status("done", stats={"minutes_file": "minutes.md", "utterance_count": 10})

        # 1) local_only 模式
        cfg_local = AppConfig(publish=PublishConfig(provider="local_only"))
        res_local = publish_bundle(bundle.root, cfg_local)
        assert res_local.provider == "local_only"
        assert res_local.share_id == ""
        assert res_local.share_url == ""
        assert res_local.reused_id is False
        assert res_local.html_path == bundle.root / "minutes.html"
        st_local = bundle.read_status()
        assert st_local is not None
        assert st_local.stage == "done"
        assert st_local.stats["utterance_count"] == 10
        assert st_local.stats["html_file"] == "minutes.html"

        # 2) ssh 模式缺必填配置报中文 ValueError
        cfg_missing = AppConfig(publish=PublishConfig(provider="ssh", ssh_target="my-vps"))
        with pytest.raises(ValueError, match="SSH 发布配置不完整"):
            publish_bundle(bundle.root, cfg_missing)

        # 3) ssh 模式首次发布 + 二次复用 + --new-id + unpublish（Mock subprocess.run）
        recorded_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
            recorded_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(publisher_mod.subprocess, "run", _fake_run)

        cfg_ssh = AppConfig(
            publish=PublishConfig(
                provider="ssh",
                ssh_target="my-vps",
                remote_dir="/var/www/meeting-notes/m",
                public_base_url="https://notes.example.com/m/",
            )
        )
        res1 = publish_bundle(bundle.root, cfg_ssh)
        assert res1.provider == "ssh"
        assert res1.reused_id is False
        assert len(res1.share_id) == 24
        assert is_valid_share_id(res1.share_id)
        assert res1.share_url == f"https://notes.example.com/m/{res1.share_id}"
        assert len(recorded_cmds) == 3
        assert recorded_cmds[0][0] == "ssh" and "mkdir -p /var/www/meeting-notes/m" in recorded_cmds[0][-1]
        assert recorded_cmds[1][0] == "scp" and recorded_cmds[1][-1].endswith(f"{res1.share_id}.html.tmp")
        assert recorded_cmds[2][0] == "ssh" and "chmod 644" in recorded_cmds[2][-1] and "mv -f" in recorded_cmds[2][-1]
        assert f"{res1.share_id}.html.tmp" in recorded_cmds[2][-1]
        assert f"{res1.share_id}.html" in recorded_cmds[2][-1]

        st1 = bundle.read_status()
        assert st1 is not None
        assert st1.stage == "done"
        assert st1.stats["utterance_count"] == 10
        assert st1.stats["share_id"] == res1.share_id
        assert st1.stats["share_url"] == res1.share_url
        assert st1.stats["published_at"]

        # 二次发布：原地复用同一 share_id
        recorded_cmds.clear()
        res2 = publish_bundle(bundle.root, cfg_ssh)
        assert res2.reused_id is True
        assert res2.share_id == res1.share_id
        assert res2.share_url == res1.share_url

        # new_id=True：强制换新 ID
        res3 = publish_bundle(bundle.root, cfg_ssh, new_id=True)
        assert res3.reused_id is False
        assert res3.share_id != res1.share_id
        assert res3.share_url == f"https://notes.example.com/m/{res3.share_id}"

        # unpublish：删除远端文件并清理状态
        recorded_cmds.clear()
        removed = unpublish_bundle(bundle.root, cfg_ssh)
        assert removed == res3.share_id
        assert len(recorded_cmds) == 1
        assert recorded_cmds[0][0] == "ssh"
        assert "rm -f" in recorded_cmds[0][-1]
        assert f"{res3.share_id}.html" in recorded_cmds[0][-1]
        assert f"{res3.share_id}.html.tmp" in recorded_cmds[0][-1]

        st_unpub = bundle.read_status()
        assert st_unpub is not None
        assert st_unpub.stage == "done"
        assert st_unpub.stats["share_id"] == ""
        assert st_unpub.stats["share_url"] == ""
        assert st_unpub.stats["unpublished_at"]

        # 再次撤回安全返回 None
        assert unpublish_bundle(bundle.root, cfg_ssh) is None

        # 撤回后再次 publish 必须生成新 share_id（不复用旧链接）
        res4 = publish_bundle(bundle.root, cfg_ssh)
        assert res4.reused_id is False
        assert res4.share_id != res3.share_id

        # 篡改 status.json 注入非法 share_id 时 unpublish 必须拒绝
        bundle.write_status("done", stats={"share_id": "../evil;rm -rf /"})
        with pytest.raises(ValueError, match="share_id 非法"):
            unpublish_bundle(bundle.root, cfg_ssh)

    def test_cli_publish_commands_and_generate_minutes_auto_publish(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._clear_publish_env(monkeypatch)
        monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)

        records_root = tmp_path / "records"
        bundle = MeetingBundle(records_root / "2026-03-13_15-00-00_CLI验收")
        bundle.ensure_dirs()
        _solid_image(1280, 720, 100).save(bundle.frames_dir / "f_0001_00m10s_MARK.webp", format="WEBP")
        bundle.write_meta(
            MeetingMeta(
                meeting_id="2026-03-13_15-00-00_CLI验收",
                title="CLI验收",
                duration_sec=90.0,
                frames=[FrameEntry(offset_sec=10.0, file="f_0001_00m10s_MARK.webp", is_mark=True)],
            )
        )
        bundle.write_timeline("# 会议时间轴\n\n- [00:10-00:20] Speaker 1：敲定 HTML 发布方案。\n")
        bundle.write_status("ready_for_minutes")

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            f"[paths]\nrecords_root = '{records_root.as_posix()}'\n\n"
            "[minutes]\nmode = 'local'\n\n"
            "[publish]\n"
            "auto_publish = true\n"
            "provider = 'ssh'\n"
            "ssh_target = 'my-vps'\n"
            "remote_dir = '/var/www/meeting-notes/m'\n"
            "public_base_url = 'https://notes.example.com/m'\n",
            encoding="utf-8",
        )

        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setattr(
            minutes_mod,
            "call_llm_markdown",
            lambda **kwargs: "# CLI 验收纪要\n\n## 一、会议主题\n确认自动发布流程。\n",
        )
        monkeypatch.setattr(
            publisher_mod.subprocess,
            "run",
            lambda cmd, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )

        # 1) generate_minutes 在 auto_publish=True 时自动发布并写入 share_url
        cfg = load_config(cfg_file)
        generate_minutes(bundle.root, cfg)
        st_auto = bundle.read_status()
        assert st_auto is not None
        assert st_auto.stage == "done"
        assert str(st_auto.stats.get("share_url", "")).startswith("https://notes.example.com/m/")
        first_id = str(st_auto.stats["share_id"])

        # 2) 自动发布失败时不得回滚 done 状态或抛出异常
        def _fail_publish(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("SSH 连接超时")

        monkeypatch.setattr(minutes_mod, "publish_bundle", _fail_publish)
        out_path = generate_minutes(bundle.root, cfg, force=True)
        assert out_path.is_file()
        st_still_done = bundle.read_status()
        assert st_still_done is not None
        assert st_still_done.stage == "done"
        assert "自动发布会议纪要 HTML 失败" in capsys.readouterr().err

        # 恢复 publish_bundle 以测 CLI 命令
        monkeypatch.setattr(minutes_mod, "publish_bundle", publish_bundle)

        # 3) CLI render-html --no-images
        rc_render = cli_main(
            ["render-html", str(bundle.root), "--no-images", "--config", str(cfg_file)]
        )
        assert rc_render == 0
        out_render = capsys.readouterr().out
        assert "内联打标帧 0 张" in out_render

        # 4) CLI publish --json（复用原 ID）
        rc_pub = cli_main(["publish", str(bundle.root), "--json", "--config", str(cfg_file)])
        assert rc_pub == 0
        pub_payload = json.loads(capsys.readouterr().out)
        assert pub_payload["share_id"] == first_id
        assert pub_payload["reused_id"] is True
        assert pub_payload["provider"] == "ssh"
        assert pub_payload["mark_frames_embedded"] == 1

        # 5) CLI publish --new-id --json
        rc_pub_new = cli_main(
            ["publish", str(bundle.root), "--new-id", "--json", "--config", str(cfg_file)]
        )
        assert rc_pub_new == 0
        pub_new_payload = json.loads(capsys.readouterr().out)
        assert pub_new_payload["share_id"] != first_id
        assert pub_new_payload["reused_id"] is False

        # 6) CLI unpublish
        rc_unpub = cli_main(["unpublish", str(bundle.root), "--config", str(cfg_file)])
        assert rc_unpub == 0
        assert pub_new_payload["share_id"] in capsys.readouterr().out

        # 7) CLI minutes --publish（即使复用已有 minutes.md 也会发布一次）
        rc_min_pub = cli_main(["minutes", str(bundle.root), "--publish", "--config", str(cfg_file)])
        assert rc_min_pub == 0
        out_min_pub = capsys.readouterr().out
        assert "在线分享链接：https://notes.example.com/m/" in out_min_pub


def test_app_icon_assets_launcher_and_minutes_html_favicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """校验应用图标资产、原生引导器文件存在性以及会议纪要 HTML 内嵌 Favicon 一致性。"""
    assets_dir = PROJECT_ROOT / "src" / "meeting_assistant" / "assets"
    app_png = assets_dir / "app-icon.png"
    favicon_png = assets_dir / "favicon-64.png"
    app_ico = assets_dir / "app-icon.ico"

    assert app_png.is_file()
    assert favicon_png.is_file()
    assert app_ico.is_file()

    with Image.open(app_png) as im_png:
        assert im_png.size == (512, 512)
        assert im_png.mode == "RGBA"

    with Image.open(favicon_png) as im_fav:
        assert im_fav.size == (64, 64)
        assert im_fav.mode == "RGBA"

    ico_bytes = app_ico.read_bytes()
    reserved, ico_type, count = struct.unpack_from("<HHH", ico_bytes, 0)
    assert (reserved, ico_type) == (0, 1)
    ico_dims: set[int] = set()
    for idx in range(count):
        width, height = struct.unpack_from("<BB", ico_bytes, 6 + idx * 16)
        rw = 256 if width == 0 else width
        rh = 256 if height == 0 else height
        assert rw == rh
        ico_dims.add(rw)
    assert ico_dims == {16, 24, 32, 48, 64, 128, 256}

    launcher_cs = PROJECT_ROOT / "launcher" / "MeetingAssistant.cs"
    setup_ps1 = PROJECT_ROOT / "scripts" / "setup-launcher.ps1"
    assert launcher_cs.is_file()
    assert setup_ps1.is_file()
    assert setup_ps1.read_bytes().startswith(b"\xef\xbb\xbf")

    expected_b64 = base64.b64encode(favicon_png.read_bytes()).decode("ascii")
    expected_link = f'<link rel="icon" type="image/png" href="data:image/png;base64,{expected_b64}" />'
    expected_brand_icon = f'<img class="brand-icon" src="data:image/png;base64,{expected_b64}"'
    html_out, _ = render_minutes_markdown_to_html("# 图标测试\n\n## 一、会议主题\n校验 Favicon。\n")
    assert expected_link in html_out
    assert expected_brand_icon in html_out
    assert '<span class="brand-dot"' not in html_out

    monkeypatch.setattr(html_renderer_mod, "_load_favicon_data_uri", lambda: "")
    fallback_html_out, _ = render_minutes_markdown_to_html("# 图标测试\n\n## 一、会议主题\n校验回退。\n")
    assert '<span class="brand-dot"' in fallback_html_out
    assert '<img class="brand-icon"' not in fallback_html_out
