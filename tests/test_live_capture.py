"""实时采集阶段单元测试：热键解析、静音时钟防漂移补齐、窗口/主屏捕获与会话编排。"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import threading
import time
import tkinter as tk
import wave
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
from PIL import Image

from meeting_assistant.audio_capture import (
    AudioCaptureResult,
    DriftCompensatedTrackWriter,
    DualTrackAudioRecorder,
    SessionClock,
    StoppedAudioTracks,
    finalize_stopped_audio,
)
from meeting_assistant.bundle import MeetingBundle
from meeting_assistant.config import (
    AppConfig,
    CaptureConfig,
    MinutesConfig,
    OrcaConfig,
    PathsConfig,
    TranscribeConfig,
    load_config,
)
from meeting_assistant.recorder import (
    LiveRecordingSession,
    PendingFinalization,
    process_pending_recording,
)
import meeting_assistant.tray as tray_mod
from meeting_assistant.tray import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    MOD_WIN,
    STOP_CONFIRM_TIMEOUT_SEC,
    TITLE_PLACEHOLDER,
    MeetingTrayApp,
    ScreenHighlightOverlay,
    clamp_position_to_virtual_screen,
    create_tray_icon_image,
    format_hotkey_label,
    load_ui_position,
    load_ui_state,
    parse_hotkey,
    resolve_ui_state_path,
    save_ui_position,
    save_ui_state,
)
from meeting_assistant.window_capture import (
    CaptureResult,
    MonitorInfo,
    ScreenWindowCapturer,
    WindowCandidate,
    find_primary_monitor,
    list_monitors,
    resolve_target_monitor,
)


class _FakeClockSource:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class TestHotkeyParsing:
    def test_parse_standard_hotkeys(self) -> None:
        mods_toggle, vk_toggle = parse_hotkey("alt+shift+r")
        assert mods_toggle == (MOD_ALT | MOD_SHIFT | MOD_NOREPEAT)
        assert vk_toggle == ord("R")

        mods, vk = parse_hotkey("ctrl+shift+r")
        assert mods == (MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT)
        assert vk == ord("R")

        mods_plain, vk_plain = parse_hotkey("ctrl+shift+m", include_norepeat=False)
        assert mods_plain == (MOD_CONTROL | MOD_SHIFT)
        assert vk_plain == ord("M")

        mods_fn, vk_fn = parse_hotkey("Alt+F12")
        assert mods_fn == (MOD_ALT | MOD_NOREPEAT)
        assert vk_fn == 0x7B

        mods_win, vk_win = parse_hotkey("win + shift + space")
        assert mods_win == (MOD_WIN | MOD_SHIFT | MOD_NOREPEAT)
        assert vk_win == 0x20

        assert format_hotkey_label("alt+shift+r") == "Alt+Shift+R"
        assert CaptureConfig().hotkey_toggle == "alt+shift+r"

    @pytest.mark.parametrize(
        "bad_hotkey",
        [
            "",
            "   ",
            "ctrl+shift",
            "ctrl+a+b",
            "ctrl+unknown_key",
            "alt+f25",
        ],
    )
    def test_parse_invalid_hotkeys_raise(self, bad_hotkey: str) -> None:
        with pytest.raises(ValueError):
            parse_hotkey(bad_hotkey)

    def test_tray_icon_images_generated_for_all_states(self) -> None:
        all_states = ("idle", "recording", "paused", "transcribing", "done", "error", "self_test")
        rendered: dict[str, Image.Image] = {}
        for st in all_states:
            img = create_tray_icon_image(st)  # type: ignore[arg-type]
            assert img.size == (64, 64)
            assert img.mode == "RGBA"
            rendered[st] = img

        # idle 使用方案 A 新图标：麦克风主体中心 (32, 28) 呈现高亮纯白
        r, g, b, a = rendered["idle"].getpixel((32, 28))
        assert (r, g, b) >= (240, 240, 240)
        assert a >= 240

        # idle 与各主要状态图标像素数据互不相同，且角标之间可区分
        distinct_states = ("idle", "recording", "paused", "transcribing", "done", "error")
        payloads = {st: rendered[st].tobytes() for st in distinct_states}
        assert len(set(payloads.values())) == len(distinct_states)

        # recording 右下角微光中心经 alpha_composite 合成，必须保持不透明红调而非半透挖洞
        rec_r, rec_g, rec_b, rec_a = rendered["recording"].getpixel((48, 48))
        assert rec_a == 255
        assert rec_r > rec_g and rec_r > rec_b

        # 返回副本不污染内部缓存
        rendered["idle"].putpixel((32, 28), (0, 0, 0, 255))
        fresh_idle = create_tray_icon_image("idle")
        assert fresh_idle.getpixel((32, 28))[:3] >= (240, 240, 240)

    def test_tray_icon_fallback_when_asset_missing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        missing = tmp_path / "nonexistent-app-icon.png"
        monkeypatch.setattr(tray_mod, "_TRAY_APP_ICON_PATH", missing)
        for st in ("idle", "recording", "paused", "transcribing", "done", "error", "self_test"):
            img = create_tray_icon_image(st)  # type: ignore[arg-type]
            assert img.size == (64, 64)
            assert img.mode == "RGBA"

        # 回退版待机图标为深灰/浅灰几何圆环，中心非纯白
        r, g, b, _ = create_tray_icon_image("idle").getpixel((32, 28))
        assert (r, g, b) < (220, 220, 220)


class TestDriftCompensatedClockAndSilencePadding:
    def test_loopback_gap_2_5s_auto_padded_with_silence(self, tmp_path: Path) -> None:
        fake_now = _FakeClockSource(10.0)
        clock = SessionClock(time_fn=fake_now)
        sample_rate = 16000
        channels = 2
        bytes_per_frame = channels * 2  # int16 stereo

        wav_path = tmp_path / "remote.wav"
        writer = DriftCompensatedTrackWriter(
            wav_path,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=2,
        )

        clock.start()

        # 前 0.5 秒正常收到非零音频回调（25 个 20ms 块）
        chunk_frames = int(sample_rate * 0.02)
        tone_chunk = b"\x01\x02" * (chunk_frames * channels)
        for _ in range(25):
            fake_now.advance(0.02)
            padded, written = writer.write_pcm(tone_chunk, clock.elapsed())
            assert padded == 0
            assert written == chunk_frames

        assert writer.written_duration_sec == pytest.approx(0.5, abs=1e-4)

        # 模拟 WASAPI Loopback 在静音期间中断回调 2.5 秒（时钟来到 3.0s）
        fake_now.advance(2.5)
        assert clock.elapsed() == pytest.approx(3.0, abs=1e-6)

        # 恢复声音：到达一个 20ms 音频块，应自动补齐 2.48s 静音后写入该 0.02s 块，总时长精确对齐 3.0s
        padded_frames, written_frames = writer.write_pcm(tone_chunk, clock.elapsed())
        expected_padded = int(round(2.48 * sample_rate))
        assert abs(padded_frames - expected_padded) <= 2
        assert written_frames == chunk_frames
        assert writer.written_duration_sec == pytest.approx(3.0, abs=0.002)

        final_sec = clock.stop()
        writer.pad_silence_to(final_sec, threshold_sec=0.0)
        writer.close()

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == sample_rate
            assert wf.getnchannels() == channels
            total_frames = wf.getnframes()
            assert total_frames == int(round(3.0 * sample_rate))
            # 抽查 1.0s ~ 2.0s 中断区段全部为 0x00 静音字节
            wf.setpos(int(1.0 * sample_rate))
            silent_segment = wf.readframes(int(1.0 * sample_rate))
            assert len(silent_segment) == int(1.0 * sample_rate) * bytes_per_frame
            assert silent_segment == (b"\x00" * len(silent_segment))

    def test_pause_resume_does_not_mispad_silence(self, tmp_path: Path) -> None:
        fake_now = _FakeClockSource(50.0)
        clock = SessionClock(time_fn=fake_now)
        sample_rate = 16000
        wav_path = tmp_path / "paused.wav"
        writer = DriftCompensatedTrackWriter(wav_path, sample_rate=sample_rate, channels=1)

        clock.start()

        # 活跃录制 1.0 秒（全程静音由守护线程补齐）
        fake_now.advance(1.0)
        padded_1 = writer.pad_silence_to(clock.elapsed(), threshold_sec=0.15)
        assert padded_1 == sample_rate

        # 暂停 5.0 秒：时钟与写入均应保持在 1.0 秒，严禁误补静音
        paused_at = clock.pause()
        assert paused_at == pytest.approx(1.0, abs=1e-6)
        writer.pad_silence_to(paused_at, threshold_sec=0.0)

        fake_now.advance(5.0)
        assert clock.elapsed() == pytest.approx(1.0, abs=1e-6)
        assert writer.pad_silence_to(clock.elapsed(), threshold_sec=0.0) == 0
        assert writer.written_frames == sample_rate

        # 恢复录制后再活跃 1.5 秒 -> 总有效时长 2.5 秒
        clock.resume()
        fake_now.advance(1.5)
        final_sec = clock.stop()
        assert final_sec == pytest.approx(2.5, abs=1e-6)
        writer.pad_silence_to(final_sec, threshold_sec=0.0)
        writer.close()

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnframes() == int(round(2.5 * sample_rate))


class TestScreenWindowCapturer:
    def test_capture_returns_valid_non_black_rgb_image(self) -> None:
        capturer = ScreenWindowCapturer()
        res = capturer.capture_with_meta()
        assert isinstance(res.image, Image.Image)
        assert res.image.mode == "RGB"
        assert res.image.width > 0
        assert res.image.height > 0
        mean_luma = float(np.asarray(res.image.convert("L"), dtype=np.float32).mean())
        assert mean_luma >= 4.0

    def test_black_window_falls_back_to_primary_monitor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.window_capture as wc

        black_img = Image.new("RGB", (640, 480), color=(0, 0, 0))
        bright_img = Image.new("RGB", (1280, 720), color=(140, 150, 160))

        monkeypatch.setattr(
            wc,
            "find_target_meeting_window",
            lambda **kwargs: WindowCandidate(hwnd=12345, title="腾讯会议 - 评审", width=1280, height=720),
        )
        monkeypatch.setattr(wc, "capture_window_printwindow", lambda hwnd: black_img)
        monkeypatch.setattr(wc, "capture_primary_monitor", lambda idx=1: bright_img)

        res = ScreenWindowCapturer().capture_with_meta()
        assert res.source == "monitor"
        assert res.image.size == (1280, 720)

    def test_dual_monitor_list_and_find_primary_when_index_2_is_primary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.window_capture as wc

        fake_raw_monitors = [
            {"left": -1920, "top": 0, "width": 3840, "height": 1080},
            {
                "left": -1920,
                "top": 0,
                "width": 1920,
                "height": 1080,
                "is_primary": False,
                "unique_id": r"\\?\DISPLAY#AOC2702#5&00000001&0&UID1001#{e6f07b5f}",
            },
            {
                "left": 0,
                "top": 0,
                "width": 1920,
                "height": 1080,
                "is_primary": True,
                "unique_id": r"\\?\DISPLAY#HKC2473#5&00000001&0&UID1002#{e6f07b5f}",
            },
        ]

        class _FakeMSS:
            monitors = fake_raw_monitors

            def __enter__(self) -> "_FakeMSS":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        monkeypatch.setattr(wc.mss, "MSS", _FakeMSS)

        monitors = list_monitors()
        assert len(monitors) == 2

        left_mon, right_mon = monitors
        assert left_mon.index == 1
        assert left_mon.is_primary is False
        assert left_mon.position_hint == "左"
        assert left_mon.brand == "AOC2702"
        assert left_mon.short_label == "屏1·左(AOC)"

        assert right_mon.index == 2
        assert right_mon.is_primary is True
        assert right_mon.position_hint == "右"
        assert right_mon.brand == "HKC2473"
        assert right_mon.short_label == "屏2·右主(HKC)"

        primary = find_primary_monitor(monitors)
        assert primary is not None
        assert primary.index == 2
        assert primary.unique_id == right_mon.unique_id

        # 目标解析：auto -> 主屏；unique_id -> 精确匹配；index:1 -> 副屏；拔出不存在 -> 回退主屏
        assert resolve_target_monitor("auto", monitors) == right_mon
        assert resolve_target_monitor(left_mon.unique_id, monitors) == left_mon
        assert resolve_target_monitor("index:1", monitors) == left_mon
        assert resolve_target_monitor("2", monitors) == right_mon
        assert resolve_target_monitor(r"\\?\DISPLAY#MISSING#0", monitors) == right_mon

    def test_capturer_auto_explicit_target_and_missing_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.window_capture as wc

        left_mon = MonitorInfo(
            index=1,
            unique_id=r"\\?\DISPLAY#AOC2702#1",
            brand="AOC2702",
            left=-1920,
            top=0,
            width=1920,
            height=1080,
            is_primary=False,
            position_hint="左",
            short_label="屏1·左(AOC)",
        )
        right_mon = MonitorInfo(
            index=2,
            unique_id=r"\\?\DISPLAY#HKC2473#2",
            brand="HKC2473",
            left=0,
            top=0,
            width=1920,
            height=1080,
            is_primary=True,
            position_hint="右",
            short_label="屏2·右主(HKC)",
        )
        monitors_state = [left_mon, right_mon]

        win_img = Image.new("RGB", (800, 600), color=(200, 200, 200))
        left_img = Image.new("RGB", (1920, 1080), color=(30, 100, 200))
        right_img = Image.new("RGB", (1920, 1080), color=(50, 180, 90))

        window_probe_calls: list[int] = []
        primary_capture_indices: list[int | None] = []
        captured_monitors: list[int] = []

        def _fake_find_window(**_kwargs: Any) -> WindowCandidate | None:
            window_probe_calls.append(1)
            return WindowCandidate(hwnd=999, title="腾讯会议", width=1280, height=720)

        monkeypatch.setattr(wc, "list_monitors", lambda: list(monitors_state))
        monkeypatch.setattr(wc, "find_target_meeting_window", _fake_find_window)
        monkeypatch.setattr(wc, "capture_window_printwindow", lambda hwnd: win_img)
        monkeypatch.setattr(
            wc,
            "capture_monitor",
            lambda mon: (captured_monitors.append(mon.index), left_img if mon.index == 1 else right_img)[1],
        )
        monkeypatch.setattr(
            wc,
            "capture_primary_monitor",
            lambda idx=None: (primary_capture_indices.append(idx), right_img)[1],
        )

        # 1) auto 模式：存在有效腾讯会议窗口 -> 优先返回窗口
        capturer = ScreenWindowCapturer(capture_target="auto")
        res_win = capturer.capture_with_meta()
        assert res_win.source == "window"
        assert res_win.window_title == "腾讯会议"
        assert len(window_probe_calls) == 1

        # 2) 指定具体副屏 unique_id -> 跳过窗口探测，直接抓取左侧副屏
        capturer.set_target(left_mon.unique_id)
        res_left = capturer.capture_with_meta()
        assert res_left.source == "monitor"
        assert res_left.monitor_label == "屏1·左(AOC)"
        assert len(window_probe_calls) == 1  # 未再次调用窗口探测
        assert captured_monitors == [1]

        # 3) 拔掉副屏后目标缺失 -> 安全回退真实主屏（right_mon）
        monitors_state[:] = [right_mon]
        res_fallback = capturer.capture_with_meta()
        assert res_fallback.source == "monitor"
        assert res_fallback.monitor_label == "屏2·右主(HKC)"
        assert captured_monitors == [1, 2]

        # 4) 切回 auto 且无会议窗口 -> 回退真实主屏 index=2
        capturer.set_target("auto")
        monitors_state[:] = [left_mon, right_mon]
        monkeypatch.setattr(wc, "find_target_meeting_window", lambda **_kw: None)
        res_auto_mon = capturer.capture_with_meta()
        assert res_auto_mon.source == "monitor"
        assert res_auto_mon.monitor_label == "屏2·右主(HKC)"
        assert primary_capture_indices == [2]


class _DummyAudioRecorder:
    def __init__(
        self,
        output_dir: Path | str,
        *,
        ffmpeg_path: Path | str,
        audio_mode: str = "dual_track",
        clock: SessionClock | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.audio_mode = audio_mode
        self.clock = clock or SessionClock()
        self.remote_device_name = "Mock Loopback"
        self.mic_device_name = "Mock Mic"

    def start(self) -> str:
        return self.audio_mode

    def pause(self) -> float:
        return self.clock.pause()

    def resume(self) -> float:
        return self.clock.resume()

    def stop(self) -> AudioCaptureResult:
        dur = max(1.0, self.clock.stop())
        (self.output_dir / "audio_remote.opus").write_bytes(b"OggS-mock-remote")
        (self.output_dir / "audio_mic.opus").write_bytes(b"OggS-mock-mic")
        return AudioCaptureResult(
            duration_sec=round(dur, 2),
            audio_mode="dual_track",
            remote_file="audio_remote.opus",
            mic_file="audio_mic.opus",
            remote_device=self.remote_device_name,
            mic_device=self.mic_device_name,
        )


class _DummyCapturer:
    def __init__(self) -> None:
        self._count = 0

    def capture_with_meta(self) -> CaptureResult:
        self._count += 1
        gray = 80 if self._count == 1 else 180
        img = Image.new("RGB", (640, 360), color=(gray, gray, gray))
        return CaptureResult(image=img, source="monitor", window_title="")


class TestLiveRecordingSession:
    def test_session_lifecycle_mark_pause_resume_stop(self, tmp_path: Path) -> None:
        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(
                audio_mode="dual_track",
                frame_sample_interval_sec=0.5,
                frame_min_gap_sec=1.0,
                frame_stabilize_sec=0.2,
            ),
            orca=OrcaConfig(auto_trigger=False),
        )

        session = LiveRecordingSession(
            cfg,
            capturer=_DummyCapturer(),  # type: ignore[arg-type]
            audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
        )
        bundle = session.start(title="架构评审 / Test")
        assert session.state == "recording"
        assert "架构评审" in bundle.root.name

        mark_entry = session.mark(note="核心结论")
        assert mark_entry is not None
        assert mark_entry.is_mark is True
        assert mark_entry.file.endswith("_MARK.webp")

        session.pause()
        assert session.state == "paused"
        session.resume()
        assert session.state == "recording"

        out_dir = session.stop(auto_transcribe=False, auto_trigger=False)
        assert out_dir == bundle.root
        assert session.state == "stopped"

        loaded = MeetingBundle(out_dir)
        meta = loaded.read_meta()
        status = loaded.read_status()
        assert meta.source_type == "live"
        assert meta.audio_mode == "dual_track"
        assert meta.audio_files.remote == "audio_remote.opus"
        assert meta.audio_files.mic == "audio_mic.opus"
        assert len(meta.marks) == 1
        assert meta.marks[0].note == "核心结论"
        assert any(f.is_mark for f in meta.frames)
        assert status is not None
        assert status.stage == "imported"

    def test_session_hot_switch_capture_target_during_recording(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.window_capture as wc

        left_mon = MonitorInfo(
            index=1,
            unique_id=r"\\?\DISPLAY#AOC2702#1",
            brand="AOC2702",
            left=-1920,
            top=0,
            width=1920,
            height=1080,
            is_primary=False,
            position_hint="左",
            short_label="屏1·左(AOC)",
        )
        right_mon = MonitorInfo(
            index=2,
            unique_id=r"\\?\DISPLAY#HKC2473#2",
            brand="HKC2473",
            left=0,
            top=0,
            width=1920,
            height=1080,
            is_primary=True,
            position_hint="右",
            short_label="屏2·右主(HKC)",
        )
        monkeypatch.setattr(wc, "list_monitors", lambda: [left_mon, right_mon])
        monkeypatch.setattr(wc, "find_target_meeting_window", lambda **_kw: None)
        monkeypatch.setattr(
            wc,
            "capture_monitor",
            lambda mon: Image.new(
                "RGB", (640, 360), color=(40, 80, 200) if mon.index == 1 else (200, 120, 40)
            ),
        )
        monkeypatch.setattr(
            wc,
            "capture_primary_monitor",
            lambda idx=None: Image.new("RGB", (640, 360), color=(200, 120, 40)),
        )

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(
                audio_mode="dual_track",
                capture_target="auto",
                frame_sample_interval_sec=5.0,
                frame_min_gap_sec=0.5,
                frame_stabilize_sec=0.1,
            ),
            orca=OrcaConfig(auto_trigger=False),
        )

        session = LiveRecordingSession(
            cfg,
            audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
        )
        session.start(title="热切换测试")
        try:
            assert session.capture_target == "auto"
            session.mark(note="主屏画面")
            assert session.last_monitor_label == "屏2·右主(HKC)"

            updated = session.set_capture_target(left_mon.unique_id)
            assert updated == left_mon.unique_id
            assert session.capture_target == left_mon.unique_id
            assert session.state == "recording"

            session.mark(note="切副屏后")
            assert session.last_monitor_label == "屏1·左(AOC)"
        finally:
            session.stop(auto_transcribe=False, auto_trigger=False)

    def test_live_rolling_preparse_and_inflight_handover(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.recorder as rec_mod

        fake_ffmpeg = tmp_path / "ffmpeg.exe"
        fake_ffmpeg.write_bytes(b"")

        win2_started = threading.Event()
        release_win2 = threading.Event()
        win2_finished = threading.Event()
        remote_calls: list[int] = []
        mic_calls: list[int] = []
        progress_events: list[tuple[int, int, int]] = []
        transcribe_bundle_called = threading.Event()
        transcribe_bundle_saw_win2_done = {"remote": False, "mic": False}

        class _LiveMockAudioRecorder:
            def __init__(
                self,
                output_dir: Path | str,
                *,
                ffmpeg_path: Path | str,
                audio_mode: str = "dual_track",
                clock: SessionClock | None = None,
            ) -> None:
                self.output_dir = Path(output_dir)
                self.ffmpeg_path = Path(ffmpeg_path)
                self.audio_mode = audio_mode
                self.clock = clock or SessionClock()
                self.remote_device_name = "Mock Loopback"
                self.mic_device_name = "Mock Mic"
                self.written_sec = 0.0
                self.stopped_streams = False

            def start(self) -> str:
                return self.audio_mode

            def get_written_duration_sec(self) -> float:
                return self.written_sec

            def read_remote_pcm_range(self, start_sec: float, end_sec: float) -> tuple[bytes, int, int]:
                if self.written_sec < end_sec:
                    return (b"", 16000, 1)
                return (b"\x01\x02" * 160, 16000, 1)

            def read_mic_pcm_range(self, start_sec: float, end_sec: float) -> tuple[bytes, int, int] | None:
                if self.audio_mode != "dual_track":
                    return None
                return (b"\x03\x04" * 160, 16000, 1)

            def stop_streams(self) -> StoppedAudioTracks:
                self.stopped_streams = True
                raw_remote = self.output_dir / ".raw_remote.wav"
                raw_mic = self.output_dir / ".raw_mic.wav"
                raw_remote.write_bytes(b"RIFF-mock-remote")
                raw_mic.write_bytes(b"RIFF-mock-mic")
                return StoppedAudioTracks(
                    duration_sec=self.written_sec,
                    audio_mode="dual_track",
                    output_dir=self.output_dir,
                    ffmpeg_path=self.ffmpeg_path,
                    remote_wav_path=raw_remote,
                    mic_wav_path=raw_mic,
                    remote_device=self.remote_device_name,
                    mic_device=self.mic_device_name,
                )

        created_audio: list[_LiveMockAudioRecorder] = []

        def _audio_factory(*args: Any, **kwargs: Any) -> _LiveMockAudioRecorder:
            inst = _LiveMockAudioRecorder(*args, **kwargs)
            created_audio.append(inst)
            return inst

        def _fake_transcode_pcm(
            pcm_bytes: bytes,
            *,
            sample_rate: int,
            channels: int,
            opus_path: Path,
            ffmpeg_path: Path,
        ) -> Path:
            assert pcm_bytes
            assert sample_rate == 16000 and channels == 1
            opus_path.parent.mkdir(parents=True, exist_ok=True)
            opus_path.write_bytes(b"OggS-live-chunk")
            return opus_path

        def _fake_live_remote(
            *,
            plan: Any,
            bundle: MeetingBundle,
            frames: Any,
            chunk_audio_path: Path,
            glossary_text: str,
            config: AppConfig,
            api_key: str,
        ) -> Any:
            assert chunk_audio_path.is_file()
            assert api_key == "test-live-key"
            if plan.index == 2:
                win2_started.set()
                assert release_win2.wait(timeout=5.0)
            remote_calls.append(plan.index)
            (bundle.chunks_dir / f"remote_{plan.index:03d}.json").write_text("{}", encoding="utf-8")
            return None

        def _fake_live_mic(
            *,
            plan: Any,
            bundle: MeetingBundle,
            window_audio_path: Path,
            glossary_text: str,
            config: AppConfig,
            api_key: str,
        ) -> list[Any]:
            assert window_audio_path.is_file()
            mic_calls.append(plan.index)
            (bundle.chunks_dir / f"mic_window_{plan.index:03d}.json").write_text(
                "{}", encoding="utf-8"
            )
            if plan.index == 2:
                win2_finished.set()
            return []

        def _fake_finalize(stopped: StoppedAudioTracks) -> AudioCaptureResult:
            (stopped.output_dir / "audio_remote.opus").write_bytes(b"OggS-full-remote")
            (stopped.output_dir / "audio_mic.opus").write_bytes(b"OggS-full-mic")
            return AudioCaptureResult(
                duration_sec=stopped.duration_sec,
                audio_mode="dual_track",
                remote_file="audio_remote.opus",
                mic_file="audio_mic.opus",
            )

        def _fake_transcribe_bundle(bundle_dir: Path, config: AppConfig) -> None:
            chunks_dir = Path(bundle_dir) / "chunks"
            transcribe_bundle_saw_win2_done["remote"] = (chunks_dir / "remote_002.json").is_file()
            transcribe_bundle_saw_win2_done["mic"] = (chunks_dir / "mic_window_002.json").is_file()
            transcribe_bundle_called.set()

        monkeypatch.setattr(rec_mod, "get_gemini_api_key", lambda: "test-live-key")
        monkeypatch.setattr(rec_mod, "transcode_pcm_bytes_to_opus", _fake_transcode_pcm)
        monkeypatch.setattr(rec_mod, "transcribe_live_remote_window", _fake_live_remote)
        monkeypatch.setattr(rec_mod, "transcribe_live_mic_window", _fake_live_mic)
        monkeypatch.setattr(rec_mod, "finalize_stopped_audio", _fake_finalize)
        monkeypatch.setattr(rec_mod, "transcribe_bundle", _fake_transcribe_bundle)

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path, ffmpeg_path=fake_ffmpeg),
            capture=CaptureConfig(
                audio_mode="dual_track",
                frame_sample_interval_sec=5.0,
                frame_min_gap_sec=0.5,
                frame_stabilize_sec=0.1,
            ),
            transcribe=TranscribeConfig(
                chunk_duration_sec=4,
                chunk_overlap_sec=1,
                live_transcribe_enabled=True,
            ),
            orca=OrcaConfig(auto_trigger=False),
        )

        session = LiveRecordingSession(
            cfg,
            capturer=_DummyCapturer(),  # type: ignore[arg-type]
            audio_recorder_factory=_audio_factory,  # type: ignore[arg-type]
            live_buffer_sec=0.5,
            live_poll_interval_sec=0.05,
            on_live_progress=lambda c, i, f: progress_events.append((c, i, f)),
        )

        bundle = session.start(title="实时预解析测试")
        try:
            meta = bundle.read_meta()
            assert meta.chunk_duration_sec == 4.0
            assert meta.chunk_overlap_sec == 1.0
            assert len(created_audio) == 1
            audio = created_audio[0]

            # 窗口0: [0, 4] (+0.5=4.5), 窗口1: [3, 7] (+0.5=7.5)
            audio.written_sec = 7.6
            deadline = time.monotonic() + 3.0
            while session.live_completed_chunks < 2 and time.monotonic() < deadline:
                time.sleep(0.03)

            assert session.live_completed_chunks == 2
            assert session.live_failed_chunks == 0
            assert sorted(remote_calls) == [0, 1]
            assert sorted(mic_calls) == [0, 1]
            assert any(c == 2 for c, _i, _f in progress_events)

            # 窗口2: [6, 10] (+0.5=10.5)，卡在途时立刻停录，应零等待释放硬件并移交 Future
            audio.written_sec = 10.6
            assert win2_started.wait(timeout=3.0)

            t0 = time.monotonic()
            pending = session.stop_capture()
            stop_elapsed = time.monotonic() - t0
            assert stop_elapsed < 1.0
            assert audio.stopped_streams is True
            assert len(pending.inflight_live_futures) == 1
            assert pending.inflight_live_futures[0].done() is False
            assert pending.live_executor is not None
            events_count_at_stop = len(progress_events)

            # 后台收尾必须等待在途实时窗口落盘后再调用 transcribe_bundle
            bg_errors: list[Exception] = []

            def _run_finalize() -> None:
                try:
                    process_pending_recording(
                        pending, auto_transcribe=True, auto_trigger=False, auto_minutes=False
                    )
                except Exception as exc:
                    bg_errors.append(exc)

            bg_thread = threading.Thread(target=_run_finalize, daemon=True)
            bg_thread.start()
            time.sleep(0.15)
            assert transcribe_bundle_called.is_set() is False

            release_win2.set()
            assert win2_finished.wait(timeout=3.0)
            assert transcribe_bundle_called.wait(timeout=3.0)
            bg_thread.join(timeout=3.0)

            assert bg_errors == []
            assert transcribe_bundle_saw_win2_done == {"remote": True, "mic": True}
            assert sorted(remote_calls) == [0, 1, 2]
            assert sorted(mic_calls) == [0, 1, 2]
            # 停录后已清空 on_live_progress，旧会话在途窗口完成不得再触发进度回调
            assert len(progress_events) == events_count_at_stop
        finally:
            release_win2.set()
            if session.state in ("recording", "paused"):
                session.stop(auto_transcribe=False, auto_trigger=False)

    def test_process_pending_recording_auto_local_minutes_and_stage_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.cli as cli_mod
        import meeting_assistant.recorder as rec_mod

        def _make_pending(cfg: AppConfig, title: str) -> PendingFinalization:
            session = LiveRecordingSession(
                cfg,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
            )
            session.start(title=title)
            return session.stop_capture()

        transcribed: list[Path] = []
        generated: list[Path] = []
        triggered: list[str] = []

        monkeypatch.setattr(rec_mod, "transcribe_bundle", lambda b, c: transcribed.append(Path(b)))
        monkeypatch.setattr(
            rec_mod,
            "generate_minutes",
            lambda b, c: (generated.append(Path(b)), Path(b) / "minutes.md")[1],
        )
        monkeypatch.setattr(
            cli_mod,
            "trigger_orca_bot",
            lambda c: (triggered.append(c.orca.automation_id), 0)[1],
        )

        # 1) mode=auto 且无 Orca automation_id -> 自动本地生成纪要并回调 generating_minutes
        cfg_local = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "local"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id="", auto_trigger=True),
        )
        stages_local: list[str] = []
        pending_local = _make_pending(cfg_local, "本地纪要测试")
        out_local = process_pending_recording(pending_local, on_stage=stages_local.append)
        assert out_local == pending_local.bundle.root
        assert stages_local == ["encoding", "transcribing", "generating_minutes"]
        assert transcribed == [out_local]
        assert generated == [out_local]
        assert triggered == []

        # 2) mode=auto 且已配置 Orca automation_id + auto_trigger=True -> 走 Orca 触发
        cfg_orca = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "orca"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id="auto-xyz", auto_trigger=True),
        )
        stages_orca: list[str] = []
        pending_orca = _make_pending(cfg_orca, "Orca联动测试")
        process_pending_recording(pending_orca, on_stage=stages_orca.append)
        assert stages_orca == ["encoding", "transcribing", "triggering"]
        assert triggered == ["auto-xyz"]

        # 3) mode=none -> 仅转写，不生成本地纪要也不触发 Orca
        cfg_none = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "none"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            minutes=MinutesConfig(mode="none"),
            orca=OrcaConfig(automation_id="auto-xyz", auto_trigger=True),
        )
        stages_none: list[str] = []
        pending_none = _make_pending(cfg_none, "仅转写测试")
        process_pending_recording(pending_none, on_stage=stages_none.append)
        assert stages_none == ["encoding", "transcribing"]
        assert len(generated) == 1
        assert len(triggered) == 1


@pytest.fixture(scope="module")
def shared_tk_root() -> Iterator[tk.Tk]:
    """整个测试模块共享单个 Tk/Tcl 解释器，避免 Windows 下反复创建销毁 tk.Tk() 触发 TclError。"""
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


@pytest.fixture()
def use_shared_tk(shared_tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch) -> tk.Tk:
    import meeting_assistant.tray as tray_mod

    monkeypatch.setattr(tray_mod.tk, "Tk", lambda: tk.Toplevel(shared_tk_root))
    return shared_tk_root


def _load_hatch_build_module() -> Any:
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("meeting_assistant_hatch_build", root / "hatch_build.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTrayStartupUX:
    def test_launcher_build_hook_registered_and_vbs_removed(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        assert not list(project_root.glob("*.vbs"))
        assert (project_root / "hatch_build.py").is_file()
        pyproject_text = (project_root / "pyproject.toml").read_text(encoding="utf-8")
        assert "[tool.hatch.build.targets.wheel.hooks.custom]" in pyproject_text
        assert 'path = "hatch_build.py"' in pyproject_text

    def test_custom_build_hook_only_triggers_on_editable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hb = _load_hatch_build_module()
        called: list[Path] = []
        monkeypatch.setattr(hb, "build_windows_launcher", lambda root, **kw: called.append(root))

        hook = hb.CustomBuildHook(str(tmp_path))
        hook.initialize("standard", {})
        assert called == []

        hook.initialize("editable", {})
        assert called == [tmp_path]

    def test_build_windows_launcher_skips_on_non_win32(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hb = _load_hatch_build_module()
        monkeypatch.setattr(hb.sys, "platform", "linux")
        assert hb.build_windows_launcher(tmp_path) is None

    def test_build_windows_launcher_incremental_skip_and_missing_csc(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        hb = _load_hatch_build_module()
        cs_path = tmp_path / "launcher" / "MeetingAssistant.cs"
        icon_path = tmp_path / "src" / "meeting_assistant" / "assets" / "app-icon.ico"
        exe_path = tmp_path / "MeetingAssistant.exe"
        cs_path.parent.mkdir(parents=True, exist_ok=True)
        icon_path.parent.mkdir(parents=True, exist_ok=True)
        cs_path.write_text("// stub", encoding="utf-8")
        icon_path.write_bytes(b"ico")
        exe_path.write_bytes(b"exe")

        # 使目标 exe 的 mtime 不早于源码与图标 -> 跳过重编
        now_ns = time.time_ns()
        os.utime(cs_path, ns=(now_ns - 2_000_000_000, now_ns - 2_000_000_000))
        os.utime(icon_path, ns=(now_ns - 1_000_000_000, now_ns - 1_000_000_000))
        os.utime(exe_path, ns=(now_ns, now_ns))

        def _unexpected_run(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("增量未变更时不应调用 subprocess.run")

        monkeypatch.setattr(hb.subprocess, "run", _unexpected_run)
        assert hb.build_windows_launcher(tmp_path) == exe_path

        # 缺少 csc.exe 时打印中文提示并优雅返回 None 不抛异常
        monkeypatch.setattr(hb, "_find_csc_exe", lambda: None)
        assert hb.build_windows_launcher(tmp_path, force=True) is None
        assert "csc.exe" in capsys.readouterr().err

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows 原生启动器实机编译验证")
    def test_build_windows_launcher_compiles_real_exe_in_tmp_path(self, tmp_path: Path) -> None:
        hb = _load_hatch_build_module()
        project_root = Path(__file__).resolve().parent.parent
        dst_cs = tmp_path / "launcher" / "MeetingAssistant.cs"
        dst_ico = tmp_path / "src" / "meeting_assistant" / "assets" / "app-icon.ico"
        dst_cs.parent.mkdir(parents=True, exist_ok=True)
        dst_ico.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project_root / "launcher" / "MeetingAssistant.cs", dst_cs)
        shutil.copyfile(
            project_root / "src" / "meeting_assistant" / "assets" / "app-icon.ico",
            dst_ico,
        )

        out_exe = hb.build_windows_launcher(tmp_path)
        assert out_exe == tmp_path / "MeetingAssistant.exe"
        assert out_exe.is_file()
        assert out_exe.stat().st_size > 4096

    def test_single_instance_mutex_blocks_second_instance_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        unique_mutex = f"Local\\MeetingAssistantTrayMutexTest_{id(self)}"
        unique_event = f"Local\\MeetingAssistantTrayShowEventTest_{id(self)}"
        monkeypatch.setattr(tray_mod, "TRAY_MUTEX_NAME", unique_mutex)
        monkeypatch.setattr(tray_mod, "TRAY_SHOW_EVENT_NAME", unique_event)

        app1 = MeetingTrayApp(AppConfig())
        app2 = MeetingTrayApp(AppConfig())
        dialog_calls: list[str] = []
        ui_built = False

        def _fake_dialog() -> None:
            dialog_calls.append("shown")

        def _fail_if_ui_built() -> None:
            nonlocal ui_built
            ui_built = True

        monkeypatch.setattr(app2, "_show_already_running_dialog", _fake_dialog)
        monkeypatch.setattr(app2, "_build_overlay_ui", _fail_if_ui_built)

        try:
            assert app1._acquire_single_instance_mutex() is True
            assert app1._mutex_handle is not None
            assert app2.run() == 0
            assert dialog_calls == ["shown"]
            assert ui_built is False
            assert app2._mutex_handle is None
        finally:
            app1._release_single_instance_mutex()

        assert app1._mutex_handle is None
        # 释放后可重新获取
        try:
            assert app2._acquire_single_instance_mutex() is True
            assert app2._mutex_handle is not None
        finally:
            app2._release_single_instance_mutex()

    def test_single_instance_event_wakes_existing_overlay_without_dialog(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        unique_mutex = f"Local\\MeetingAssistantTrayMutexWake_{id(self)}"
        unique_event = f"Local\\MeetingAssistantTrayShowEventWake_{id(self)}"
        monkeypatch.setattr(tray_mod, "TRAY_MUTEX_NAME", unique_mutex)
        monkeypatch.setattr(tray_mod, "TRAY_SHOW_EVENT_NAME", unique_event)

        app1 = MeetingTrayApp(AppConfig())
        app2 = MeetingTrayApp(AppConfig())
        dialog_calls: list[str] = []
        monkeypatch.setattr(app2, "_show_already_running_dialog", lambda: dialog_calls.append("shown"))

        try:
            assert app1._acquire_single_instance_mutex() is True
            app1._start_show_event_listener()
            assert app2.run() == 0
            assert dialog_calls == []
            event_name, _payload = app1._events.get(timeout=2.0)
            assert event_name == "show_overlay"
        finally:
            app1._stop_show_event_listener()
            app1._release_single_instance_mutex()

    def test_persistent_idle_overlay_hide_show_and_transient_return(
        self, use_shared_tk: tk.Tk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        fake_clock = _FakeClockSource(1000.0)
        monkeypatch.setattr(tray_mod.time, "monotonic", fake_clock)
        affinity_calls: list[bool] = []

        def _fake_apply_affinity(_root: Any, enabled: bool) -> bool:
            affinity_calls.append(enabled)
            return bool(enabled)

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", _fake_apply_affinity)

        app = MeetingTrayApp(AppConfig())
        try:
            app._build_overlay_ui()
            assert app._root is not None
            assert app._text_label is not None

            # 启动即默认常驻可见待机态，不会自动隐藏
            app._set_state("idle")
            assert app._overlay_hidden is False
            assert app._root.state() != "withdrawn"
            assert app._text_label.cget("text") == "待机"
            assert app._exclude_from_capture_applied is True
            assert len(affinity_calls) == 1

            fake_clock.advance(10.0)
            app._poll_loop()
            assert app._root.state() != "withdrawn"
            # 正常轮询渲染不重复调用 Win32 API
            assert len(affinity_calls) == 1

            # 完成瞬态 3 秒后回到可见待机态
            app._set_state("done", message="已推送纪要助手", transient_sec=3.0)
            assert app._text_label.cget("text") == "已推送纪要助手"
            fake_clock.advance(3.1)
            app._poll_loop()
            assert app._state == "idle"
            assert app._root.state() != "withdrawn"
            assert app._text_label.cget("text") == "待机"

            # 主动隐藏到托盘后复位隐身标记，且瞬态到期也不应强行弹出
            app._handle_event("hide_overlay", None)
            assert app._overlay_hidden is True
            assert app._exclude_from_capture_applied is False
            assert app._root.state() == "withdrawn"

            app._set_state("done", message="已推送纪要助手", transient_sec=3.0)
            assert app._root.state() == "withdrawn"
            fake_clock.advance(3.1)
            app._poll_loop()
            assert app._state == "idle"
            assert app._root.state() == "withdrawn"

            # 收到 show_overlay 唤醒后立即恢复可见，并补设一次 WDA_EXCLUDEFROMCAPTURE
            app._handle_event("show_overlay", None)
            assert app._overlay_hidden is False
            assert app._root.state() != "withdrawn"
            assert app._exclude_from_capture_applied is True
            assert len(affinity_calls) == 2
        finally:
            app._shutdown()

    def test_overlay_exclude_from_capture_config_default_and_override(self, tmp_path: Path) -> None:
        assert CaptureConfig().overlay_exclude_from_capture is True

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("[capture]\noverlay_exclude_from_capture = false\n", encoding="utf-8")
        loaded = load_config(cfg_file)
        assert loaded.capture.overlay_exclude_from_capture is False
        assert resolve_ui_state_path(loaded) == tmp_path / ".ui_state.json"

    def test_ui_position_persistence_and_virtual_screen_clamping(self, tmp_path: Path) -> None:
        state_file = tmp_path / ".ui_state.json"
        assert load_ui_position(state_file) is None

        # 正常保存与读取
        assert save_ui_position(state_file, 1280, 64) is True
        assert load_ui_position(state_file) == (1280, 64)

        # 损坏 JSON / 非法类型容错
        state_file.write_text("{broken json", encoding="utf-8")
        assert load_ui_position(state_file) is None

        state_file.write_text('{"x": true, "y": 100}', encoding="utf-8")
        assert load_ui_position(state_file) is None

        state_file.write_text('["not", "dict"]', encoding="utf-8")
        assert load_ui_position(state_file) is None

        # 单屏正常坐标与边界钳位
        single_bounds = (0, 0, 1920, 1080)
        assert clamp_position_to_virtual_screen(500, 120, 300, 40, single_bounds) == (500, 120)
        # 右边缘轻微越界（可见宽度 120 >= 60），回拉至完整可见
        assert clamp_position_to_virtual_screen(1800, 120, 300, 40, single_bounds) == (1620, 120)
        # 顶部轻微越界（可见高度 30 >= 24），钳位至顶部 y=0
        assert clamp_position_to_virtual_screen(500, -10, 300, 40, single_bounds) == (500, 0)
        # 完全落出屏幕外 -> 返回 None 回退默认右上角
        assert clamp_position_to_virtual_screen(2400, 100, 300, 40, single_bounds) is None
        assert clamp_position_to_virtual_screen(-400, 100, 300, 40, single_bounds) is None
        assert clamp_position_to_virtual_screen(500, -30, 300, 40, single_bounds) is None

        # 多屏（副屏在左侧负坐标区）有效保留，拔掉副屏后返回 None
        dual_bounds = (-1920, 0, 3840, 1080)
        assert clamp_position_to_virtual_screen(-600, 200, 300, 40, dual_bounds) == (-600, 200)
        assert clamp_position_to_virtual_screen(-600, 200, 300, 40, single_bounds) is None

    def test_ui_state_merge_persistence_and_legacy_compat(self, tmp_path: Path) -> None:
        state_file = tmp_path / ".ui_state.json"

        # 兼容旧格式：仅有坐标 x/y
        state_file.write_text('{"x": 1400, "y": 48}\n', encoding="utf-8")
        assert load_ui_position(state_file) == (1400, 48)
        assert load_ui_state(state_file) == {"x": 1400, "y": 48}

        # 保存 capture_target 不丢已有坐标
        uid = r"\\?\DISPLAY#HKC2473#2"
        assert save_ui_state(state_file, capture_target=uid) is True
        assert load_ui_state(state_file) == {"x": 1400, "y": 48, "capture_target": uid}
        assert load_ui_position(state_file) == (1400, 48)

        # 保存新坐标不丢已有 capture_target
        assert save_ui_position(state_file, 1520, 80) is True
        assert load_ui_state(state_file) == {"x": 1520, "y": 80, "capture_target": uid}

        # 默认配置值与 config.toml 覆写
        assert CaptureConfig().capture_target == "auto"
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[capture]\ncapture_target = "index:2"\n', encoding="utf-8")
        assert load_config(cfg_file).capture.capture_target == "index:2"

    def test_stop_confirm_state_machine(
        self, use_shared_tk: tk.Tk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        fake_clock = _FakeClockSource(2000.0)
        monkeypatch.setattr(tray_mod.time, "monotonic", fake_clock)

        class _FakeSession:
            elapsed_sec = 12.0
            frame_count = 3
            mark_count = 0

            def mark(self) -> Any:
                self.mark_count += 1
                return type("M", (), {"offset_sec": 12.0, "file": "00-12_MARK.webp"})()

            def pause(self) -> None:
                pass

            def resume(self) -> None:
                pass

        app = MeetingTrayApp(AppConfig())
        stop_calls: list[str] = []
        monkeypatch.setattr(app, "_stop_recording_async", lambda: stop_calls.append("stopped"))

        try:
            app._build_overlay_ui()
            app._session = _FakeSession()  # type: ignore[assignment]
            app._set_state("recording")
            assert app._btn_stop is not None
            assert app._btn_stop.cget("text") == "■ 结束"

            # 1) 首次点击进入 3 秒确认态，不触发停录
            app._handle_event("request_stop_confirm", None)
            assert stop_calls == []
            assert app._stop_confirm_until == pytest.approx(2000.0 + STOP_CONFIRM_TIMEOUT_SEC)
            assert app._btn_stop.cget("text") == "确认结束?"

            # 2) 超时后自动复原
            fake_clock.advance(STOP_CONFIRM_TIMEOUT_SEC + 0.1)
            app._poll_loop()
            assert stop_calls == []
            assert app._stop_confirm_until == 0.0
            assert app._btn_stop.cget("text") == "■ 结束"

            # 3) 确认期间点击打标取消确认态
            app._handle_event("request_stop_confirm", None)
            assert app._btn_stop.cget("text") == "确认结束?"
            app._handle_event("mark", None)
            assert stop_calls == []
            assert app._stop_confirm_until == 0.0
            assert app._btn_stop.cget("text") == "■ 结束"

            # 4) 确认期间点击暂停也取消确认态；暂停态下再次超时同样自动复原
            app._handle_event("request_stop_confirm", None)
            assert app._btn_stop.cget("text") == "确认结束?"
            app._handle_event("toggle_pause", None)
            assert app._state == "paused"
            assert app._stop_confirm_until == 0.0
            assert app._btn_stop.cget("text") == "■ 结束"

            app._handle_event("request_stop_confirm", None)
            assert app._btn_stop.cget("text") == "确认结束?"
            fake_clock.advance(STOP_CONFIRM_TIMEOUT_SEC + 0.1)
            app._poll_loop()
            assert app._stop_confirm_until == 0.0
            assert app._btn_stop.cget("text") == "■ 结束"

            # 5) 3 秒内二次点击立即触发停录
            app._handle_event("request_stop_confirm", None)
            fake_clock.advance(1.0)
            app._handle_event("request_stop_confirm", None)
            assert stop_calls == ["stopped"]
            assert app._stop_confirm_until == 0.0
        finally:
            app._session = None
            app._shutdown()

    def test_expand_panel_title_entry_and_zero_delay_start(
        self, use_shared_tk: tk.Tk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = MeetingTrayApp(AppConfig())
        started_titles: list[str] = []
        monkeypatch.setattr(app, "_start_recording_now", lambda title="": started_titles.append(title))

        try:
            app._build_overlay_ui()
            assert app._title_entry is not None
            assert app._panel_mapped is False

            # 默认占位提示应返回空字符串，零延迟开录传 ""
            assert app._title_entry.get() == TITLE_PLACEHOLDER
            assert app.get_effective_title() == ""
            app._handle_event("start_recording", None)
            assert started_titles == [""]

            # 展开面板并输入真实主题
            app._handle_event("toggle_expand", None)
            assert app._expanded is True
            assert app._panel_mapped is True

            app._on_title_focus_in(None)  # type: ignore[arg-type]
            assert app._title_entry.get() == ""
            assert app.get_effective_title() == ""

            app._title_entry.insert(0, "  架构评审会  ")
            assert app.get_effective_title() == "架构评审会"

            # 按热键 toggle_record 也直接零延迟传给 _start_recording_now
            app._handle_event("toggle_record", None)
            assert started_titles == ["", "架构评审会"]

            # 模拟开录锁定与回到待机后自动清空复原
            app._reset_title_on_idle = True
            app._lock_title_entry("架构评审会")
            assert str(app._title_entry.cget("state")) == "disabled"
            assert app.get_effective_title() == ""

            app._set_state("idle")
            assert str(app._title_entry.cget("state")) == "normal"
            assert app._title_entry.get() == TITLE_PLACEHOLDER
            assert app.get_effective_title() == ""
        finally:
            app._shutdown()

    def test_expand_panel_monitor_selection_hot_switch_flash_and_refresh(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        left_mon = MonitorInfo(
            index=1,
            unique_id=r"\\?\DISPLAY#AOC2702#1",
            brand="AOC2702",
            left=-1920,
            top=0,
            width=1920,
            height=1080,
            is_primary=False,
            position_hint="左",
            short_label="屏1·左(AOC)",
        )
        right_mon = MonitorInfo(
            index=2,
            unique_id=r"\\?\DISPLAY#HKC2473#2",
            brand="HKC2473",
            left=0,
            top=0,
            width=1920,
            height=1080,
            is_primary=True,
            position_hint="右",
            short_label="屏2·右主(HKC)",
        )
        available_monitors = [left_mon, right_mon]

        excluded_windows: list[Any] = []

        def _fake_exclude(win: Any, enabled: bool) -> bool:
            if enabled:
                excluded_windows.append(win)
            return bool(enabled)

        monkeypatch.setattr(tray_mod, "list_monitors", lambda: list(available_monitors))
        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", _fake_exclude)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("[capture]\ncapture_target = 'auto'\n", encoding="utf-8")
        cfg = load_config(cfg_file)
        state_file = resolve_ui_state_path(cfg)
        save_ui_position(state_file, 1100, 50)

        class _FakeHotSwitchSession:
            elapsed_sec = 5.0
            frame_count = 1
            mark_count = 0

            def __init__(self) -> None:
                self.targets: list[str] = []

            def set_capture_target(self, target: str) -> str:
                self.targets.append(target)
                return target

        app = MeetingTrayApp(cfg)
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert set(app._capture_buttons.keys()) == {"auto", left_mon.unique_id, right_mon.unique_id}
            assert app._capture_buttons["auto"].cget("bg") == "#2563EB"
            assert app._capture_buttons[left_mon.unique_id].cget("bg") == "#27272A"

            # 1) 待机态点击切换至左侧副屏 -> 写盘持久化（不丢坐标）+ 高亮切换 + 闪框 5 窗全部隐身
            excluded_windows.clear()
            app._handle_event("select_capture_target", left_mon.unique_id)
            assert app._capture_target == left_mon.unique_id
            assert app._capture_buttons[left_mon.unique_id].cget("bg") == "#2563EB"
            assert app._capture_buttons["auto"].cget("bg") == "#27272A"
            assert load_ui_state(state_file) == {
                "x": 1100,
                "y": 50,
                "capture_target": left_mon.unique_id,
            }
            assert app._highlight_overlay is not None
            assert app._highlight_overlay.active is True
            assert app._highlight_overlay.excluded_count == 5
            assert len(excluded_windows) == 5

            # 2) 录制中途热切换至右侧主屏 -> 立即通知会话 + 替换旧闪框（仍为 5 窗隐身）
            fake_session = _FakeHotSwitchSession()
            app._session = fake_session  # type: ignore[assignment]
            app._state = "recording"
            excluded_windows.clear()
            app._handle_event("select_capture_target", right_mon.unique_id)
            assert fake_session.targets == [right_mon.unique_id]
            assert app._capture_buttons[right_mon.unique_id].cget("bg") == "#2563EB"
            assert app._highlight_overlay.active is True
            assert len(excluded_windows) == 5

            # 3) 模拟拔掉右侧屏幕后点击刷新按钮 -> 列表更新，且 UI 高亮安全回退至 "auto"
            available_monitors[:] = [left_mon]
            app._handle_event("refresh_monitors", None)
            assert set(app._capture_buttons.keys()) == {"auto", left_mon.unique_id}
            assert app._capture_buttons["auto"].cget("bg") == "#2563EB"
            assert app._capture_buttons[left_mon.unique_id].cget("bg") == "#27272A"
        finally:
            app._session = None
            app._shutdown()
            assert app._highlight_overlay is None


class TestTwoPhaseAudioAndBackgroundQueue:
    def test_dual_track_stop_streams_and_finalize_contract(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.audio_capture as ac

        fake_now = _FakeClockSource(500.0)
        clock = SessionClock(time_fn=fake_now)
        fake_ffmpeg = tmp_path / "ffmpeg.exe"
        fake_ffmpeg.write_bytes(b"")

        transcode_calls: list[tuple[str, str, bool]] = []

        def _fake_transcode(
            wav_path: Path,
            opus_path: Path,
            ffmpeg_path: Path,
            *,
            remove_wav_on_success: bool = True,
        ) -> Path:
            assert wav_path.is_file()
            assert ffmpeg_path == fake_ffmpeg
            transcode_calls.append((wav_path.name, opus_path.name, remove_wav_on_success))
            opus_path.write_bytes(b"OggS-test")
            if remove_wav_on_success:
                wav_path.unlink(missing_ok=True)
            return opus_path

        monkeypatch.setattr(ac, "transcode_wav_to_opus", _fake_transcode)

        class _FakeStream:
            def __init__(self) -> None:
                self.active = True
                self.stopped = False
                self.closed = False

            def is_active(self) -> bool:
                return self.active

            def stop_stream(self) -> None:
                self.active = False
                self.stopped = True

            def close(self) -> None:
                self.closed = True

        class _FakePyAudio:
            def __init__(self) -> None:
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True

        def _make_running_recorder(out_dir: Path) -> tuple[DualTrackAudioRecorder, _FakePyAudio, _FakeStream, _FakeStream]:
            rec = DualTrackAudioRecorder(
                out_dir,
                ffmpeg_path=fake_ffmpeg,
                audio_mode="dual_track",
                clock=SessionClock(time_fn=fake_now),
            )
            rec.clock.start()
            rec._running = True
            rec._remote_device_name = "Speakers (Loopback)"
            rec._mic_device_name = "Headset Mic"
            pa = _FakePyAudio()
            remote_stream = _FakeStream()
            mic_stream = _FakeStream()
            rec._pa = pa
            rec._remote_stream = remote_stream
            rec._mic_stream = mic_stream
            rec._remote_writer = DriftCompensatedTrackWriter(
                rec._remote_wav_path, sample_rate=16000, channels=2
            )
            rec._mic_writer = DriftCompensatedTrackWriter(
                rec._mic_wav_path, sample_rate=16000, channels=1
            )
            fake_now.advance(1.2)
            return rec, pa, remote_stream, mic_stream

        # 1) 两阶段拆分：stop_streams() 立即释放硬件并关闭 WAV，但不执行 ffmpeg；finalize_stopped_audio() 才压码删 WAV
        dir_split = tmp_path / "split"
        rec_split, pa_split, r_stream, m_stream = _make_running_recorder(dir_split)
        stopped = rec_split.stop_streams()

        assert isinstance(stopped, StoppedAudioTracks)
        assert pa_split.terminated is True
        assert r_stream.stopped is True and r_stream.closed is True
        assert m_stream.stopped is True and m_stream.closed is True
        assert transcode_calls == []
        assert stopped.remote_wav_path.is_file()
        assert stopped.mic_wav_path is not None and stopped.mic_wav_path.is_file()
        assert stopped.duration_sec == pytest.approx(1.2, abs=0.01)

        split_result = finalize_stopped_audio(stopped)
        assert len(transcode_calls) == 2
        assert not stopped.remote_wav_path.exists()
        assert not stopped.mic_wav_path.exists()
        assert (dir_split / "audio_remote.opus").is_file()
        assert (dir_split / "audio_mic.opus").is_file()

        # 2) 原有 stop() 与两阶段拆分产出字段完全一致
        transcode_calls.clear()
        dir_legacy = tmp_path / "legacy"
        rec_legacy, pa_legacy, _, _ = _make_running_recorder(dir_legacy)
        legacy_result = rec_legacy.stop()
        assert pa_legacy.terminated is True
        assert legacy_result == split_result

    def test_consecutive_two_meetings_decoupled_fifo_queue(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        fake_clock = _FakeClockSource(3000.0)
        monkeypatch.setattr(tray_mod.time, "monotonic", fake_clock)
        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(
                audio_mode="dual_track",
                frame_sample_interval_sec=5.0,
                frame_min_gap_sec=0.5,
                frame_stabilize_sec=0.1,
            ),
            transcribe=TranscribeConfig(
                live_transcribe_enabled=False,
                max_concurrent_meetings=1,
            ),
            orca=OrcaConfig(auto_trigger=False),
        )

        # 使用轻量 mock 录制会话工厂，复用真实 LiveRecordingSession.stop_capture() 逻辑
        real_session_cls = LiveRecordingSession

        def _session_factory(
            config: AppConfig,
            *,
            audio_mode: Any = None,
            capture_target: str | None = None,
            on_live_progress: Any = None,
        ) -> LiveRecordingSession:
            return real_session_cls(
                config,
                audio_mode=audio_mode,
                capture_target=capture_target,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
                on_live_progress=on_live_progress,
            )

        monkeypatch.setattr(tray_mod, "LiveRecordingSession", _session_factory)

        first_entered = threading.Event()
        release_first = threading.Event()
        second_entered = threading.Event()
        release_second = threading.Event()
        processed_order: list[str] = []

        def _fake_process_pending(
            pending: PendingFinalization,
            *,
            auto_transcribe: bool = True,
            auto_trigger: bool = True,
            on_stage: Any = None,
        ) -> Path:
            title = pending.meta.title
            if on_stage is not None:
                on_stage("encoding")
                on_stage("transcribing")
            if title == "会议一":
                first_entered.set()
                assert release_first.wait(timeout=5.0)
            elif title == "会议二":
                second_entered.set()
                assert release_second.wait(timeout=5.0)
            if on_stage is not None:
                on_stage("triggering")
            processed_order.append(title)
            return pending.bundle.root

        monkeypatch.setattr(tray_mod, "process_pending_recording", _fake_process_pending)

        def _drain_events(app: MeetingTrayApp) -> None:
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)

        app = MeetingTrayApp(cfg)
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert app._text_label is not None
            assert app._bg_status_label is not None
            assert app._btn_start is not None
            assert app._bg_status_label.cget("text") == "空闲"

            # 1) 开录第 1 场 -> 停录 -> 前台瞬间回到 idle，后台卡在第 1 场转写
            app._start_recording_now("会议一")
            assert app._state == "recording"
            app._handle_event("stop_recording", None)
            assert app._state == "idle"
            assert app._session is None
            assert app._btn_start in app._last_visible_buttons
            assert first_entered.wait(timeout=3.0)
            _drain_events(app)
            assert app._text_label.cget("text") == "待机 · 后台1"
            assert "会议一" in app._bg_status_label.cget("text")
            assert "转写中..." in app._bg_status_label.cget("text")

            # 2) 不等待第 1 场完成，立即开录第 2 场、打标、再停录
            app._start_recording_now("会议二")
            assert app._state == "recording"
            assert "后台1" in app._text_label.cget("text")
            app._handle_event("mark", None)
            assert app._session is not None and app._session.mark_count == 1
            assert "已打标" in app._text_label.cget("text")
            assert "后台1" in app._text_label.cget("text")

            app._handle_event("stop_recording", None)
            assert app._state == "idle"
            assert app._text_label.cget("text") == "待机 · 并发2"
            assert "并发(2)：" in app._bg_status_label.cget("text")

            # 3) 放行第 1 场，验证 max_concurrent_meetings=1 时第 2 场随后才进入后台处理
            release_first.set()
            assert second_entered.wait(timeout=3.0)
            _drain_events(app)
            assert processed_order == ["会议一"]
            assert app._text_label.cget("text") == "待机 · 后台1"
            assert "会议二" in app._bg_status_label.cget("text")

            # 4) 放行第 2 场，后台池全部完成
            release_second.set()
            assert app._wait_bg_jobs(timeout=5.0)
            _drain_events(app)

            assert processed_order == ["会议一", "会议二"]
            assert app._state == "idle"
            assert app._text_label.cget("text") == "已生成纪要"
            assert app._btn_start in app._last_visible_buttons
            assert app._bg_status_label.cget("text") == "✓ 会议二 已生成纪要"

            # 5) 3 秒瞬态提示到期后紧凑条恢复“待机”
            fake_clock.advance(3.1)
            app._poll_loop()
            assert app._text_label.cget("text") == "待机"
        finally:
            release_first.set()
            release_second.set()
            app._shutdown()

    def test_multi_meeting_concurrent_pool_breaks_head_of_line_blocking(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        fake_clock = _FakeClockSource(3500.0)
        monkeypatch.setattr(tray_mod.time, "monotonic", fake_clock)
        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(
                live_transcribe_enabled=False,
                max_concurrent_meetings=3,
            ),
            orca=OrcaConfig(auto_trigger=False),
        )
        real_session_cls = LiveRecordingSession

        def _session_factory(
            config: AppConfig,
            *,
            audio_mode: Any = None,
            capture_target: str | None = None,
            on_live_progress: Any = None,
        ) -> LiveRecordingSession:
            return real_session_cls(
                config,
                audio_mode=audio_mode,
                capture_target=capture_target,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
                on_live_progress=on_live_progress,
            )

        monkeypatch.setattr(tray_mod, "LiveRecordingSession", _session_factory)

        a_entered = threading.Event()
        release_a = threading.Event()
        b_entered = threading.Event()
        release_b = threading.Event()
        b_finished = threading.Event()
        completed_order: list[str] = []

        def _concurrent_process(
            pending: PendingFinalization,
            *,
            auto_transcribe: bool = True,
            auto_trigger: bool = True,
            on_stage: Any = None,
        ) -> Path:
            title = pending.meta.title
            if title == "慢会议A":
                if on_stage is not None:
                    on_stage("transcribing")
                a_entered.set()
                assert release_a.wait(timeout=5.0)
            elif title == "快会议B":
                if on_stage is not None:
                    on_stage("encoding")
                b_entered.set()
                assert release_b.wait(timeout=5.0)
            completed_order.append(title)
            if title == "快会议B":
                b_finished.set()
            return pending.bundle.root

        monkeypatch.setattr(tray_mod, "process_pending_recording", _concurrent_process)

        def _drain_events(app: MeetingTrayApp) -> None:
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)

        app = MeetingTrayApp(cfg)
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert app._text_label is not None
            assert app._bg_status_label is not None

            # 1) 慢会议 A 先停录入池并被卡住
            app._start_recording_now("慢会议A")
            app._handle_event("stop_recording", None)
            assert a_entered.wait(timeout=3.0)

            # 2) 快会议 B 后停录入池，立即与 A 并行进入后台池
            app._start_recording_now("快会议B")
            app._handle_event("stop_recording", None)
            assert b_entered.wait(timeout=3.0)
            _drain_events(app)

            assert app._text_label.cget("text") == "待机 · 并发2"
            bg_row = app._bg_status_label.cget("text")
            assert bg_row.startswith("并发(2)：")
            assert "慢会议A(转写)" in bg_row
            assert "快会议B(压码)" in bg_row

            # 3) 在 A 仍未放行时只放行 B -> B 率先完成，彻底打破队头阻塞
            release_b.set()
            assert b_finished.wait(timeout=3.0)
            deadline = time.monotonic() + 3.0
            while len(app._bg_active_jobs) != 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            _drain_events(app)

            assert completed_order == ["快会议B"]
            assert app._text_label.cget("text") == "待机 · 后台1"
            assert "慢会议A" in app._bg_status_label.cget("text")

            # 4) 放行 A -> 两场均完成
            release_a.set()
            assert app._wait_bg_jobs(timeout=5.0)
            _drain_events(app)

            assert completed_order == ["快会议B", "慢会议A"]
            assert app._text_label.cget("text") == "已生成纪要"
            assert app._bg_status_label.cget("text") == "✓ 慢会议A 已生成纪要"
        finally:
            release_a.set()
            release_b.set()
            app._shutdown()

    def test_live_preparse_badges_and_panel_rendering(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        class _FakeLiveSession:
            elapsed_sec = 490.0
            frame_count = 6
            mark_count = 1
            live_completed_chunks = 0
            live_inflight_chunks = 0
            live_failed_chunks = 0

        app = MeetingTrayApp(AppConfig(paths=PathsConfig(records_root=tmp_path)))
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert app._text_label is not None
            assert app._bg_status_label is not None

            fake_sess = _FakeLiveSession()
            app._session = fake_sess  # type: ignore[assignment]
            app._set_state("recording")

            # 1) 刚开录未满首片且无其他后台会 -> 保持纯净 REC MM:SS
            assert app._text_label.cget("text") == "REC 08:10"
            assert app._bg_status_label.cget("text") == "空闲"

            # 2) 首片解析中
            app._handle_event("live_progress", (0, 1, 0))
            assert app._text_label.cget("text") == "REC 08:10 · 解析中"
            assert app._bg_status_label.cget("text") == "实时解析中..."

            # 3) 实时已解 2 片（无其他后台会）
            app._handle_event("live_progress", (2, 0, 0))
            assert app._text_label.cget("text") == "REC 08:10 · 已解2片"
            assert app._bg_status_label.cget("text") == "实时已解2片"

            # 4) 同时后台有 2 场并发收尾 -> 紧凑条精简为 已解2 · 并发2，展开面板合并展示
            with app._bg_jobs_lock:
                app._bg_active_jobs[1] = tray_mod.BackgroundJob(
                    job_id=1,
                    meeting_id="2026-01-15_10-00-00",
                    label="10-00",
                    bundle_dir=tmp_path / "2026-01-15_10-00-00",
                    stage="transcribing",
                )
                app._bg_active_jobs[2] = tray_mod.BackgroundJob(
                    job_id=2,
                    meeting_id="2026-01-15_11-30-00",
                    label="11-30",
                    bundle_dir=tmp_path / "2026-01-15_11-30-00",
                    stage="encoding",
                )

            app._handle_event("live_progress", (2, 0, 0))
            assert app._text_label.cget("text") == "REC 08:10 · 已解2 · 并发2"
            assert (
                app._bg_status_label.cget("text")
                == "实时已解2片 | 并发(2)：10-00(转写), 11-30(压码)"
            )

            # 5) 暂停态沿用相同角标逻辑
            app._set_state("paused")
            assert app._text_label.cget("text") == "08:10 · 已解2 · 并发2"
        finally:
            app._session = None
            app._shutdown()

    def test_stale_live_progress_token_ignored_across_sessions(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(live_transcribe_enabled=False),
            orca=OrcaConfig(auto_trigger=False),
        )
        real_session_cls = LiveRecordingSession
        captured_callbacks: list[Any] = []

        def _session_factory(
            config: AppConfig,
            *,
            audio_mode: Any = None,
            capture_target: str | None = None,
            on_live_progress: Any = None,
        ) -> LiveRecordingSession:
            captured_callbacks.append(on_live_progress)
            return real_session_cls(
                config,
                audio_mode=audio_mode,
                capture_target=capture_target,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
                on_live_progress=on_live_progress,
            )

        monkeypatch.setattr(tray_mod, "LiveRecordingSession", _session_factory)
        monkeypatch.setattr(
            tray_mod,
            "process_pending_recording",
            lambda pending, **kwargs: pending.bundle.root,
        )

        def _drain_events(app: MeetingTrayApp) -> None:
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)

        app = MeetingTrayApp(cfg)
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert app._text_label is not None
            assert app._bg_status_label is not None

            # 1) 开录会议 A（token=1）并立即停录
            app._start_recording_now("会议A")
            assert app._active_session_token == 1
            assert len(captured_callbacks) == 1
            cb_a = captured_callbacks[0]
            app._handle_event("stop_recording", None)
            assert app._wait_bg_jobs(timeout=5.0)
            _drain_events(app)
            assert app._active_session_token == 0
            assert app._live_progress == (0, 0, 0)

            # 2) 紧接着开录会议 B（token=2，刚开录各项实时计数为 0）
            app._start_recording_now("会议B")
            assert app._active_session_token == 2
            assert len(captured_callbacks) == 2
            cb_b = captured_callbacks[1]
            assert app._live_progress == (0, 0, 0)

            # 3) 模拟会议 A 滞后投递的 live_progress 事件到达 -> 必须按旧 token 丢弃，不污染会议 B
            cb_a(3, 0, 0)
            _drain_events(app)
            assert app._live_progress == (0, 0, 0)
            assert "已解" not in app._text_label.cget("text")
            assert "实时已解3片" not in app._bg_status_label.cget("text")

            # 4) 会议 B 自身回调（token=2）正常生效
            cb_b(1, 0, 0)
            _drain_events(app)
            assert app._live_progress == (1, 0, 0)
            assert "已解1片" in app._text_label.cget("text")
            assert app._bg_status_label.cget("text") == "实时已解1片"

            # 5) 停录回到待机后，滞后 4 元组与 3 元组事件均被丢弃
            app._handle_event("stop_recording", None)
            assert app._wait_bg_jobs(timeout=5.0)
            _drain_events(app)
            assert app._state == "idle"
            assert app._active_session_token == 0
            cb_b(2, 0, 0)
            app._handle_event("live_progress", (2, 0, 0))
            _drain_events(app)
            assert app._live_progress == (0, 0, 0)
        finally:
            app._shutdown()

    def test_background_failure_does_not_block_new_recording(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        fake_clock = _FakeClockSource(4000.0)
        monkeypatch.setattr(tray_mod.time, "monotonic", fake_clock)
        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        cfg = AppConfig(
            paths=PathsConfig(records_root=tmp_path),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(live_transcribe_enabled=False),
            orca=OrcaConfig(auto_trigger=False),
        )
        real_session_cls = LiveRecordingSession

        def _session_factory(
            config: AppConfig,
            *,
            audio_mode: Any = None,
            capture_target: str | None = None,
            on_live_progress: Any = None,
        ) -> LiveRecordingSession:
            return real_session_cls(
                config,
                audio_mode=audio_mode,
                capture_target=capture_target,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
                on_live_progress=on_live_progress,
            )

        monkeypatch.setattr(tray_mod, "LiveRecordingSession", _session_factory)

        def _failing_process(
            pending: PendingFinalization,
            *,
            auto_transcribe: bool = True,
            auto_trigger: bool = True,
            on_stage: Any = None,
        ) -> Path:
            if pending.meta.title == "故障会议":
                raise RuntimeError("Gemini API timeout")
            return pending.bundle.root

        monkeypatch.setattr(tray_mod, "process_pending_recording", _failing_process)

        app = MeetingTrayApp(cfg)
        try:
            app._build_overlay_ui()
            app._handle_event("toggle_expand", None)
            assert app._text_label is not None
            assert app._bg_status_label is not None
            assert app._btn_start is not None

            # 第 1 场后台抛错
            app._start_recording_now("故障会议")
            app._handle_event("stop_recording", None)
            assert app._wait_bg_jobs(timeout=5.0)
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)

            assert app._state == "idle"
            assert app._text_label.cget("text") == "后台转写失败"
            assert app._bg_status_label.cget("text") == "✕ 故障会议 转写失败"
            assert app._btn_start in app._last_visible_buttons

            # 即使处于失败提示期，仍可直接点击开始录制第 2 场
            app._handle_event("start_recording", None)
            assert app._state == "recording"
            assert app._session is not None
            app._handle_event("stop_recording", None)
            assert app._wait_bg_jobs(timeout=5.0)
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)
            assert app._state == "idle"
            assert app._text_label.cget("text") == "已生成纪要"
        finally:
            app._shutdown()

    def test_tray_minutes_delivery_stage_and_completion_labels(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))
        real_session_cls = LiveRecordingSession

        def _session_factory(
            config: AppConfig,
            *,
            audio_mode: Any = None,
            capture_target: str | None = None,
            on_live_progress: Any = None,
        ) -> LiveRecordingSession:
            return real_session_cls(
                config,
                audio_mode=audio_mode,
                capture_target=capture_target,
                capturer=_DummyCapturer(),  # type: ignore[arg-type]
                audio_recorder_factory=_DummyAudioRecorder,  # type: ignore[arg-type]
                live_transcribe_enabled=False,
                on_live_progress=on_live_progress,
            )

        monkeypatch.setattr(tray_mod, "LiveRecordingSession", _session_factory)

        def _drain_events(app: MeetingTrayApp) -> None:
            while not app._events.empty():
                ev, pl = app._events.get_nowait()
                app._handle_event(ev, pl)

        # 1) 本地模式：展示「写纪要中...」/ 并发「(纪要)」及完成文案「✓ ... 已生成纪要」/「已生成纪要」
        entering_minutes = threading.Event()
        release_minutes = threading.Event()

        def _local_process(
            pending: PendingFinalization,
            *,
            auto_transcribe: bool = True,
            auto_trigger: bool = True,
            on_stage: Any = None,
        ) -> Path:
            if on_stage is not None:
                on_stage("generating_minutes")
            entering_minutes.set()
            assert release_minutes.wait(timeout=5.0)
            return pending.bundle.root

        monkeypatch.setattr(tray_mod, "process_pending_recording", _local_process)

        cfg_local = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "local"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(live_transcribe_enabled=False),
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id=""),
        )
        app_local = MeetingTrayApp(cfg_local)
        try:
            app_local._build_overlay_ui()
            app_local._handle_event("toggle_expand", None)
            assert app_local._text_label is not None
            assert app_local._bg_status_label is not None

            app_local._start_recording_now("需求评审")
            app_local._handle_event("stop_recording", None)
            assert entering_minutes.wait(timeout=3.0)
            _drain_events(app_local)
            assert app_local._bg_status_label.cget("text") == "需求评审 写纪要中..."

            # 模拟并发第二场处于写纪要阶段，核验简写 "(纪要)"
            with app_local._bg_jobs_lock:
                app_local._bg_active_jobs[99] = tray_mod.BackgroundJob(
                    job_id=99,
                    meeting_id="2026-02-01_15-00-00",
                    label="接口会",
                    bundle_dir=tmp_path / "local" / "2026-02-01_15-00-00",
                    stage="generating_minutes",
                    delivery="local",
                )
            app_local._render_overlay()
            bg_concurrent = app_local._bg_status_label.cget("text")
            assert "需求评审(纪要)" in bg_concurrent
            assert "接口会(纪要)" in bg_concurrent
            with app_local._bg_jobs_lock:
                app_local._bg_active_jobs.pop(99, None)

            release_minutes.set()
            assert app_local._wait_bg_jobs(timeout=5.0)
            _drain_events(app_local)
            assert app_local._text_label.cget("text") == "已生成纪要"
            assert app_local._bg_status_label.cget("text") == "✓ 需求评审 已生成纪要"
        finally:
            release_minutes.set()
            app_local._shutdown()

        # 2) Orca 模式：保持「✓ ... 已推送纪要助手」与横幅「已推送纪要」
        monkeypatch.setattr(
            tray_mod,
            "process_pending_recording",
            lambda pending, **kwargs: pending.bundle.root,
        )
        cfg_orca = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "orca"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(live_transcribe_enabled=False),
            minutes=MinutesConfig(mode="auto"),
            orca=OrcaConfig(automation_id="auto-001", auto_trigger=True),
        )
        app_orca = MeetingTrayApp(cfg_orca)
        try:
            app_orca._build_overlay_ui()
            app_orca._handle_event("toggle_expand", None)
            assert app_orca._text_label is not None
            assert app_orca._bg_status_label is not None

            app_orca._start_recording_now("周会同步")
            app_orca._handle_event("stop_recording", None)
            assert app_orca._wait_bg_jobs(timeout=5.0)
            _drain_events(app_orca)
            assert app_orca._text_label.cget("text") == "已推送纪要"
            assert app_orca._bg_status_label.cget("text") == "✓ 周会同步 已推送纪要助手"
        finally:
            app_orca._shutdown()

        # 3) none 模式：展示「✓ ... 转写已完成」与横幅「转写已完成」
        cfg_none = AppConfig(
            paths=PathsConfig(records_root=tmp_path / "none"),
            capture=CaptureConfig(frame_sample_interval_sec=5.0),
            transcribe=TranscribeConfig(live_transcribe_enabled=False),
            minutes=MinutesConfig(mode="none"),
        )
        app_none = MeetingTrayApp(cfg_none)
        try:
            app_none._build_overlay_ui()
            app_none._handle_event("toggle_expand", None)
            assert app_none._text_label is not None
            assert app_none._bg_status_label is not None

            app_none._start_recording_now("纯转写会")
            app_none._handle_event("stop_recording", None)
            assert app_none._wait_bg_jobs(timeout=5.0)
            _drain_events(app_none)
            assert app_none._text_label.cget("text") == "转写已完成"
            assert app_none._bg_status_label.cget("text") == "✓ 纯转写会 转写已完成"
        finally:
            app_none._shutdown()

    def test_strict_quit_protection_during_recording_and_background_processing(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        app = MeetingTrayApp(AppConfig(paths=PathsConfig(records_root=tmp_path)))
        blocked_notices: list[str] = []
        monkeypatch.setattr(app, "_show_quit_blocked_notice", blocked_notices.append)

        def _quit_menu_item(target_app: MeetingTrayApp) -> Any:
            menu = target_app._build_tray_menu()
            return menu.items[-1]

        try:
            app._build_overlay_ui()
            assert app._root is not None
            assert app._btn_quit is not None
            assert str(app._btn_quit.cget("disabledforeground")) == "#71717A"

            # 1) recording 与 paused 状态：禁止退出、按钮禁用、托盘菜单禁用且文案更新
            for state, expected_keyword in (("recording", "正在录制"), ("paused", "已暂停")):
                app._set_state(state)  # type: ignore[arg-type]
                reason = app._get_quit_block_reason()
                assert app._can_quit() is False
                assert reason is not None
                assert expected_keyword in reason
                assert str(app._btn_quit.cget("state")) == "disabled"
                assert str(app._btn_quit.cget("cursor")) == ""

                quit_item = _quit_menu_item(app)
                assert quit_item.enabled is False
                assert quit_item.text == "退出托盘助手（录制/处理中不可退出）"

                blocked_notices.clear()
                app._handle_event("quit", None)
                assert blocked_notices == [reason]
                assert app._shutting_down is False

            # 2) 后台 5 个进行中阶段逐一验证：均禁止退出
            app._set_state("idle")
            stage_cases: tuple[tuple[tray_mod.BackgroundStage, str], ...] = (
                ("queued", "排队中"),
                ("encoding", "压码中"),
                ("transcribing", "转写中"),
                ("generating_minutes", "生成纪要中"),
                ("triggering", "推送中"),
            )
            for stage, stage_label in stage_cases:
                with app._bg_jobs_lock:
                    app._bg_active_jobs.clear()
                    app._bg_active_jobs[1] = tray_mod.BackgroundJob(
                        job_id=1,
                        meeting_id="2026-01-15_10-00-00",
                        label="测试会议",
                        bundle_dir=tmp_path / "2026-01-15_10-00-00",
                        stage=stage,
                    )
                app._render_overlay()

                reason = app._get_quit_block_reason()
                assert app._can_quit() is False
                assert reason is not None
                assert "1 场会议" in reason
                assert stage_label in reason
                assert str(app._btn_quit.cget("state")) == "disabled"
                assert str(app._btn_quit.cget("cursor")) == ""

                quit_item = _quit_menu_item(app)
                assert quit_item.enabled is False
                assert quit_item.text == "退出托盘助手（录制/处理中不可退出）"

                blocked_notices.clear()
                app._handle_event("quit", None)
                assert blocked_notices == [reason]
                assert app._shutting_down is False

            # 3) 录制 + 后台并发同时活跃：提示包含双边信息并阻止退出（阶段去重保序）
            with app._bg_jobs_lock:
                app._bg_active_jobs.clear()
                app._bg_active_jobs[1] = tray_mod.BackgroundJob(
                    job_id=1,
                    meeting_id="2026-01-15_10-00-00",
                    label="会议A",
                    bundle_dir=tmp_path / "2026-01-15_10-00-00",
                    stage="encoding",
                )
                app._bg_active_jobs[2] = tray_mod.BackgroundJob(
                    job_id=2,
                    meeting_id="2026-01-15_10-30-00",
                    label="会议B",
                    bundle_dir=tmp_path / "2026-01-15_10-30-00",
                    stage="transcribing",
                )
                app._bg_active_jobs[3] = tray_mod.BackgroundJob(
                    job_id=3,
                    meeting_id="2026-01-15_11-00-00",
                    label="会议C",
                    bundle_dir=tmp_path / "2026-01-15_11-00-00",
                    stage="encoding",
                )
            app._set_state("recording")
            both_reason = app._get_quit_block_reason()
            assert app._can_quit() is False
            assert both_reason is not None
            assert "正在录制" in both_reason
            assert "3 场会议" in both_reason
            assert "压码中、转写中" in both_reason
            blocked_notices.clear()
            app._handle_event("quit", None)
            assert blocked_notices == [both_reason]
            assert app._shutting_down is False

            # 4) WM_DELETE_WINDOW 协议回调触发入队 quit 且在忙时不会关闭程序
            wm_delete_cb = app._root.protocol("WM_DELETE_WINDOW")
            assert wm_delete_cb
            while not app._events.empty():
                app._events.get_nowait()
            blocked_notices.clear()
            app._root.tk.call(wm_delete_cb)
            queued_event, queued_payload = app._events.get_nowait()
            assert queued_event == "quit"
            app._handle_event(queued_event, queued_payload)
            assert blocked_notices == [both_reason]
            assert app._shutting_down is False

            # 5) 全部任务清空且回到 idle 后：按钮与托盘菜单恢复可用，执行 quit 正常退出
            with app._bg_jobs_lock:
                app._bg_active_jobs.clear()
            app._set_state("idle")
            assert app._can_quit() is True
            assert app._get_quit_block_reason() is None
            assert str(app._btn_quit.cget("state")) == "normal"
            assert str(app._btn_quit.cget("cursor")) == "hand2"

            quit_item_idle = _quit_menu_item(app)
            assert quit_item_idle.enabled is True
            assert quit_item_idle.text == "退出托盘助手"

            blocked_notices.clear()
            app._handle_event("quit", None)
            assert blocked_notices == []
            assert app._shutting_down is True
        finally:
            app._shutdown()

    def test_self_test_mode_still_allows_quit_when_busy(
        self, use_shared_tk: tk.Tk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import meeting_assistant.tray as tray_mod

        monkeypatch.setattr(tray_mod, "apply_exclude_from_capture", lambda _r, e: bool(e))

        app = MeetingTrayApp(
            AppConfig(paths=PathsConfig(records_root=tmp_path)),
            self_test=True,
        )
        blocked_notices: list[str] = []
        monkeypatch.setattr(app, "_show_quit_blocked_notice", blocked_notices.append)

        try:
            app._build_overlay_ui()
            app._state = "recording"
            with app._bg_jobs_lock:
                app._bg_active_jobs[1] = tray_mod.BackgroundJob(
                    job_id=1,
                    meeting_id="2026-01-15_12-00-00",
                    label="自检忙态",
                    bundle_dir=tmp_path / "2026-01-15_12-00-00",
                    stage="generating_minutes",
                )

            assert app._can_quit() is False
            app._handle_event("quit", None)
            assert blocked_notices == []
            assert app._shutting_down is True
        finally:
            app._shutdown()
