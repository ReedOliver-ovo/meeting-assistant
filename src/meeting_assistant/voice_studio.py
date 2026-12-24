"""本地团队声纹可视化标注工作台（Local Web Voice Studio）服务端。

基于 Python 标准库 ThreadingHTTPServer 与零第三方依赖实现：
- 仅监听 127.0.0.1 随机空闲端口，附带 32 字节会话 Token 鉴权与跨站拦截；
- 支持加载已有会议目录（关键帧联动 + 智能推荐独白段）或通过 Win32 原生文件框导入本地音视频；
- 支持 HTTP 206 Range 流式播放、低内存波形峰值提取、VAD/静音人声检测、批量提取 CAM++ 声纹与即时试测认人。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hmac
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from meeting_assistant.bundle import MeetingBundle
from meeting_assistant.config import (
    AppConfig,
    resolve_local_models_dir,
    resolve_local_voices_dir,
)
from meeting_assistant.local_speech import (
    LocalSpeechRuntime,
    VoiceprintStore,
    WindowSpeakerData,
    cluster_cross_chunk_speakers,
    decode_audio_float32,
    get_local_speech_runtime,
    get_sherpa_version,
    is_sherpa_available,
    parse_timestamp_sec,
    resolve_model_artifact,
)
from meeting_assistant.transcriber import extract_speech_segments_from_silencedetect
from meeting_assistant.video_importer import probe_media_duration

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_STUDIO_HTML_PATH = _ASSETS_DIR / "voice_studio.html"

_MAX_JSON_BODY_BYTES = 1024 * 1024  # 1 MiB
_STREAM_CHUNK_BYTES = 65536  # 64 KiB
_MAX_MEETINGS_LIST = 50

_DIRECT_VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov"})
_DIRECT_AUDIO_EXTS = frozenset({".mp3", ".wav", ".opus", ".ogg", ".m4a", ".aac"})

_MEDIA_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}

_IMAGE_MIME_MAP: dict[str, str] = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    (
        "Content-Security-Policy",
        "frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
    ),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Referrer-Policy", "no-referrer"),
)

_TIMELINE_UTTERANCE_RE = re.compile(
    r"^-\s+\*\*\[(\d{1,3}:\d{2}(?::\d{2})?)-(\d{1,3}:\d{2}(?::\d{2})?)\]\s+(.+?)\*\*[：:]\s*(.+)$"
)
_SUSPECTED_NAME_RE = re.compile(r"^(.*?)\s*[（(]疑似[：:]\s*([^）)]+?)\s*[）)]$")
_RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

_WIN32_PICKER_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Win32 线程安全原生文件对话框
# ---------------------------------------------------------------------------


if os.name == "nt":

    class _OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", wintypes.DWORD),
            ("hwndOwner", wintypes.HWND),
            ("hInstance", wintypes.HINSTANCE),
            ("lpstrFilter", wintypes.LPCWSTR),
            ("lpstrCustomFilter", wintypes.LPWSTR),
            ("nMaxCustFilter", wintypes.DWORD),
            ("nFilterIndex", wintypes.DWORD),
            ("lpstrFile", wintypes.LPWSTR),
            ("nMaxFile", wintypes.DWORD),
            ("lpstrFileTitle", wintypes.LPWSTR),
            ("nMaxFileTitle", wintypes.DWORD),
            ("lpstrInitialDir", wintypes.LPCWSTR),
            ("lpstrTitle", wintypes.LPCWSTR),
            ("Flags", wintypes.DWORD),
            ("nFileOffset", wintypes.WORD),
            ("nFileExtension", wintypes.WORD),
            ("lpstrDefExt", wintypes.LPCWSTR),
            ("lCustData", wintypes.LPARAM),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", wintypes.LPCWSTR),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", wintypes.DWORD),
            ("FlagsEx", wintypes.DWORD),
        ]


def pick_local_media_file() -> Path | None:
    """调用 Win32 原生 GetOpenFileNameW 对话框选择本地视频或音频文件（线程安全，不碰 Tkinter）。"""
    if os.name != "nt":
        return None

    with _WIN32_PICKER_LOCK:
        ofn_filemustexist = 0x00001000
        ofn_pathmustexist = 0x00000800
        ofn_nochangedir = 0x00000008
        ofn_explorer = 0x00080000

        file_filter = (
            "音视频文件 (*.mp4;*.mov;*.mkv;*.webm;*.avi;*.mp3;*.m4a;*.wav;*.opus;*.ogg;*.flac;*.aac)\0"
            "*.mp4;*.mov;*.mkv;*.webm;*.avi;*.mp3;*.m4a;*.wav;*.opus;*.ogg;*.flac;*.aac\0"
            "所有文件 (*.*)\0*.*\0\0"
        )
        buf = ctypes.create_unicode_buffer(32768)
        ofn = _OPENFILENAMEW()
        ofn.lStructSize = ctypes.sizeof(_OPENFILENAMEW)
        ofn.hwndOwner = None
        ofn.lpstrFilter = file_filter
        ofn.nFilterIndex = 1
        ofn.lpstrFile = ctypes.cast(buf, wintypes.LPWSTR)
        ofn.nMaxFile = len(buf)
        ofn.lpstrTitle = "选择要提取声纹的视频或音频文件"
        ofn.Flags = (
            ofn_filemustexist
            | ofn_pathmustexist
            | ofn_nochangedir
            | ofn_explorer
        )

        comdlg32 = ctypes.WinDLL("comdlg32", use_last_error=True)
        comdlg32.GetOpenFileNameW.argtypes = [ctypes.POINTER(_OPENFILENAMEW)]
        comdlg32.GetOpenFileNameW.restype = wintypes.BOOL

        ok = comdlg32.GetOpenFileNameW(ctypes.byref(ofn))
        if not ok:
            return None
        chosen = buf.value.strip()
        if not chosen:
            return None
        path = Path(chosen)
        return path if path.is_file() else None


# ---------------------------------------------------------------------------
# 数据结构与工具函数
# ---------------------------------------------------------------------------


@dataclass
class RegisteredMedia:
    """不透明媒体注册条目，避免在 API 暴露本机任意绝对路径。"""

    media_id: str
    source_path: Path
    stream_path: Path
    duration_sec: float
    is_video: bool
    display_name: str
    meeting_id: str = ""
    transcoded_audio_only: bool = False
    peaks_cache: dict[int, list[float]] = field(default_factory=dict)


class _BufferedStream:
    """轻量音频缓冲流，用于适配 VoiceprintStore.enroll 的 extractor 接口。"""

    def __init__(self) -> None:
        self.sample_rate: int = 16000
        self._chunks: list[np.ndarray] = []

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.sample_rate = int(sample_rate)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            self._chunks.append(arr)

    def input_finished(self) -> None:
        return None

    @property
    def samples(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0]
        return np.concatenate(self._chunks)


class _RuntimeExtractorAdapter:
    """将 LocalSpeechRuntime.extract_embedding 适配为 VoiceprintStore.enroll 所需的 extractor。"""

    def __init__(self, runtime: LocalSpeechRuntime, config: AppConfig) -> None:
        self._runtime = runtime
        self._config = config

    def create_stream(self) -> _BufferedStream:
        return _BufferedStream()

    def is_ready(self, stream: _BufferedStream) -> bool:
        return stream.samples.size > 0

    def compute(self, stream: _BufferedStream) -> np.ndarray:
        return self._runtime.extract_embedding(
            stream.samples,
            self._config,
            sample_rate=stream.sample_rate,
        )


def _is_safe_single_name(name: str) -> bool:
    """检查路径段是否为安全的单层文件名或目录名（无路径分隔符、无父目录跳转、无驱动器号）。"""
    if not name or name in {".", ".."}:
        return False
    if "/" in name or "\\" in name or "\x00" in name or ":" in name:
        return False
    if ".." in name:
        return False
    return True


def _resolve_safe_child(root: Path, child_name: str) -> Path | None:
    """解析 root 下的单层直接子路径并强制校验 is_relative_to(root)。"""
    if not _is_safe_single_name(child_name):
        return None
    resolved_root = root.resolve()
    candidate = (resolved_root / child_name).resolve()
    if not candidate.is_relative_to(resolved_root) or candidate == resolved_root:
        return None
    return candidate


def _extract_names_from_glossary(glossary_path: Path) -> list[str]:
    """从 glossary.md 中提取参会人员姓名建议列表。"""
    if not glossary_path.is_file():
        return []
    try:
        text = glossary_path.read_text(encoding="utf-8")
    except OSError:
        return []

    names: list[str] = []
    seen: set[str] = set()
    in_people_section = False
    has_any_heading = False
    skip_words = frozenset({"姓名", "人名", "名称", "参会人", "角色", "备注", "说明", "术语", "规范写法"})

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            has_any_heading = True
            heading = line.lstrip("#").strip()
            in_people_section = any(
                kw in heading for kw in ("参会人员", "人员", "花名册", "成员", "团队")
            )
            continue
        if has_any_heading and not in_people_section:
            continue
        if line.startswith(">") or line.startswith("---"):
            continue

        candidate = ""
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not cells or all(set(c) <= {"-", ":"} for c in cells if c):
                continue
            candidate = cells[0]
        else:
            cleaned = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
            candidate = re.split(r"[:：|—–\-(（]", cleaned, maxsplit=1)[0].strip()

        candidate = candidate.strip("`*'\" ")
        if not candidate or len(candidate) < 2 or len(candidate) > 24:
            continue
        if "[我]" in candidate or "本机录制" in candidate or candidate in skip_words:
            continue
        low = candidate.lower()
        if low not in seen:
            seen.add(low)
            names.append(candidate)

    return names


def _probe_duration_fallback(media_path: Path, config: AppConfig) -> float:
    """优先使用 ffprobe 探测媒体时长，异常时回退到 ffmpeg 解码估算。"""
    try:
        dur = probe_media_duration(media_path, config.paths.ffprobe_path)
        if math.isfinite(dur) and dur > 0:
            return dur
    except Exception:
        pass
    try:
        samples = decode_audio_float32(media_path, config.paths.ffmpeg_path, sample_rate=8000)
        if samples.size > 0:
            return round(float(samples.size) / 8000.0, 2)
    except Exception:
        pass
    return 0.0


def compute_waveform_peaks(
    audio_path: Path,
    ffmpeg_path: Path,
    duration_sec: float = 0.0,
    *,
    num_bins: int = 1600,
) -> list[float]:
    """流式通过 ffmpeg 解码 8kHz 单声道 s16le 并计算归一化 [0.0, 1.0] 波形峰值包络。"""
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"媒体文件不存在：{src}")

    bins = max(32, min(4000, int(num_bins)))
    sample_rate = 8000
    expected_samples = max(1, int(round(max(0.0, float(duration_sec)) * sample_rate)))
    block_samples = max(1, expected_samples // (bins * 4)) if duration_sec > 0 else 160
    read_blocks = max(1, 65536 // (block_samples * 2))
    chunk_bytes = read_blocks * block_samples * 2

    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_SUBPROCESS_FLAGS,
    )
    assert proc.stdout is not None and proc.stderr is not None

    fine_peaks: list[np.ndarray] = []
    leftover = b""
    try:
        while True:
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            buf = leftover + data
            usable_samples = len(buf) // 2
            full_blocks = usable_samples // block_samples
            if full_blocks > 0:
                consume_bytes = full_blocks * block_samples * 2
                arr = np.frombuffer(buf[:consume_bytes], dtype="<i2").reshape(
                    full_blocks, block_samples
                )
                block_max = np.max(np.abs(arr.astype(np.int32)), axis=1).astype(np.float32) / 32768.0
                fine_peaks.append(block_max)
                leftover = buf[consume_bytes:]
            else:
                leftover = buf

        if len(leftover) >= 2:
            tail_bytes = (len(leftover) // 2) * 2
            arr = np.frombuffer(leftover[:tail_bytes], dtype="<i2")
            tail_max = float(np.max(np.abs(arr.astype(np.int32)))) / 32768.0
            fine_peaks.append(np.asarray([tail_max], dtype=np.float32))
    finally:
        proc.stdout.close()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        ret = proc.wait()

    if ret != 0:
        err = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 提取波形失败（exit={ret}）：{err}")

    if not fine_peaks:
        return [0.0] * min(bins, 64)

    all_fine = np.concatenate(fine_peaks)
    total_fine = int(all_fine.size)
    if total_fine == 0:
        return [0.0] * min(bins, 64)

    if total_fine >= bins:
        edges = np.linspace(0, total_fine, num=bins + 1, dtype=np.int64)
        out = np.zeros(bins, dtype=np.float32)
        for i in range(bins):
            s_idx = int(edges[i])
            e_idx = max(s_idx + 1, int(edges[i + 1]))
            out[i] = float(np.max(all_fine[s_idx:e_idx]))
    else:
        out = all_fine.astype(np.float32, copy=True)

    peak_max = float(np.max(out)) if out.size > 0 else 0.0
    if peak_max > 1e-4:
        scale = max(peak_max, 0.02)
        out = np.clip(out / scale, 0.0, 1.0)
    else:
        out.fill(0.0)

    return [round(float(v), 3) for v in out.tolist()]


def _parse_timeline_utterances(timeline_path: Path) -> list[dict[str, Any]]:
    """解析 timeline.md 中的发言行，提取时间戳、说话人、疑似人名线索与正文。"""
    if not timeline_path.is_file():
        return []
    try:
        text = timeline_path.read_text(encoding="utf-8")
    except OSError:
        return []

    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m = _TIMELINE_UTTERANCE_RE.match(line)
        if not m:
            continue
        raw_s, raw_e, raw_speaker, content = m.groups()
        try:
            s_sec = parse_timestamp_sec(raw_s)
            e_sec = parse_timestamp_sec(raw_e)
        except ValueError:
            continue
        if e_sec <= s_sec:
            continue
        speaker_str = raw_speaker.strip()
        name_hint = ""
        m_hint = _SUSPECTED_NAME_RE.match(speaker_str)
        if m_hint:
            speaker_str = m_hint.group(1).strip()
            name_hint = m_hint.group(2).strip()
        rows.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "speaker": speaker_str,
                "name_hint": name_hint,
                "text": content.strip(),
            }
        )
    return rows


def _subtract_intervals(
    base_start: float,
    base_end: float,
    blockers: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """从 [base_start, base_end] 中减去所有 blockers 区间，返回纯净非重叠子区间。"""
    if base_end <= base_start:
        return []
    overlapping = [
        (max(base_start, bs), min(base_end, be))
        for bs, be in blockers
        if be > base_start and bs < base_end
    ]
    if not overlapping:
        return [(base_start, base_end)]
    overlapping.sort(key=lambda item: (item[0], item[1]))
    clean: list[tuple[float, float]] = []
    cursor = base_start
    for bs, be in overlapping:
        if bs > cursor:
            clean.append((cursor, bs))
        if be > cursor:
            cursor = be
    if cursor < base_end:
        clean.append((cursor, base_end))
    return clean


def _score_solo_candidate(orig_dur: float, crop_dur: float, has_text: bool) -> float:
    """按理想时长靠近 9s 打分，优先 4~15s 原生干净独白段。"""
    dist = abs(crop_dur - 9.0)
    score = max(0.05, 1.0 - dist / 14.0)
    if 4.0 <= orig_dur <= 15.0:
        score += 0.12
    elif orig_dur > 15.0:
        score += 0.06
    if has_text:
        score += 0.04
    return round(min(1.0, score), 3)


def _select_top_candidates_for_speaker(
    speaker: str,
    name_hint: str,
    clean_ranges: list[tuple[float, float]],
    timeline_rows: list[dict[str, Any]],
    *,
    max_per_speaker: int = 3,
) -> list[dict[str, Any]]:
    """从某位说话人的纯净非重叠区间中挑选最多 3 条最佳推荐独白。"""
    primary: list[tuple[float, float, float]] = []
    secondary: list[tuple[float, float, float]] = []

    for s, e in clean_ranges:
        orig_dur = e - s
        if orig_dur < 2.0:
            continue
        if 4.0 <= orig_dur <= 15.0:
            primary.append((s, e, orig_dur))
        elif orig_dur > 15.0:
            mid = (s + e) / 2.0
            crop_s = max(s, mid - 5.0)
            crop_e = min(e, mid + 5.0)
            secondary.append((crop_s, crop_e, orig_dur))
        else:
            # 2.0 <= orig_dur < 4.0
            secondary.append((s, e, orig_dur))

    pool = primary + secondary
    scored_items: list[dict[str, Any]] = []
    for s, e, orig_dur in pool:
        dur = e - s
        texts: list[str] = []
        inferred_hint = name_hint
        for row in timeline_rows:
            if row["speaker"] == "[我]":
                continue
            ov = min(e, row["end_sec"]) - max(s, row["start_sec"])
            if ov >= 0.4:
                if row["text"]:
                    texts.append(row["text"])
                if not inferred_hint and row["name_hint"]:
                    inferred_hint = row["name_hint"]
        preview = " ".join(texts).strip()
        if len(preview) > 84:
            preview = preview[:83].rstrip() + "…"
        score = _score_solo_candidate(orig_dur, dur, bool(preview))
        scored_items.append(
            {
                "speaker": speaker,
                "name_hint": inferred_hint,
                "start_sec": round(s, 2),
                "end_sec": round(e, 2),
                "duration_sec": round(dur, 2),
                "text_preview": preview,
                "score": score,
            }
        )

    scored_items.sort(key=lambda item: (-item["score"], item["start_sec"]))
    picked: list[dict[str, Any]] = []
    for item in scored_items:
        # 跳过彼此时间重叠的候选片段
        if any(
            min(item["end_sec"], p["end_sec"]) - max(item["start_sec"], p["start_sec"]) > 0.5
            for p in picked
        ):
            continue
        picked.append(item)
        if len(picked) >= max_per_speaker:
            break
    return picked


def build_meeting_recommendations(
    bundle_dir: Path,
    config: AppConfig,
) -> list[dict[str, Any]]:
    """结合 chunks/spk_*.json 跨片聚类与 timeline.md 生成每位说话人 Top-3 干净独白推荐。"""
    bundle = MeetingBundle(bundle_dir)
    timeline_rows = _parse_timeline_utterances(bundle.timeline_path)

    windows: list[WindowSpeakerData] = []
    if bundle.chunks_dir.is_dir():
        for spk_file in sorted(bundle.chunks_dir.glob("spk_*.json")):
            try:
                win = WindowSpeakerData.model_validate_json(
                    spk_file.read_text(encoding="utf-8")
                )
                windows.append(win)
            except Exception:
                continue

    recommendations: list[dict[str, Any]] = []

    if windows:
        global_map = cluster_cross_chunk_speakers(
            windows,
            cluster_threshold=config.local_speech.speaker_cluster_threshold,
        )
        all_intervals: list[tuple[float, float, str]] = []
        matched_names: dict[str, str] = {}
        first_seen: dict[str, float] = {}

        for win in windows:
            for prof in win.profiles:
                g_spk = global_map.get((win.chunk_index, prof.local_speaker), prof.local_speaker)
                if prof.matched_name.strip():
                    matched_names[g_spk] = prof.matched_name.strip()
            for seg in win.segments:
                abs_s = max(0.0, float(win.start_sec) + float(seg.rel_start_sec))
                abs_e = max(abs_s, float(win.start_sec) + float(seg.rel_end_sec))
                if abs_e - abs_s <= 0.1:
                    continue
                g_spk = global_map.get((win.chunk_index, seg.local_speaker), seg.local_speaker)
                all_intervals.append((abs_s, abs_e, g_spk))
                if g_spk not in first_seen or abs_s < first_seen[g_spk]:
                    first_seen[g_spk] = abs_s

        if all_intervals:
            speakers_ordered = sorted(first_seen.keys(), key=lambda spk: (first_seen[spk], spk))
            for spk in speakers_ordered:
                own = [(s, e) for s, e, owner in all_intervals if owner == spk]
                others = [(s, e) for s, e, owner in all_intervals if owner != spk]
                # 合并同一说话人极短停顿（<=0.35s）后再扣除其他说话人重叠区间
                own.sort(key=lambda item: (item[0], item[1]))
                merged_own: list[tuple[float, float]] = []
                for s, e in own:
                    if merged_own and s - merged_own[-1][1] <= 0.35:
                        merged_own[-1] = (merged_own[-1][0], max(merged_own[-1][1], e))
                    else:
                        merged_own.append((s, e))

                clean_ranges: list[tuple[float, float]] = []
                for s, e in merged_own:
                    clean_ranges.extend(_subtract_intervals(s, e, others))

                name_hint = matched_names.get(spk, "")
                if not name_hint and not spk.startswith("发言人 ") and not spk.startswith("SPK_"):
                    name_hint = spk

                recommendations.extend(
                    _select_top_candidates_for_speaker(
                        spk,
                        name_hint,
                        clean_ranges,
                        timeline_rows,
                        max_per_speaker=3,
                    )
                )
            return recommendations

    # 兜底：无 spk_*.json 时从 timeline.md 非 [我] 远端发言行提取 Top-3 干净独白
    remote_rows = [r for r in timeline_rows if r["speaker"] and r["speaker"] != "[我]"]
    if not remote_rows:
        return []

    by_speaker: dict[str, list[dict[str, Any]]] = {}
    first_seen_tl: dict[str, float] = {}
    hint_by_spk: dict[str, str] = {}
    for r in remote_rows:
        spk = r["speaker"]
        by_speaker.setdefault(spk, []).append(r)
        if spk not in first_seen_tl or r["start_sec"] < first_seen_tl[spk]:
            first_seen_tl[spk] = r["start_sec"]
        if r["name_hint"] and spk not in hint_by_spk:
            hint_by_spk[spk] = r["name_hint"]

    all_tl_intervals = [(r["start_sec"], r["end_sec"], r["speaker"]) for r in remote_rows]
    for spk in sorted(by_speaker.keys(), key=lambda k: (first_seen_tl[k], k)):
        others = [(s, e) for s, e, owner in all_tl_intervals if owner != spk]
        clean_ranges = []
        for r in by_speaker[spk]:
            clean_ranges.extend(_subtract_intervals(r["start_sec"], r["end_sec"], others))
        hint = hint_by_spk.get(spk, "")
        if not hint and not spk.startswith("发言人 ") and not spk.lower().startswith("speaker"):
            hint = spk
        recommendations.extend(
            _select_top_candidates_for_speaker(
                spk,
                hint,
                clean_ranges,
                remote_rows,
                max_per_speaker=3,
            )
        )
    return recommendations


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """解析单个 HTTP Range: bytes=start-end 请求头；非法返回 None。"""
    m = _RANGE_HEADER_RE.match(range_header.strip())
    if not m or file_size <= 0:
        return None
    raw_start, raw_end = m.groups()
    if not raw_start and not raw_end:
        return None
    if not raw_start:
        # bytes=-N: suffix length
        suffix = int(raw_end)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(raw_start)
        end = int(raw_end) if raw_end else file_size - 1
    if start < 0 or start >= file_size or end < start:
        return None
    end = min(end, file_size - 1)
    return start, end


# ---------------------------------------------------------------------------
# VoiceStudioServer 与 HTTP 处理器
# ---------------------------------------------------------------------------


class _StudioThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        studio: VoiceStudioServer,
    ) -> None:
        self.studio = studio
        super().__init__(server_address, handler_class)


class _VoiceStudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _StudioThreadingHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None

    def _send_security_headers(self) -> None:
        for key, value in _SECURITY_HEADERS:
            self.send_header(key, value)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(raw)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                pass

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self._send_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache_control)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                pass

    def _serve_file_with_range(self, file_path: Path, content_type: str) -> None:
        if not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "文件不存在"})
            return

        file_size = file_path.stat().st_size
        range_header = self.headers.get("Range")

        if range_header:
            parsed = _parse_byte_range(range_header, file_size)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self._send_security_headers()
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        else:
            start = 0
            length = file_size
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        if self.command == "HEAD":
            return

        try:
            with file_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
            pass

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            content_length = int(raw_len)
        except ValueError:
            return None, "无效的 Content-Length"
        if content_length < 0 or content_length > _MAX_JSON_BODY_BYTES:
            return None, "请求体大小超出限制"
        if content_length == 0:
            return {}, None
        raw = self.rfile.read(content_length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return None, "请求体不是合法的 UTF-8 JSON"
        if not isinstance(data, dict):
            return None, "请求体 JSON 顶层必须为对象"
        return data, None

    def _check_sec_fetch_site(self) -> bool:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        return sec_fetch != "cross-site"

    def _check_token(self, query_params: dict[str, list[str]], *, allow_header: bool) -> bool:
        expected = self.server.studio.token
        if allow_header:
            hdr_tok = (self.headers.get("X-Studio-Token") or "").strip()
            if hdr_tok and hmac.compare_digest(hdr_tok, expected):
                return True
        q_vals = query_params.get("token")
        if q_vals and q_vals[0] and hmac.compare_digest(q_vals[0].strip(), expected):
            return True
        return False

    def _parse_request(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urllib.parse.urlsplit(self.path)
        return parsed.path, urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

    def _dispatch_get(self) -> None:
        studio = self.server.studio
        raw_path, query = self._parse_request()

        if not self._check_sec_fetch_site():
            if raw_path.startswith("/api/"):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止跨站访问"})
            else:
                self._send_bytes(HTTPStatus.FORBIDDEN, b"Forbidden", "text/plain; charset=utf-8")
            return

        if raw_path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_security_headers()
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return

        # 首页 HTML
        if raw_path in {"/", "/index.html"}:
            if not self._check_token(query, allow_header=False):
                self._send_bytes(
                    HTTPStatus.FORBIDDEN,
                    "访问被拒绝：缺少或无效的会话令牌（token）。".encode("utf-8"),
                    "text/plain; charset=utf-8",
                )
                return
            if not _STUDIO_HTML_PATH.is_file():
                self._send_bytes(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    b"Missing voice_studio.html asset",
                    "text/plain; charset=utf-8",
                )
                return
            self._send_bytes(
                HTTPStatus.OK,
                _STUDIO_HTML_PATH.read_bytes(),
                "text/html; charset=utf-8",
            )
            return

        if not raw_path.startswith("/api/"):
            self._send_bytes(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain; charset=utf-8")
            return

        if not self._check_token(query, allow_header=True):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "缺少或无效的会话令牌"})
            return

        # GET /api/bootstrap
        if raw_path == "/api/bootstrap":
            try:
                self._send_json(HTTPStatus.OK, studio.build_bootstrap_payload())
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"初始化失败：{exc}"})
            return

        # GET /api/media/<media_id>/stream 或 /waveform
        if raw_path.startswith("/api/media/"):
            rest = raw_path[len("/api/media/") :]
            parts = rest.split("/")
            if len(parts) == 2 and parts[1] == "stream":
                media_id = urllib.parse.unquote(parts[0])
                media = studio.get_media(media_id)
                if media is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到对应的媒体资源"})
                    return
                mime = _MEDIA_MIME_MAP.get(media.stream_path.suffix.lower(), "application/octet-stream")
                self._serve_file_with_range(media.stream_path, mime)
                return
            if len(parts) == 2 and parts[1] == "waveform":
                media_id = urllib.parse.unquote(parts[0])
                media = studio.get_media(media_id)
                if media is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到对应的媒体资源"})
                    return
                bins_raw = query.get("bins", ["1600"])[0]
                try:
                    num_bins = max(32, min(4000, int(bins_raw)))
                except ValueError:
                    num_bins = 1600
                try:
                    peaks = studio.get_or_compute_waveform(media, num_bins=num_bins)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"波形计算失败：{exc}"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "media_id": media.media_id,
                        "duration_sec": media.duration_sec,
                        "num_bins": len(peaks),
                        "peaks": peaks,
                    },
                )
                return

        # GET /api/meetings/<meeting_id>/frames/<filename>
        if raw_path.startswith("/api/meetings/"):
            rest = raw_path[len("/api/meetings/") :]
            parts = rest.split("/")
            if len(parts) == 3 and parts[1] == "frames":
                meeting_id = urllib.parse.unquote(parts[0])
                filename = urllib.parse.unquote(parts[2])
                frame_path = studio.resolve_meeting_frame_path(meeting_id, filename)
                if frame_path is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的关键帧路径"})
                    return
                if not frame_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "关键帧文件不存在"})
                    return
                mime = _IMAGE_MIME_MAP.get(frame_path.suffix.lower(), "application/octet-stream")
                self._send_bytes(
                    HTTPStatus.OK,
                    frame_path.read_bytes(),
                    mime,
                    cache_control="private, max-age=300",
                )
                return
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的会议资源路径"})
            return

        # GET /api/voices/samples/<filename>
        if raw_path.startswith("/api/voices/samples/"):
            rest = raw_path[len("/api/voices/samples/") :]
            if "/" in rest:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的样本文件路径"})
                return
            filename = urllib.parse.unquote(rest)
            sample_path = studio.resolve_voice_sample_path(filename)
            if sample_path is None:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的样本文件路径"})
                return
            if not sample_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "声纹样本文件不存在"})
                return
            self._serve_file_with_range(sample_path, "audio/wav")
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})

    def do_HEAD(self) -> None:
        self._dispatch_get()

    def do_GET(self) -> None:
        self._dispatch_get()

    def do_POST(self) -> None:
        studio = self.server.studio
        raw_path, query = self._parse_request()

        if not self._check_sec_fetch_site():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止跨站访问"})
            return
        if not raw_path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
            return
        if not self._check_token(query, allow_header=True):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "缺少或无效的会话令牌"})
            return

        body, err = self._read_json_body()
        if err is not None or body is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": err or "请求体无效"})
            return

        # POST /api/media/pick
        if raw_path == "/api/media/pick":
            try:
                result = studio.handle_pick_local_media()
                self._send_json(HTTPStatus.OK, result)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"导入本地文件失败：{exc}"})
            return

        # POST /api/media/load-meeting
        if raw_path == "/api/media/load-meeting":
            meeting_id = str(body.get("meeting_id") or "").strip()
            try:
                status_code, payload = studio.handle_load_meeting(meeting_id)
                self._send_json(status_code, payload)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"加载会议失败：{exc}"})
            return

        # POST /api/media/<media_id>/detect-speech
        if raw_path.startswith("/api/media/") and raw_path.endswith("/detect-speech"):
            middle = raw_path[len("/api/media/") : -len("/detect-speech")]
            if "/" in middle or not middle:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
                return
            media_id = urllib.parse.unquote(middle)
            media = studio.get_media(media_id)
            if media is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到对应的媒体资源"})
                return
            try:
                payload = studio.handle_detect_speech(media)
                self._send_json(HTTPStatus.OK, payload)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"人声检测失败：{exc}"})
            return

        # POST /api/voices/batch-enroll
        if raw_path == "/api/voices/batch-enroll":
            try:
                status_code, payload = studio.handle_batch_enroll(body)
                self._send_json(status_code, payload)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"批量提取声纹失败：{exc}"})
            return

        # POST /api/voices/verify
        if raw_path == "/api/voices/verify":
            try:
                status_code, payload = studio.handle_verify(body)
                self._send_json(status_code, payload)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"声纹试测失败：{exc}"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})

    def do_DELETE(self) -> None:
        studio = self.server.studio
        raw_path, query = self._parse_request()

        if not self._check_sec_fetch_site():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止跨站访问"})
            return
        if not raw_path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
            return
        if not self._check_token(query, allow_header=True):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "缺少或无效的会话令牌"})
            return

        body, err = self._read_json_body()
        if err is not None or body is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": err or "请求体无效"})
            return

        if raw_path == "/api/voices/sample":
            name = str(body.get("name") or (query.get("name") or [""])[0]).strip()
            sample_file = str(
                body.get("sample_file") or (query.get("sample_file") or [""])[0]
            ).strip()
            if not name or not sample_file:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "缺少 name 或 sample_file 参数"})
                return
            store = studio.get_voiceprint_store()
            res = store.remove_sample(name, sample_file)
            voices = store.list_voices()
            if not res.get("removed"):
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "未找到指定的声纹样本", "result": res, "voices": voices},
                )
                return
            self._send_json(HTTPStatus.OK, {"result": res, "voices": voices})
            return

        if raw_path == "/api/voices/person":
            name = str(body.get("name") or (query.get("name") or [""])[0]).strip()
            if not name:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "缺少 name 参数"})
                return
            store = studio.get_voiceprint_store()
            removed = store.remove(name)
            voices = store.list_voices()
            if not removed:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"花名册中未找到：{name}", "voices": voices},
                )
                return
            self._send_json(HTTPStatus.OK, {"removed": True, "name": name, "voices": voices})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})


class VoiceStudioServer:
    """团队声纹可视化标注工作台本地 HTTP 服务。"""

    def __init__(
        self,
        config: AppConfig,
        *,
        port: int = 0,
        runtime: LocalSpeechRuntime | None = None,
    ) -> None:
        self.config = config
        self._requested_port = int(port)
        self._bound_port: int = int(port)
        self.token: str = secrets.token_urlsafe(32)
        self._runtime = runtime

        self._httpd: _StudioThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._lock = threading.Lock()
        self._media_registry: dict[str, RegisteredMedia] = {}

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._bound_port}/?token={self.token}"

    @property
    def is_running(self) -> bool:
        return (
            self._httpd is not None
            and self._thread is not None
            and self._thread.is_alive()
        )

    def _get_runtime(self) -> LocalSpeechRuntime:
        return self._runtime if self._runtime is not None else get_local_speech_runtime()

    def get_voiceprint_store(self) -> VoiceprintStore:
        return VoiceprintStore(resolve_local_voices_dir(self.config))

    def start(self) -> str:
        """在后台 daemon 线程启动本地 127.0.0.1 HTTP 服务并返回完整访问 URL。"""
        with self._lock:
            if self.is_running:
                return self.url
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix="meeting-voice-studio-")
            httpd = _StudioThreadingHTTPServer(
                ("127.0.0.1", self._requested_port),
                _VoiceStudioHandler,
                self,
            )
            self._bound_port = int(httpd.server_address[1])
            self._httpd = httpd
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="meeting-voice-studio",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return self.url

    def open_browser(self) -> bool:
        """在默认浏览器中打开本地工作台地址。"""
        if not self.is_running:
            self.start()
        return bool(webbrowser.open(self.url))

    def stop(self) -> None:
        """优雅关闭 HTTP 服务并清理专属临时转码目录。"""
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            temp_dir = self._temp_dir
            self._httpd = None
            self._thread = None
            self._temp_dir = None
            self._media_registry.clear()

        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        if temp_dir is not None:
            try:
                temp_dir.cleanup()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 媒体注册与安全路径解析
    # ------------------------------------------------------------------

    def _ensure_temp_dir(self) -> Path:
        with self._lock:
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix="meeting-voice-studio-")
            return Path(self._temp_dir.name)

    def _transcode_audio_for_stream(self, src_path: Path, media_id: str) -> Path:
        """将冷门容器格式（如 mkv/avi/flac/wma）按需转为浏览器可直接播放的轻音轨 .ogg。"""
        out_path = self._ensure_temp_dir() / f"{media_id}.ogg"
        cmd = [
            str(self.config.paths.ffmpeg_path),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-c:a",
            "libopus",
            "-b:a",
            "48k",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "ogg",
            str(out_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if proc.returncode != 0 or not out_path.is_file():
            err = (proc.stderr or "").strip()[-400:]
            raise RuntimeError(f"ffmpeg 转码兼容音轨失败：{err}")
        return out_path

    def register_media_file(
        self,
        source_path: Path,
        *,
        display_name: str = "",
        meeting_id: str = "",
        duration_sec: float | None = None,
    ) -> RegisteredMedia:
        """注册媒体文件到不透明句柄表，必要时自动转轻音轨以供浏览器播放。"""
        src = Path(source_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"媒体文件不存在：{src}")

        media_id = secrets.token_urlsafe(12)
        ext = src.suffix.lower()
        transcoded_audio_only = False
        if ext in _DIRECT_VIDEO_EXTS:
            stream_path = src
            is_video = True
        elif ext in _DIRECT_AUDIO_EXTS:
            stream_path = src
            is_video = False
        else:
            stream_path = self._transcode_audio_for_stream(src, media_id)
            is_video = False
            transcoded_audio_only = True

        dur = (
            float(duration_sec)
            if duration_sec is not None and duration_sec > 0
            else _probe_duration_fallback(src, self.config)
        )
        media = RegisteredMedia(
            media_id=media_id,
            source_path=src,
            stream_path=stream_path,
            duration_sec=round(max(0.0, dur), 2),
            is_video=is_video,
            display_name=display_name or src.name,
            meeting_id=meeting_id,
            transcoded_audio_only=transcoded_audio_only,
        )
        with self._lock:
            self._media_registry[media_id] = media
        return media

    def get_media(self, media_id: str) -> RegisteredMedia | None:
        with self._lock:
            return self._media_registry.get(media_id)

    def _serialize_media(self, media: RegisteredMedia) -> dict[str, Any]:
        return {
            "media_id": media.media_id,
            "display_name": media.display_name,
            "duration_sec": media.duration_sec,
            "is_video": media.is_video,
            "transcoded_audio_only": media.transcoded_audio_only,
            "meeting_id": media.meeting_id,
            "stream_url": f"/api/media/{urllib.parse.quote(media.media_id, safe='')}/stream?token={self.token}",
        }

    def resolve_meeting_dir(self, meeting_id: str) -> Path | None:
        if not meeting_id or meeting_id.startswith("_") or meeting_id.startswith("."):
            return None
        return _resolve_safe_child(self.config.paths.records_root, meeting_id)

    def resolve_meeting_frame_path(self, meeting_id: str, filename: str) -> Path | None:
        bundle_dir = self.resolve_meeting_dir(meeting_id)
        if bundle_dir is None or not bundle_dir.is_dir():
            return None
        frames_dir = bundle_dir / "frames"
        if not frames_dir.is_dir():
            return None
        return _resolve_safe_child(frames_dir, filename)

    def resolve_voice_sample_path(self, filename: str) -> Path | None:
        samples_dir = resolve_local_voices_dir(self.config) / "samples"
        return _resolve_safe_child(samples_dir, filename)

    # ------------------------------------------------------------------
    # 业务 API 处理逻辑
    # ------------------------------------------------------------------

    def _check_speaker_model_ready(self) -> tuple[bool, Path | None, str]:
        if not is_sherpa_available():
            return (
                False,
                None,
                "未安装 sherpa-onnx，无法提取声纹。请先运行 `pip install -e \".[local-speech]\"`。",
            )
        models_dir = resolve_local_models_dir(self.config)
        emb_art = resolve_model_artifact(models_dir, "speaker_embedding")
        if emb_art is None:
            return (
                False,
                None,
                "未检测到 CAM++ 声纹模型，请先运行 `meeting-assistant speech download --only speaker`。",
            )
        return True, emb_art["model"], ""

    def build_bootstrap_payload(self) -> dict[str, Any]:
        store = self.get_voiceprint_store()
        voices = store.list_voices()

        # 合并已有花名册人名与 glossary.md 参会人员建议
        suggestions: list[str] = []
        seen_names: set[str] = set()
        for row in voices:
            n = str(row.get("name", "")).strip()
            if n and n.lower() not in seen_names:
                seen_names.add(n.lower())
                suggestions.append(n)
        for n in _extract_names_from_glossary(self.config.paths.glossary_path):
            if n.lower() not in seen_names:
                seen_names.add(n.lower())
                suggestions.append(n)

        # 扫描 records_root 下最新最多 50 个含 meta.json 且有音轨的会议目录
        meetings: list[dict[str, Any]] = []
        records_root = self.config.paths.records_root
        if records_root.is_dir():
            candidates: list[tuple[str, float, Path]] = []
            for child in records_root.iterdir():
                if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
                    continue
                if not (child / "meta.json").is_file():
                    continue
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    mtime = 0.0
                candidates.append((child.name, mtime, child))
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

            for _, _, child in candidates:
                if len(meetings) >= _MAX_MEETINGS_LIST:
                    break
                bundle = MeetingBundle(child)
                try:
                    meta = bundle.read_meta()
                except Exception:
                    continue
                audio_path = self._pick_meeting_audio_path(bundle, meta)
                if audio_path is None:
                    continue
                has_spk = bundle.chunks_dir.is_dir() and any(
                    bundle.chunks_dir.glob("spk_*.json")
                )
                meetings.append(
                    {
                        "meeting_id": child.name,
                        "title": meta.title or "",
                        "created_at": meta.created_at,
                        "duration_sec": round(float(meta.duration_sec or 0.0), 2),
                        "audio_mode": meta.audio_mode,
                        "frame_count": len(meta.frames),
                        "has_spk_data": has_spk,
                        "has_timeline": bundle.timeline_path.is_file(),
                    }
                )

        sherpa_installed = is_sherpa_available()
        models_dir = resolve_local_models_dir(self.config)
        speaker_ready = sherpa_installed and (
            resolve_model_artifact(models_dir, "speaker_embedding") is not None
        )
        vad_ready = sherpa_installed and (
            resolve_model_artifact(models_dir, "silero_vad") is not None
        )

        return {
            "voices": voices,
            "name_suggestions": suggestions,
            "meetings": meetings,
            "models": {
                "sherpa_installed": sherpa_installed,
                "sherpa_version": get_sherpa_version(),
                "speaker_embedding_ready": speaker_ready,
                "silero_vad_ready": vad_ready,
            },
            "config": {
                "voiceprint_threshold": float(self.config.local_speech.voiceprint_threshold),
                "voiceprint_min_margin": float(self.config.local_speech.voiceprint_min_margin),
            },
        }

    def _pick_meeting_audio_path(
        self,
        bundle: MeetingBundle,
        meta: Any,
    ) -> Path | None:
        """定位会议主音轨：audio_remote.opus 优先，其次 audio_mix.opus。"""
        candidates: list[Path | None] = [
            bundle.resolve_audio_path(getattr(meta.audio_files, "remote", None)),
            bundle.root / "audio_remote.opus",
            bundle.resolve_audio_path(getattr(meta.audio_files, "mix", None)),
            bundle.root / "audio_mix.opus",
        ]
        for path in candidates:
            if path is not None and path.is_file():
                resolved = path.resolve()
                if resolved.is_relative_to(bundle.root.resolve()):
                    return resolved
        return None

    def handle_pick_local_media(self) -> dict[str, Any]:
        chosen = pick_local_media_file()
        if chosen is None:
            return {"cancelled": True}
        media = self.register_media_file(chosen, display_name=chosen.name)
        return {
            "cancelled": False,
            "media": self._serialize_media(media),
        }

    def handle_load_meeting(self, meeting_id: str) -> tuple[int, dict[str, Any]]:
        bundle_dir = self.resolve_meeting_dir(meeting_id)
        if bundle_dir is None:
            return HTTPStatus.FORBIDDEN, {"error": "非法的会议目录 ID"}
        if not bundle_dir.is_dir():
            return HTTPStatus.NOT_FOUND, {"error": f"未找到会议目录：{meeting_id}"}

        bundle = MeetingBundle(bundle_dir)
        try:
            meta = bundle.read_meta()
        except FileNotFoundError:
            return HTTPStatus.NOT_FOUND, {"error": "该会议目录缺少 meta.json"}

        audio_path = self._pick_meeting_audio_path(bundle, meta)
        if audio_path is None:
            return HTTPStatus.NOT_FOUND, {"error": "该会议目录缺少可用的远端或混音音轨"}

        display_name = f"{meeting_id}（{meta.title}）" if meta.title else meeting_id
        media = self.register_media_file(
            audio_path,
            display_name=display_name,
            meeting_id=meeting_id,
            duration_sec=meta.duration_sec if meta.duration_sec > 0 else None,
        )

        frames_out: list[dict[str, Any]] = []
        frames_root = bundle.frames_dir.resolve()
        for frame in sorted(meta.frames, key=lambda f: (float(f.offset_sec), f.file)):
            fpath = bundle.resolve_frame_path(frame.file)
            if not fpath.is_file():
                continue
            resolved_f = fpath.resolve()
            if not resolved_f.is_relative_to(frames_root):
                continue
            fname = resolved_f.name
            frames_out.append(
                {
                    "offset_sec": round(float(frame.offset_sec), 2),
                    "is_mark": bool(frame.is_mark) or "_MARK" in fname.upper(),
                    "filename": fname,
                    "url": (
                        f"/api/meetings/{urllib.parse.quote(meeting_id, safe='')}"
                        f"/frames/{urllib.parse.quote(fname, safe='')}?token={self.token}"
                    ),
                }
            )

        recommendations = build_meeting_recommendations(bundle.root, self.config)
        return HTTPStatus.OK, {
            "media": self._serialize_media(media),
            "meeting": {
                "meeting_id": meeting_id,
                "title": meta.title or "",
                "duration_sec": media.duration_sec,
                "audio_file": audio_path.name,
            },
            "frames": frames_out,
            "recommendations": recommendations,
        }

    def get_or_compute_waveform(
        self,
        media: RegisteredMedia,
        *,
        num_bins: int = 1600,
    ) -> list[float]:
        cached = media.peaks_cache.get(num_bins)
        if cached is not None:
            return cached
        peaks = compute_waveform_peaks(
            media.source_path,
            self.config.paths.ffmpeg_path,
            duration_sec=media.duration_sec,
            num_bins=num_bins,
        )
        media.peaks_cache[num_bins] = peaks
        return peaks

    def handle_detect_speech(self, media: RegisteredMedia) -> dict[str, Any]:
        """使用 Silero VAD 检测人声段；未就绪时自动回退至 ffmpeg silencedetect。"""
        models_dir = resolve_local_models_dir(self.config)
        vad_ready = is_sherpa_available() and (
            resolve_model_artifact(models_dir, "silero_vad") is not None
        )
        engine = "ffmpeg_silencedetect"
        raw_segments: list[tuple[float, float]] = []

        if vad_ready:
            try:
                samples = decode_audio_float32(
                    media.source_path,
                    self.config.paths.ffmpeg_path,
                    sample_rate=16000,
                )
                raw_segments = self._get_runtime().detect_speech(
                    samples,
                    self.config,
                    pad_sec=0.2,
                    merge_gap_sec=0.8,
                    max_segment_sec=20.0,
                )
                engine = "silero_vad"
            except Exception:
                raw_segments = []

        if engine != "silero_vad":
            af = (
                f"silencedetect=noise={self.config.transcribe.mic_vad_noise_db:g}dB:"
                f"d={self.config.transcribe.mic_vad_min_silence_sec:g}"
            )
            proc = subprocess.run(
                [
                    str(self.config.paths.ffmpeg_path),
                    "-hide_banner",
                    "-i",
                    str(media.source_path),
                    "-af",
                    af,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_SUBPROCESS_FLAGS,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg silencedetect 执行失败：{(proc.stderr or '').strip()[-400:]}")
            total_dur = media.duration_sec or _probe_duration_fallback(
                media.source_path, self.config
            )
            raw_segments = extract_speech_segments_from_silencedetect(
                proc.stderr,
                total_duration=total_dur,
                pad_sec=0.2,
                merge_gap_sec=0.8,
                min_duration_sec=1.5,
                max_segment_sec=20.0,
            )

        filtered: list[dict[str, Any]] = []
        for s, e in raw_segments:
            dur = round(float(e) - float(s), 2)
            if dur < 1.5:
                continue
            recommended = 4.0 <= dur <= 15.0
            filtered.append(
                {
                    "start_sec": round(float(s), 2),
                    "end_sec": round(float(e), 2),
                    "duration_sec": dur,
                    "recommended": recommended,
                }
            )

        # 超出 80 段时优先保留推荐时长片段并按时间排序
        if len(filtered) > 80:
            filtered.sort(
                key=lambda item: (
                    0 if item["recommended"] else 1,
                    abs(item["duration_sec"] - 9.0),
                )
            )
            filtered = sorted(filtered[:80], key=lambda item: item["start_sec"])

        return {
            "engine": engine,
            "segments": filtered,
        }

    def handle_batch_enroll(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        media_id = str(body.get("media_id") or "").strip()
        media = self.get_media(media_id)
        if media is None:
            return HTTPStatus.NOT_FOUND, {"error": "未找到对应的媒体资源，请重新导入音视频或会议。"}

        items = body.get("items")
        if not isinstance(items, list) or not items:
            return HTTPStatus.BAD_REQUEST, {"error": "待入库区间清单为空，请至少添加一条标注区间。"}

        ready, emb_model_path, err_msg = self._check_speaker_model_ready()
        if not ready or emb_model_path is None:
            return HTTPStatus.BAD_REQUEST, {"error": err_msg}

        store = self.get_voiceprint_store()
        adapter = _RuntimeExtractorAdapter(self._get_runtime(), self.config)
        results: list[dict[str, Any]] = []
        ok_count = 0
        fail_count = 0

        for idx, raw_item in enumerate(items):
            if not isinstance(raw_item, dict):
                fail_count += 1
                results.append({"index": idx, "ok": False, "error": "条目格式无效"})
                continue
            name = str(raw_item.get("name") or "").strip()
            try:
                start_sec = float(raw_item.get("start_sec"))  # type: ignore[arg-type]
                end_sec = float(raw_item.get("end_sec"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                fail_count += 1
                results.append({"index": idx, "name": name, "ok": False, "error": "起止时间格式无效"})
                continue

            if not name:
                fail_count += 1
                results.append(
                    {
                        "index": idx,
                        "name": "",
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "ok": False,
                        "error": "发言人姓名不能为空",
                    }
                )
                continue
            if (
                not math.isfinite(start_sec)
                or not math.isfinite(end_sec)
                or start_sec < 0
                or (end_sec - start_sec) < 0.5
            ):
                fail_count += 1
                results.append(
                    {
                        "index": idx,
                        "name": name,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "ok": False,
                        "error": "选区时长至少需要 0.5 秒且起始时间不能为负",
                    }
                )
                continue

            try:
                info = store.enroll(
                    name,
                    media.source_path,
                    self.config.paths.ffmpeg_path,
                    emb_model_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    num_threads=self.config.local_speech.num_threads,
                    provider=self.config.local_speech.provider,
                    extractor=adapter,
                )
                ok_count += 1
                results.append(
                    {
                        "index": idx,
                        "name": info["name"],
                        "start_sec": round(start_sec, 2),
                        "end_sec": round(end_sec, 2),
                        "ok": True,
                        "sample_count": info["sample_count"],
                        "duration_sec": info["duration_sec"],
                        "sample_file": Path(info["sample_file"]).name,
                    }
                )
            except Exception as exc:
                fail_count += 1
                results.append(
                    {
                        "index": idx,
                        "name": name,
                        "start_sec": round(start_sec, 2),
                        "end_sec": round(end_sec, 2),
                        "ok": False,
                        "error": str(exc),
                    }
                )

        return HTTPStatus.OK, {
            "results": results,
            "enrolled_count": ok_count,
            "failed_count": fail_count,
            "voices": store.list_voices(),
        }

    def handle_verify(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        media_id = str(body.get("media_id") or "").strip()
        media = self.get_media(media_id)
        if media is None:
            return HTTPStatus.NOT_FOUND, {"error": "未找到对应的媒体资源，请先加载音视频。"}

        try:
            start_sec = float(body.get("start_sec"))  # type: ignore[arg-type]
            end_sec = float(body.get("end_sec"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return HTTPStatus.BAD_REQUEST, {"error": "起止时间格式无效"}

        if (
            not math.isfinite(start_sec)
            or not math.isfinite(end_sec)
            or start_sec < 0
            or (end_sec - start_sec) < 0.4
        ):
            return HTTPStatus.BAD_REQUEST, {"error": "试测选区时长至少需要 0.4 秒"}

        ready, _, err_msg = self._check_speaker_model_ready()
        if not ready:
            return HTTPStatus.BAD_REQUEST, {"error": err_msg}

        samples = decode_audio_float32(
            media.source_path,
            self.config.paths.ffmpeg_path,
            sample_rate=16000,
            start_sec=start_sec,
            duration_sec=end_sec - start_sec,
        )
        duration_sec = float(samples.size) / 16000.0
        if duration_sec < 0.4:
            return HTTPStatus.BAD_REQUEST, {
                "error": f"截取到的有效音频过短（{duration_sec:.2f}s），请拉宽选区后重试。"
            }

        emb = self._get_runtime().extract_embedding(
            samples,
            self.config,
            sample_rate=16000,
        )
        if emb.size == 0 or float(np.linalg.norm(emb)) <= 1e-12:
            return HTTPStatus.BAD_REQUEST, {
                "error": "未能从该选区提取有效声纹向量，请确认片段内包含清晰人声。"
            }

        store = self.get_voiceprint_store()
        res = store.verify_embedding(
            emb,
            threshold=self.config.local_speech.voiceprint_threshold,
            min_margin=self.config.local_speech.voiceprint_min_margin,
            top_k=5,
        )
        res["duration_sec"] = round(duration_sec, 2)
        return HTTPStatus.OK, res


__all__ = [
    "RegisteredMedia",
    "VoiceStudioServer",
    "build_meeting_recommendations",
    "compute_waveform_peaks",
    "pick_local_media_file",
]
