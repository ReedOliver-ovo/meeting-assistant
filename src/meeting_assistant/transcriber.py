"""多模态切片转写管线（含断点续传、并发调度、双协议 LLM 适配与双轨麦克风 VAD 切片）。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

from meeting_assistant.bundle import FrameEntry, MeetingBundle, MeetingMeta, _atomic_write_text
from meeting_assistant.config import (
    VALID_ASR_FUSION_MODES,
    AppConfig,
    LlmProtocol,
    get_gemini_api_key,
    redact_secret,
    resolve_local_models_dir,
    resolve_local_voices_dir,
)
from meeting_assistant.llm_client import (
    API_HTTP_TIMEOUT_MS,
    DEFAULT_GLOBAL_MAX_API_CONCURRENCY,
    INLINE_PAYLOAD_LIMIT_BYTES,
    MAX_API_RETRIES,
    NON_RETRYABLE_HTTP_CODES,
    _is_non_retryable_error,
    _resolve_api_semaphore,
    call_gemini_structured,
    call_openai_structured,
    get_global_api_semaphore,
)
from meeting_assistant.local_speech import (
    LocalAsrSegment,
    VoiceprintStore,
    WindowLocalAsrResult,
    WindowSpeakerData,
    decode_audio_float32,
    find_best_split_point,
    format_asr_draft_for_prompt,
    get_local_speech_runtime,
    is_sherpa_available,
    resolve_model_artifact,
)
from meeting_assistant.timeline_merger import (
    AbsoluteUtterance,
    ChunkResult,
    ChunkTranscription,
    MergedTimeline,
    MicTranscription,
    Utterance,
    _is_overlap_duplicate,
    _normalize_text,
    format_mmss,
    merge_and_write_timeline,
)
from meeting_assistant.video_importer import probe_media_duration

MAX_FRAMES_PER_CHUNK = 12
MIN_TAIL_CHUNK_SEC = 30.0
MIC_BATCH_MAX_WINDOW_SEC = 480.0
MIC_BATCH_MAX_INTERNAL_GAP_SEC = 90.0

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def _subprocess_no_window_flags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(frozen=True)
class _LocalSpeechCapabilities:
    local_enabled: bool
    vad_ready: bool
    speaker_ready: bool
    asr_ready: bool
    effective_mode: str


def _probe_local_speech_capabilities(
    config: AppConfig,
    *,
    fusion_mode_override: str | None = None,
    warn: bool = True,
) -> _LocalSpeechCapabilities:
    """安全探测本地语音能力（VAD / Speaker / ASR），缺失依赖或模型时优雅降级。"""
    override_clean: str | None = None
    if fusion_mode_override is not None:
        override_clean = str(fusion_mode_override).strip().lower()
        if override_clean not in VALID_ASR_FUSION_MODES:
            raise ValueError(
                f"无效的 fusion_mode={fusion_mode_override!r}："
                "仅支持 hybrid | local_asr_llm_vision | local_only | cloud_only。"
            )

    force_enable_local = override_clean in {"hybrid", "local_asr_llm_vision", "local_only"}
    local_enabled = bool(config.local_speech.enabled or force_enable_local)
    if not local_enabled:
        return _LocalSpeechCapabilities(
            local_enabled=False,
            vad_ready=False,
            speaker_ready=False,
            asr_ready=False,
            effective_mode="cloud_only",
        )

    ls = config.local_speech
    requested_mode = override_clean if override_clean is not None else ls.asr_fusion_mode
    asr_wanted = bool((ls.asr_enabled or force_enable_local) and requested_mode != "cloud_only")

    if not is_sherpa_available():
        if requested_mode == "local_only" and asr_wanted:
            raise RuntimeError(
                "当前为 local_only 离线模式，但环境未安装 sherpa-onnx。"
                "请先执行 `pip install -e \".[local-speech]\"` 并运行 `meeting-assistant speech download`。"
            )
        if warn:
            print(
                "[transcribe] 警告：已启用本地语音增强但未安装 sherpa-onnx，"
                "已平滑回退至纯云端（cloud_only）与 ffmpeg silencedetect 流程。"
            )
        return _LocalSpeechCapabilities(
            local_enabled=True,
            vad_ready=False,
            speaker_ready=False,
            asr_ready=False,
            effective_mode="cloud_only",
        )

    models_dir = resolve_local_models_dir(config)

    vad_ready = False
    if ls.vad_enabled:
        if resolve_model_artifact(models_dir, "silero_vad") is not None:
            vad_ready = True
        elif warn:
            print(
                f"[transcribe] 警告：未找到 Silero VAD 模型（目录：{models_dir}），"
                "已回退至 ffmpeg silencedetect 与固定时长切片。"
            )

    speaker_ready = False
    if ls.speaker_enabled:
        seg_ok = resolve_model_artifact(models_dir, "speaker_segmentation") is not None
        emb_ok = resolve_model_artifact(models_dir, "speaker_embedding") is not None
        if seg_ok and emb_ok:
            speaker_ready = True
        elif warn:
            print(
                f"[transcribe] 警告：说话人分离/声纹模型不完整（目录：{models_dir}），"
                "已跳过本地说话人分离与声纹聚类。"
            )

    asr_ready = False
    effective_mode = "cloud_only"
    if asr_wanted:
        asr_key = f"asr:{ls.asr_preset}"
        if resolve_model_artifact(models_dir, asr_key) is not None:
            asr_ready = True
            effective_mode = requested_mode
        else:
            if requested_mode == "local_only":
                raise RuntimeError(
                    f"当前为 local_only 离线模式，但缺少本地 ASR 模型 `{ls.asr_preset}`（目录：{models_dir}）。"
                    f"请先运行 `meeting-assistant speech download --preset {ls.asr_preset}`。"
                )
            if warn:
                print(
                    f"[transcribe] 警告：本地 ASR 模型 `{ls.asr_preset}` 尚未就绪（目录：{models_dir}），"
                    "已平滑回退至纯云端模式（cloud_only）。"
                )
            asr_ready = False
            effective_mode = "cloud_only"

    return _LocalSpeechCapabilities(
        local_enabled=True,
        vad_ready=vad_ready,
        speaker_ready=speaker_ready,
        asr_ready=asr_ready,
        effective_mode=effective_mode,
    )


def compute_chunk_window(
    index: int,
    *,
    chunk_duration_sec: float = 480.0,
    chunk_overlap_sec: float = 5.0,
) -> ChunkPlan:
    """确定性计算第 index 个固定滚动切片窗口 [i*step, i*step + chunk_duration_sec]。"""
    if index < 0:
        raise ValueError(f"切片序号不能为负数：{index}")
    dur = float(chunk_duration_sec)
    if dur <= 0:
        raise ValueError(f"切片时长必须大于 0：{chunk_duration_sec}")
    overlap = max(0.0, float(chunk_overlap_sec))
    step = max(1.0, dur - overlap)
    start = index * step
    end = start + dur
    return ChunkPlan(index=index, start_sec=round(start, 2), end_sec=round(end, 2))


def _load_cached_remote_chunk_windows(chunks_dir: Path) -> dict[int, tuple[float, float]]:
    """读取 chunks_dir 下已落盘的 remote_*.json 缓存的 (start_sec, end_sec) 窗口映射。"""
    windows: dict[int, tuple[float, float]] = {}
    if not chunks_dir.is_dir():
        return windows
    for path in chunks_dir.glob("remote_*.json"):
        try:
            cached = ChunkResult.model_validate_json(path.read_text(encoding="utf-8"))
            s = float(cached.start_sec)
            e = float(cached.end_sec)
            if e > s:
                windows[int(cached.chunk_index)] = (s, e)
        except Exception:
            continue
    return windows


def _load_cached_remote_chunk_ends(chunks_dir: Path) -> dict[int, float]:
    """读取 chunks_dir 下已落盘的 remote_*.json 缓存的 end_sec 映射。"""
    return {idx: end for idx, (_, end) in _load_cached_remote_chunk_windows(chunks_dir).items()}


def _is_remote_fully_cached(
    cached_windows: dict[int, tuple[float, float]] | None,
    duration_sec: float,
) -> bool:
    if not cached_windows or duration_sec <= 0:
        return False
    max_idx = max(cached_windows.keys())
    for idx in range(max_idx + 1):
        if idx not in cached_windows:
            return False
    first_start, _ = cached_windows[0]
    _, last_end = cached_windows[max_idx]
    return first_start <= 2.0 and last_end >= duration_sec - 2.0


def plan_chunks(
    duration_sec: float,
    *,
    chunk_duration_sec: float = 480.0,
    chunk_overlap_sec: float = 5.0,
    min_tail_sec: float = MIN_TAIL_CHUNK_SEC,
    cached_chunk_ends: dict[int, float] | None = None,
    speech_segments: list[tuple[float, float]] | None = None,
    cached_chunk_windows: dict[int, tuple[float, float]] | None = None,
) -> list[ChunkPlan]:
    """按固定时长或 VAD 停顿规划音频切片；优先沿用实时预解析缓存边界，尾片小于 min_tail_sec 时保护缓存不丢尾句。"""
    total = float(duration_sec)
    if total <= 0:
        return []
    if not cached_chunk_windows and total <= chunk_duration_sec:
        return [ChunkPlan(index=0, start_sec=0.0, end_sec=round(total, 2))]

    plans: list[ChunkPlan] = []
    start = 0.0
    idx = 0
    while start < total:
        cached_win = cached_chunk_windows.get(idx) if cached_chunk_windows else None
        if cached_win is not None:
            c_start = max(0.0, min(float(cached_win[0]), total))
            c_end = max(c_start, min(float(cached_win[1]), total))
            if c_end > c_start + 0.05:
                plans.append(
                    ChunkPlan(index=idx, start_sec=round(c_start, 2), end_sec=round(c_end, 2))
                )
                if c_end >= total - 1e-6:
                    break
                start = max(c_start + 1.0, c_end - chunk_overlap_sec)
                idx += 1
                continue

        target_end = min(start + chunk_duration_sec, total)
        if speech_segments is not None and target_end < total:
            cand_end = find_best_split_point(
                speech_segments,
                target_end,
                search_before_sec=20.0,
                search_after_sec=15.0,
                total_duration=total,
            )
            if cand_end > start + 1.0:
                end = min(cand_end, total)
            else:
                end = target_end
        else:
            end = target_end

        remaining = total - end
        if 0 < remaining < min_tail_sec:
            cached_end = cached_chunk_ends.get(idx) if cached_chunk_ends else None
            if cached_end is not None and cached_end < total - 1.0 and abs(cached_end - end) <= 2.0:
                pass
            else:
                end = total

        plans.append(ChunkPlan(index=idx, start_sec=round(start, 2), end_sec=round(end, 2)))
        if end >= total - 1e-6:
            break
        next_start = max(start + 1.0, end - chunk_overlap_sec)
        start = next_start
        idx += 1
    return plans


def select_frames_for_chunk(
    frames: list[FrameEntry],
    start_sec: float,
    end_sec: float,
    *,
    max_frames: int = MAX_FRAMES_PER_CHUNK,
) -> list[FrameEntry]:
    """筛选切片时间窗内的关键帧；若超过上限，优先保留全部 Mark 帧并均匀抽样其余帧。"""
    matched = [f for f in frames if start_sec <= f.offset_sec <= end_sec]
    matched.sort(key=lambda f: f.offset_sec)
    if len(matched) <= max_frames:
        return matched

    mark_frames = [f for f in matched if f.is_mark]
    regular_frames = [f for f in matched if not f.is_mark]

    if len(mark_frames) >= max_frames:
        indices = np.linspace(0, len(mark_frames) - 1, max_frames, dtype=int)
        chosen = [mark_frames[i] for i in sorted(set(int(x) for x in indices))]
        return sorted(chosen, key=lambda f: f.offset_sec)

    quota = max_frames - len(mark_frames)
    if quota <= 0 or not regular_frames:
        return sorted(mark_frames, key=lambda f: f.offset_sec)

    indices = np.linspace(0, len(regular_frames) - 1, min(quota, len(regular_frames)), dtype=int)
    sampled_regular = [regular_frames[i] for i in sorted(set(int(x) for x in indices))]
    combined = mark_frames + sampled_regular
    combined.sort(key=lambda f: f.offset_sec)
    return combined


def extract_speech_segments_from_silencedetect(
    stderr_text: str,
    total_duration: float,
    *,
    pad_sec: float = 0.3,
    merge_gap_sec: float = 1.5,
    min_duration_sec: float = 0.5,
    max_segment_sec: float = 180.0,
) -> list[tuple[float, float]]:
    """根据 ffmpeg silencedetect 日志提取非静音发言区间（扩边、合并短间隔、去噪、拆长段）。"""
    if total_duration <= 0:
        return []

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in stderr_text.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end:
            end_val = float(m_end.group(1))
            start_val = cur_start if cur_start is not None else 0.0
            silences.append((max(0.0, start_val), min(total_duration, end_val)))
            cur_start = None
    if cur_start is not None:
        silences.append((max(0.0, cur_start), total_duration))

    # 计算静音补集 -> 初始非静音段
    speech_raw: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in sorted(silences):
        if s_start > cursor:
            speech_raw.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if cursor < total_duration:
        speech_raw.append((cursor, total_duration))

    if not speech_raw:
        return []

    # 前后扩展 pad_sec 并合并短间隔片段
    padded = [(max(0.0, s - pad_sec), min(total_duration, e + pad_sec)) for s, e in speech_raw]
    merged: list[tuple[float, float]] = [padded[0]]
    for s, e in padded[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < merge_gap_sec:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    # 丢弃极短噪声并拆分超长段
    final_segments: list[tuple[float, float]] = []
    for s, e in merged:
        if (e - s) < min_duration_sec:
            continue
        seg_cursor = s
        while seg_cursor < e:
            seg_end = min(seg_cursor + max_segment_sec, e)
            if (seg_end - seg_cursor) >= min_duration_sec:
                final_segments.append((round(seg_cursor, 2), round(seg_end, 2)))
            seg_cursor = seg_end
    return final_segments


def group_mic_speech_windows(
    speech_segments: list[tuple[float, float]],
    *,
    max_window_sec: float = MIC_BATCH_MAX_WINDOW_SEC,
    max_internal_gap_sec: float = MIC_BATCH_MAX_INTERNAL_GAP_SEC,
) -> list[tuple[float, float]]:
    """将零碎非静音发言片段按最大静音间隔与最大窗口时长合并为麦克风转写大块。"""
    if not speech_segments:
        return []

    cleaned = sorted(
        (float(s), float(e))
        for s, e in speech_segments
        if float(e) > float(s)
    )
    if not cleaned:
        return []

    windows: list[tuple[float, float]] = []
    cur_s, cur_e = cleaned[0]
    for s, e in cleaned[1:]:
        next_e = max(cur_e, e)
        if (s - cur_e) <= max_internal_gap_sec and (next_e - cur_s) <= max_window_sec:
            cur_e = next_e
        else:
            windows.append((round(cur_s, 2), round(cur_e, 2)))
            cur_s, cur_e = s, e
    windows.append((round(cur_s, 2), round(cur_e, 2)))
    return windows


def _slice_audio_ogg(
    ffmpeg_path: Path,
    src_audio: Path,
    dst_audio: Path,
    start_sec: float,
    duration_sec: float,
) -> Path:
    cmd = [
        str(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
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
        str(dst_audio),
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
        err_tail = proc.stderr.strip()[-600:] if proc.stderr else ""
        raise RuntimeError(f"ffmpeg 切分音频失败（{dst_audio.name}）：{err_tail}")
    return dst_audio


def _load_glossary_text(glossary_path: Path) -> str:
    if glossary_path.is_file():
        return glossary_path.read_text(encoding="utf-8").strip()
    return ""


def _format_speaker_hints_for_prompt(speaker_data: WindowSpeakerData | None) -> str:
    """将单窗声纹说话人分段格式化为精简参考说明，供多模态 Prompt 对齐说话人标签。"""
    if speaker_data is None or not speaker_data.segments:
        return ""
    profile_lines: list[str] = []
    for prof in speaker_data.profiles:
        if prof.matched_name.strip():
            profile_lines.append(
                f"- `{prof.local_speaker}`：已通过声纹花名册识别为 `{prof.matched_name.strip()}`"
                f"（相似度 {prof.match_score:.2f}）"
            )
        else:
            profile_lines.append(f"- `{prof.local_speaker}`：未命中花名册（本地声纹编号）")

    # 合并连续同说话人相邻分段以压缩 Prompt 体积
    merged_turns: list[tuple[float, float, str]] = []
    for seg in speaker_data.segments:
        label = seg.matched_name.strip() or seg.local_speaker
        if merged_turns and merged_turns[-1][2] == label and (seg.rel_start_sec - merged_turns[-1][1]) <= 1.5:
            prev_s, prev_e, _ = merged_turns[-1]
            merged_turns[-1] = (prev_s, max(prev_e, seg.rel_end_sec), label)
        else:
            merged_turns.append((seg.rel_start_sec, seg.rel_end_sec, label))

    turn_lines = [
        f"  [{s:.1f}s-{e:.1f}s] {label}"
        for s, e, label in merged_turns[:80]
    ]
    parts: list[str] = []
    if profile_lines:
        parts.append("说话人声纹档案：\n" + "\n".join(profile_lines))
    if turn_lines:
        parts.append("片内相对时间说话人分段：\n" + "\n".join(turn_lines))
    return "\n".join(parts)


def _build_chunk_prompt(
    plan: ChunkPlan,
    selected_frames: list[FrameEntry],
    glossary_text: str,
    *,
    fusion_mode: str = "cloud_only",
    asr_draft: str = "",
    speaker_hints: str = "",
) -> str:
    frame_lines: list[str] = []
    for idx, frame in enumerate(selected_frames, start=1):
        rel_sec = max(0.0, frame.offset_sec - plan.start_sec)
        abs_mmss = format_mmss(frame.offset_sec)
        mark_tag = " [人工重点标记]" if frame.is_mark else ""
        frame_lines.append(
            f"  {idx}. 文件名=`{Path(frame.file).name}` | 片内相对时间={rel_sec:.1f}s "
            f"| 会议绝对时间={abs_mmss}{mark_tag}"
        )

    frames_block = "\n".join(frame_lines) if frame_lines else "  （本切片无关键帧截图）"
    glossary_block = glossary_text if glossary_text else "（无额外术语表）"

    speaker_section = ""
    if speaker_hints.strip():
        speaker_section = (
            f"\n【本地声纹说话人参考】\n{speaker_hints.strip()}\n"
            "请优先沿用上述 `SPK_xx` 或已识别的真名作为 `speaker` 字段，便于整场会议跨切片统一同一位发言人。\n"
        )

    if fusion_mode == "local_asr_llm_vision":
        draft_block = asr_draft.strip() or "（本地 ASR 未检出有效语音内容）"
        return (
            "你是一位专业的技术会议多模态校对与视觉分析专家。本次调用**不附带原始音频**，"
            "仅提供本地中文语音识别（ASR）逐字草稿与按时间排列的屏幕关键帧，请严格输出符合 JSON Schema 的结构化结果。\n\n"
            f"【当前切片信息】\n"
            f"- 切片序号：#{plan.index}\n"
            f"- 会议绝对时间段：{format_mmss(plan.start_sec)} ~ {format_mmss(plan.end_sec)} "
            f"（切片总时长约 {plan.duration_sec:.1f} 秒）\n"
            f"- 本切片随附的关键帧清单：\n{frames_block}\n\n"
            f"【团队花名册与项目专业术语表】\n{glossary_block}\n"
            f"{speaker_section}\n"
            f"【本地中文 ASR 逐字草稿（括号内为会议绝对时间）】\n{draft_block}\n\n"
            "【严格校对与视觉提取要求】\n"
            "1. 逐句保真校对：基于本地 ASR 逐字草稿补全自然中文标点，并对照屏幕关键帧与术语表精准纠正同音错别字、英文技术词、代码类名、接口名、分支名与配置项；**严禁缩写成摘要**，不要删减发言细节，也不要无中生有编造草稿中不存在的对话。\n"
            "2. 时间戳换算：`rel_start_sec` 和 `rel_end_sec` 必须是相对于当前切片起点 `0.0` 的秒数（范围 `0.0` 到 "
            f"`{plan.duration_sec:.1f}`，可由草稿绝对时间减去 `{format_mmss(plan.start_sec)}` 换算），按时间先后顺序输出。\n"
            "3. 说话人标识：优先保留草稿或声纹参考中的 `SPK_xx` 或已确认真名；仅当画面“正在讲话”提示或对话称呼能明确确认真实姓名时填写 `speaker_name_hint`，不确定必须留空字符串 `\"\"`。\n"
            "4. 屏幕事实提取：请为随附的每一张关键帧在 `screen_facts` 中生成一条记录，`frame_file` 必须与上述清单中的文件名完全一致，并在 `visible_identifiers` 中列出画面清晰可见的精确标识符列表。\n"
        )

    draft_section = ""
    if fusion_mode == "hybrid" and asr_draft.strip():
        draft_section = (
            f"\n【本地中文 ASR 逐字参考草稿（供与原音频互校）】\n{asr_draft.strip()}\n"
            "提示：上述本地中文 ASR 草稿在中文语音连续度与专有名词召回上具有高参考价值，请结合原音频、关键帧截图与术语表逐句核对，"
            "修正同音错字、补全标点与英文代码词，确保逐字完整不遗漏。\n"
        )

    return (
        "你是一位专业的技术会议多模态转写专家。请结合提供的会议音频切片与按时间排列的屏幕关键帧，"
        "严格输出符合 JSON Schema 的结构化结果。\n\n"
        f"【当前切片信息】\n"
        f"- 切片序号：#{plan.index}\n"
        f"- 会议绝对时间段：{format_mmss(plan.start_sec)} ~ {format_mmss(plan.end_sec)} "
        f"（切片总时长约 {plan.duration_sec:.1f} 秒）\n"
        f"- 本切片随附的关键帧清单：\n{frames_block}\n\n"
        f"【团队花名册与项目专业术语表】\n{glossary_block}\n"
        f"{speaker_section}"
        f"{draft_section}\n"
        "【严格转写要求】\n"
        "1. 逐句完整详尽转写音频中的中文及中英夹杂技术讨论：**严禁缩写成摘要**，不要遗漏具体方案细节、争论点、代码类名、分支名或待办讨论；遇到纯静音或无人声片段直接跳过，切勿编造幻觉文本。\n"
        "2. 时间戳精度：`rel_start_sec` 和 `rel_end_sec` 必须是相对于当前音频切片起点 `0.0` 的秒数（范围 `0.0` 到 "
        f"`{plan.duration_sec:.1f}`），按时间先后顺序输出。\n"
        "3. 说话人区分：若有本地声纹参考请优先使用对应 `SPK_xx` 或真名，否则使用 `Speaker 1`、`Speaker 2` 等保持本片内一致；仅当画面出现腾讯会议“正在讲话：XXX”提示或对话中出现明确称呼时，在 `speaker_name_hint` 填入人名线索，不确定必须留空字符串 `\"\"`，禁止猜测编造。\n"
        "4. 音画互校与屏幕事实：对照关键帧截图和术语表精准拼写代码类名、接口名、方法名、Git 分支名、数据库名、配置项与业务模块名。请为随附的每一张关键帧在 `screen_facts` 中生成一条记录，`frame_file` 必须与上述清单中的文件名完全一致，并在 `visible_identifiers` 中列出画面清晰可见的精确标识符列表。\n"
    )


def _call_gemini_structured(
    *,
    api_key: str,
    model_name: str,
    prompt_text: str,
    audio_path: Path | None = None,
    frame_items: list[tuple[str, Path]],
    schema_cls: type[ChunkTranscription] | type[MicTranscription],
    global_api_concurrency: int | None = None,
    protocol: LlmProtocol = "gemini",
    base_url: str = "",
    thinking_level: str = "",
    ffmpeg_path: Path | None = None,
) -> Any:
    """统一多模态结构化调用入口（默认走 Gemini 协议并保持单测 monkeypatch 兼容，支持 OpenAI 兼容协议与无音频图文调用）。"""
    if protocol == "openai":
        return call_openai_structured(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            thinking_level=thinking_level,
            prompt_text=prompt_text,
            audio_path=audio_path,
            frame_items=frame_items,
            schema_cls=schema_cls,
            ffmpeg_path=ffmpeg_path,
            global_api_concurrency=global_api_concurrency,
            sleep_fn=time.sleep,
        )
    return call_gemini_structured(
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        thinking_level=thinking_level,
        prompt_text=prompt_text,
        audio_path=audio_path,
        frame_items=frame_items,
        schema_cls=schema_cls,
        global_api_concurrency=global_api_concurrency,
        genai_module=genai,
        sleep_fn=time.sleep,
    )


def _build_local_chunk_result(
    *,
    plan: ChunkPlan,
    chunk_audio_path: Path,
    selected_names: list[str],
    asr_result: WindowLocalAsrResult | None,
) -> ChunkResult:
    utterances: list[Utterance] = []
    if asr_result is not None:
        for seg in asr_result.segments:
            text = seg.text.strip()
            if not text:
                continue
            speaker = seg.matched_name.strip() or seg.speaker.strip() or "Speaker 1"
            utterances.append(
                Utterance(
                    rel_start_sec=seg.rel_start_sec,
                    rel_end_sec=seg.rel_end_sec,
                    speaker=speaker,
                    speaker_name_hint="",
                    text=text,
                )
            )
    return ChunkResult(
        chunk_index=plan.index,
        start_sec=plan.start_sec,
        end_sec=plan.end_sec,
        audio_file=Path(chunk_audio_path).name,
        selected_frames=selected_names,
        utterances=utterances,
        screen_facts=[],
    )


def _build_local_mic_utterances(
    plan: ChunkPlan,
    asr_result: WindowLocalAsrResult | None,
) -> list[AbsoluteUtterance]:
    utterances: list[AbsoluteUtterance] = []
    if asr_result is None:
        return utterances
    for seg in asr_result.segments:
        text = seg.text.strip()
        if not text:
            continue
        utterances.append(
            AbsoluteUtterance(
                abs_start_sec=round(plan.start_sec + seg.rel_start_sec, 2),
                abs_end_sec=round(plan.start_sec + seg.rel_end_sec, 2),
                speaker="[我]",
                speaker_name_hint="",
                text=text,
                source="mic",
                chunk_index=plan.index,
            )
        )
    utterances.sort(key=lambda x: (x.abs_start_sec, x.abs_end_sec))
    return utterances


def _format_mic_asr_draft(
    segments: list[LocalAsrSegment],
    *,
    first_speech_start: float,
    abs_compact_start: float,
) -> str:
    lines: list[str] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        rel_s = max(0.0, seg.rel_start_sec - first_speech_start)
        rel_e = max(rel_s, seg.rel_end_sec - first_speech_start)
        abs_s = format_mmss(abs_compact_start + rel_s)
        abs_e = format_mmss(abs_compact_start + rel_e)
        lines.append(f"[{rel_s:.1f}s-{rel_e:.1f}s | {abs_s}-{abs_e}] [我]: {text}")
    return "\n".join(lines)


def _detect_mic_speech_segments(
    audio_path: Path,
    total_duration: float,
    config: AppConfig,
    *,
    caps: _LocalSpeechCapabilities,
    max_segment_sec: float,
    label: str,
) -> tuple[list[tuple[float, float]], np.ndarray | None]:
    """检测麦克风有声区间：优先使用 Silero VAD，不可用或失败时回退至 ffmpeg silencedetect。"""
    samples: np.ndarray | None = None
    if caps.vad_ready:
        try:
            samples = decode_audio_float32(audio_path, config.paths.ffmpeg_path)
            segs = get_local_speech_runtime().detect_speech(
                samples,
                config,
                pad_sec=0.3,
                merge_gap_sec=config.transcribe.mic_merge_gap_sec,
                max_segment_sec=max_segment_sec,
            )
            return segs, samples
        except Exception as exc:
            print(f"[transcribe] 警告：{label} Silero VAD 执行失败，回退至 ffmpeg silencedetect：{exc}")
            samples = None

    af = (
        f"silencedetect=noise={config.transcribe.mic_vad_noise_db:g}dB:"
        f"d={config.transcribe.mic_vad_min_silence_sec:g}"
    )
    proc = subprocess.run(
        [
            str(config.paths.ffmpeg_path),
            "-hide_banner",
            "-i",
            str(audio_path),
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
        creationflags=_subprocess_no_window_flags(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{label} silencedetect 执行失败：{proc.stderr.strip()[-500:]}")

    segs = extract_speech_segments_from_silencedetect(
        proc.stderr,
        total_duration=total_duration,
        pad_sec=0.3,
        merge_gap_sec=config.transcribe.mic_merge_gap_sec,
        min_duration_sec=0.5,
        max_segment_sec=max_segment_sec,
    )
    return segs, samples


def transcribe_live_remote_window(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    frames: list[FrameEntry],
    chunk_audio_path: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
    fusion_mode: str | None = None,
    force: bool = False,
    _caps: _LocalSpeechCapabilities | None = None,
) -> ChunkResult:
    """对已准备好的单窗口远端音频与关键帧执行本地语音增强 + 多模态转写并原子写入 remote_XXX.json。"""
    bundle.ensure_dirs()
    caps = (
        _caps
        if _caps is not None
        else _probe_local_speech_capabilities(config, fusion_mode_override=fusion_mode)
    )
    effective_mode = caps.effective_mode

    selected_frames = select_frames_for_chunk(frames, plan.start_sec, plan.end_sec)
    attached_frames: list[FrameEntry] = []
    frame_items: list[tuple[str, Path]] = []
    selected_names: list[str] = []
    for frame in selected_frames:
        fpath = bundle.resolve_frame_path(frame.file)
        if not fpath.is_file():
            continue
        attached_frames.append(frame)
        attach_idx = len(attached_frames)
        fname = Path(frame.file).name
        rel_sec = max(0.0, frame.offset_sec - plan.start_sec)
        caption = (
            f"[关键帧 #{attach_idx} | 文件名: {fname} | 片内相对时间: {rel_sec:.1f}s "
            f"| 会议绝对时间: {format_mmss(frame.offset_sec)}]"
        )
        frame_items.append((caption, fpath))
        selected_names.append(fname)

    # 单次解码当前窗口 16kHz float32 PCM，供方案 B 与方案 C 共享
    window_samples: np.ndarray | None = None

    def _get_window_samples() -> np.ndarray:
        nonlocal window_samples
        if window_samples is None:
            window_samples = decode_audio_float32(chunk_audio_path, config.paths.ffmpeg_path)
        return window_samples

    # 方案 B：单窗声纹提取与说话人分离（支持 chunks/spk_XXX.json 缓存复用）
    speaker_data: WindowSpeakerData | None = None
    if caps.speaker_ready:
        spk_cache_path = bundle.chunks_dir / f"spk_{plan.index:03d}.json"
        if not force and spk_cache_path.is_file():
            try:
                cached_spk = WindowSpeakerData.model_validate_json(
                    spk_cache_path.read_text(encoding="utf-8")
                )
                if (
                    abs(cached_spk.start_sec - plan.start_sec) <= 2.0
                    and abs(cached_spk.end_sec - plan.end_sec) <= 2.0
                ):
                    speaker_data = cached_spk
            except Exception:
                speaker_data = None
        if speaker_data is None:
            try:
                samples = _get_window_samples()
                voice_store = VoiceprintStore(resolve_local_voices_dir(config))
                speaker_data = get_local_speech_runtime().diarize_window(
                    samples,
                    config,
                    chunk_index=plan.index,
                    start_sec=plan.start_sec,
                    end_sec=plan.end_sec,
                    voiceprint_store=voice_store,
                )
                _atomic_write_text(spk_cache_path, speaker_data.model_dump_json(indent=2))
            except Exception as exc:
                print(f"[transcribe] 警告：切片 #{plan.index} 说话人分离失败，已跳过：{exc}")
                speaker_data = None

    # 方案 C：本地离线 ASR 草稿（支持 chunks/asr_remote_XXX.json 缓存复用）
    asr_result: WindowLocalAsrResult | None = None
    if effective_mode in {"hybrid", "local_asr_llm_vision", "local_only"}:
        chosen_preset = config.local_speech.asr_preset
        asr_cache_path = bundle.chunks_dir / f"asr_remote_{plan.index:03d}.json"
        if not force and asr_cache_path.is_file():
            try:
                cached_asr = WindowLocalAsrResult.model_validate_json(
                    asr_cache_path.read_text(encoding="utf-8")
                )
                if (
                    abs(cached_asr.start_sec - plan.start_sec) <= 2.0
                    and abs(cached_asr.end_sec - plan.end_sec) <= 2.0
                    and cached_asr.preset == chosen_preset
                ):
                    asr_result = cached_asr
            except Exception:
                asr_result = None

        if asr_result is None:
            try:
                samples = _get_window_samples()
                asr_segments_in: list[tuple[Any, ...]] = []
                if speaker_data is not None and speaker_data.segments:
                    asr_segments_in = [
                        (seg.rel_start_sec, seg.rel_end_sec, seg.local_speaker, seg.matched_name)
                        for seg in speaker_data.segments
                    ]
                elif caps.vad_ready:
                    vad_segs = get_local_speech_runtime().detect_speech(
                        samples,
                        config,
                        pad_sec=0.25,
                        merge_gap_sec=0.8,
                        max_segment_sec=25.0,
                    )
                    asr_segments_in = [(s, e, "SPK_00", "") for s, e in vad_segs]
                else:
                    dur = float(samples.size) / 16000.0 if samples.size > 0 else plan.duration_sec
                    if dur > 0.05:
                        asr_segments_in = [(0.0, dur, "SPK_00", "")]

                asr_result = get_local_speech_runtime().transcribe_window(
                    samples,
                    asr_segments_in,
                    config,
                    chunk_index=plan.index,
                    start_sec=plan.start_sec,
                    end_sec=plan.end_sec,
                    glossary_text=glossary_text,
                    preset=chosen_preset,
                )
                _atomic_write_text(asr_cache_path, asr_result.model_dump_json(indent=2))
            except Exception as exc:
                if effective_mode == "local_only":
                    raise RuntimeError(
                        f"本地 ASR（{chosen_preset}）转写切片 #{plan.index} 失败：{exc}"
                    ) from exc
                print(
                    f"[transcribe] 警告：切片 #{plan.index} 本地 ASR 失败，"
                    f"已平滑回退至纯云端模式（cloud_only）：{exc}"
                )
                asr_result = None
                effective_mode = "cloud_only"

    cache_path = bundle.chunks_dir / f"remote_{plan.index:03d}.json"

    # 模式 C3：local_only 完全离线，零云端调用
    if effective_mode == "local_only":
        result = _build_local_chunk_result(
            plan=plan,
            chunk_audio_path=chunk_audio_path,
            selected_names=selected_names,
            asr_result=asr_result,
        )
        _atomic_write_text(cache_path, result.model_dump_json(indent=2))
        print(
            f"[transcribe] 切片 #{plan.index} 本地离线转写完成（{config.local_speech.asr_preset}）："
            f"发言 {len(result.utterances)} 段 -> {cache_path.name}"
        )
        return result

    speaker_hints = _format_speaker_hints_for_prompt(speaker_data)
    asr_draft = (
        format_asr_draft_for_prompt(asr_result.segments, window_start_sec=plan.start_sec)
        if asr_result is not None
        else ""
    )

    prompt = _build_chunk_prompt(
        plan,
        attached_frames,
        glossary_text,
        fusion_mode=effective_mode,
        asr_draft=asr_draft,
        speaker_hints=speaker_hints,
    )
    upload_audio: Path | None = None if effective_mode == "local_asr_llm_vision" else chunk_audio_path
    mode_tag = f"，模式 {effective_mode}" if caps.local_enabled else ""
    print(
        f"[transcribe] 开始转写切片 #{plan.index} "
        f"({format_mmss(plan.start_sec)}~{format_mmss(plan.end_sec)}，"
        f"关键帧 {len(frame_items)} 张，协议 {config.llm.api_protocol}，"
        f"模型 {config.transcribe.transcribe_model}{mode_tag})..."
    )

    try:
        transcription: ChunkTranscription = _call_gemini_structured(
            api_key=api_key,
            model_name=config.transcribe.transcribe_model,
            prompt_text=prompt,
            audio_path=upload_audio,
            frame_items=frame_items,
            schema_cls=ChunkTranscription,
            global_api_concurrency=config.transcribe.global_max_api_concurrency,
            protocol=config.llm.api_protocol,
            base_url=config.llm.base_url,
            thinking_level=config.transcribe.transcribe_thinking_level,
            ffmpeg_path=config.paths.ffmpeg_path,
        )
    except Exception as exc:
        if (
            effective_mode in {"hybrid", "local_asr_llm_vision"}
            and config.local_speech.offline_fallback
            and asr_result is not None
            and len(asr_result.segments) > 0
        ):
            safe_err = redact_secret(str(exc), api_key)
            print(
                f"[transcribe] 警告：切片 #{plan.index} 云端调用失败，已启用 offline_fallback "
                f"降级使用本地 ASR 结果（{len(asr_result.segments)} 段）：{safe_err}"
            )
            result = _build_local_chunk_result(
                plan=plan,
                chunk_audio_path=chunk_audio_path,
                selected_names=selected_names,
                asr_result=asr_result,
            )
            _atomic_write_text(cache_path, result.model_dump_json(indent=2))
            return result
        raise

    result = ChunkResult(
        chunk_index=plan.index,
        start_sec=plan.start_sec,
        end_sec=plan.end_sec,
        audio_file=Path(chunk_audio_path).name,
        selected_frames=selected_names,
        utterances=transcription.utterances,
        screen_facts=transcription.screen_facts,
    )
    _atomic_write_text(cache_path, result.model_dump_json(indent=2))
    print(
        f"[transcribe] 切片 #{plan.index} 完成：发言 {len(result.utterances)} 段，"
        f"画面事实 {len(result.screen_facts)} 条 -> {cache_path.name}"
    )
    return result


def _is_remote_cache_valid(cached: ChunkResult, plan: ChunkPlan) -> bool:
    return (
        abs(cached.start_sec - plan.start_sec) <= 2.0
        and cached.end_sec >= plan.end_sec - 2.0
        and abs(cached.end_sec - plan.end_sec) <= 2.0
    )


def _transcribe_single_chunk(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    meta: MeetingMeta,
    src_audio: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
    force: bool,
    fusion_mode: str | None = None,
    caps: _LocalSpeechCapabilities | None = None,
) -> ChunkResult:
    cache_path = bundle.chunks_dir / f"remote_{plan.index:03d}.json"
    if not force and cache_path.is_file():
        try:
            cached = ChunkResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
            if _is_remote_cache_valid(cached, plan):
                print(f"[transcribe] 切片 #{plan.index} 已存在缓存，直接复用：{cache_path.name}")
                return cached
            print(
                f"[transcribe] 切片 #{plan.index} 缓存窗口与目标不一致"
                f"（{cached.start_sec:.1f}~{cached.end_sec:.1f}s vs {plan.start_sec:.1f}~{plan.end_sec:.1f}s），重新转写。"
            )
        except Exception:
            pass

    chunk_audio_name = f"audio_chunk_{plan.index:03d}.ogg"
    chunk_audio_path = bundle.chunks_dir / chunk_audio_name
    if force or not chunk_audio_path.is_file() or chunk_audio_path.stat().st_size == 0:
        _slice_audio_ogg(
            config.paths.ffmpeg_path,
            src_audio,
            chunk_audio_path,
            plan.start_sec,
            plan.duration_sec,
        )

    return transcribe_live_remote_window(
        plan=plan,
        bundle=bundle,
        frames=meta.frames,
        chunk_audio_path=chunk_audio_path,
        glossary_text=glossary_text,
        config=config,
        api_key=api_key,
        fusion_mode=fusion_mode,
        force=force,
        _caps=caps,
    )


def transcribe_live_mic_window(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    window_audio_path: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
    fusion_mode: str | None = None,
    force: bool = False,
    _caps: _LocalSpeechCapabilities | None = None,
) -> list[AbsoluteUtterance]:
    """对单窗口麦克风音频先执行 VAD；全静音零 API 落盘，有声则按融合模式转写写入 mic_window_XXX.json。"""
    bundle.ensure_dirs()
    caps = (
        _caps
        if _caps is not None
        else _probe_local_speech_capabilities(config, fusion_mode_override=fusion_mode)
    )
    effective_mode = caps.effective_mode
    window_dur = max(0.1, plan.duration_sec)
    cache_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}.json"

    segments, mic_samples = _detect_mic_speech_segments(
        window_audio_path,
        window_dur,
        config,
        caps=caps,
        max_segment_sec=max(180.0, window_dur),
        label=f"麦克风窗口 #{plan.index}",
    )

    if not segments:
        payload = {
            "window_index": plan.index,
            "start_sec": round(plan.start_sec, 2),
            "end_sec": round(plan.end_sec, 2),
            "audio_file": Path(window_audio_path).name,
            "speech_start_sec": None,
            "speech_end_sec": None,
            "utterances": [],
        }
        _atomic_write_text(cache_path, json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"[transcribe] 麦克风窗口 #{plan.index} 无有效语音，跳过 API 调用 -> {cache_path.name}")
        return []

    first_speech_start = max(0.0, min(s for s, _ in segments))
    last_speech_end = min(window_dur, max(e for _, e in segments))
    compact_dur = max(0.1, last_speech_end - first_speech_start)
    abs_compact_start = plan.start_sec + first_speech_start
    abs_compact_end = plan.start_sec + last_speech_end

    # 本地麦克风 ASR（供 hybrid / local_asr_llm_vision / local_only 使用，支持缓存复用）
    mic_asr_result: WindowLocalAsrResult | None = None
    if effective_mode in {"hybrid", "local_asr_llm_vision", "local_only"}:
        chosen_preset = config.local_speech.asr_preset
        asr_mic_cache = bundle.chunks_dir / f"asr_mic_{plan.index:03d}.json"
        if not force and asr_mic_cache.is_file():
            try:
                cached_asr = WindowLocalAsrResult.model_validate_json(
                    asr_mic_cache.read_text(encoding="utf-8")
                )
                if (
                    abs(cached_asr.start_sec - plan.start_sec) <= 2.0
                    and abs(cached_asr.end_sec - plan.end_sec) <= 2.0
                    and cached_asr.preset == chosen_preset
                ):
                    mic_asr_result = cached_asr
            except Exception:
                mic_asr_result = None

        if mic_asr_result is None:
            try:
                if mic_samples is None:
                    mic_samples = decode_audio_float32(window_audio_path, config.paths.ffmpeg_path)
                mic_asr_result = get_local_speech_runtime().transcribe_window(
                    mic_samples,
                    [(s, e, "[我]", "") for s, e in segments],
                    config,
                    chunk_index=plan.index,
                    start_sec=plan.start_sec,
                    end_sec=plan.end_sec,
                    glossary_text=glossary_text,
                    preset=chosen_preset,
                )
                _atomic_write_text(asr_mic_cache, mic_asr_result.model_dump_json(indent=2))
            except Exception as exc:
                if effective_mode == "local_only":
                    raise RuntimeError(
                        f"本地 ASR（{chosen_preset}）转写麦克风窗口 #{plan.index} 失败：{exc}"
                    ) from exc
                print(
                    f"[transcribe] 警告：麦克风窗口 #{plan.index} 本地 ASR 失败，"
                    f"已平滑回退至纯云端模式（cloud_only）：{exc}"
                )
                mic_asr_result = None
                effective_mode = "cloud_only"

    # 模式 C3：local_only 零云端调用
    if effective_mode == "local_only":
        window_utterances = _build_local_mic_utterances(plan, mic_asr_result)
        payload = {
            "window_index": plan.index,
            "start_sec": round(plan.start_sec, 2),
            "end_sec": round(plan.end_sec, 2),
            "audio_file": Path(window_audio_path).name,
            "speech_start_sec": round(abs_compact_start, 2),
            "speech_end_sec": round(abs_compact_end, 2),
            "utterances": [u.model_dump() for u in window_utterances],
        }
        _atomic_write_text(cache_path, json.dumps(payload, ensure_ascii=False, indent=2))
        print(
            f"[transcribe] 麦克风窗口 #{plan.index} 本地离线转写完成："
            f"发言 {len(window_utterances)} 段 -> {cache_path.name}"
        )
        return window_utterances

    # 仅在需要上传音频时（hybrid / cloud_only）裁剪紧凑音频切片
    if effective_mode == "local_asr_llm_vision":
        compact_audio_path = Path(window_audio_path)
    elif first_speech_start > 0.2 or (window_dur - last_speech_end) > 0.2:
        compact_audio_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}_speech.ogg"
        _slice_audio_ogg(
            config.paths.ffmpeg_path,
            window_audio_path,
            compact_audio_path,
            first_speech_start,
            compact_dur,
        )
    else:
        compact_audio_path = Path(window_audio_path)

    glossary_block = glossary_text if glossary_text else "（无额外术语表）"
    mic_draft = (
        _format_mic_asr_draft(
            mic_asr_result.segments,
            first_speech_start=first_speech_start,
            abs_compact_start=abs_compact_start,
        )
        if mic_asr_result is not None and mic_asr_result.segments
        else ""
    )

    if effective_mode == "local_asr_llm_vision":
        if not mic_draft:
            window_utterances = []
            payload = {
                "window_index": plan.index,
                "start_sec": round(plan.start_sec, 2),
                "end_sec": round(plan.end_sec, 2),
                "audio_file": compact_audio_path.name,
                "speech_start_sec": round(abs_compact_start, 2),
                "speech_end_sec": round(abs_compact_end, 2),
                "utterances": [],
            }
            _atomic_write_text(cache_path, json.dumps(payload, ensure_ascii=False, indent=2))
            return []
        prompt = (
            "以下是会议录制者本人的独立麦克风本地中文 ASR 逐字草稿（本次**不附带原始音频**）。"
            "请结合参考术语表补全标点、纠正同音错别字与英文技术词，保持逐句完整，严禁缩写或编造内容。\n"
            f"片内相对时间范围：0.0 ~ {compact_dur:.1f} 秒"
            f"（对应会议绝对时间 {format_mmss(abs_compact_start)} ~ {format_mmss(abs_compact_end)}），"
            "请沿用草稿中的相对秒数输出 `rel_start_sec` 与 `rel_end_sec`。\n\n"
            f"【参考术语表】\n{glossary_block}\n\n"
            f"【本地麦克风中文 ASR 草稿】\n{mic_draft}\n"
        )
        upload_mic_audio: Path | None = None
    else:
        draft_block = (
            f"\n【本地麦克风中文 ASR 参考草稿】\n{mic_draft}\n"
            "请对照音频与术语表互校标点、同音字与技术专有名词。\n"
            if (effective_mode == "hybrid" and mic_draft)
            else ""
        )
        prompt = (
            "以下是会议录制者本人的独立麦克风语音片段（可能包含多段发言与中间静音停顿）。"
            "请逐句完整转写所有中文及中英夹杂技术讨论，"
            "严禁缩写，跳过纯静音、呼吸声与按键噪声，切勿编造幻觉文本。\n"
            f"片内相对时间范围：0.0 ~ {compact_dur:.1f} 秒"
            f"（对应会议绝对时间 {format_mmss(abs_compact_start)} ~ {format_mmss(abs_compact_end)}）。\n\n"
            f"【参考术语表】\n{glossary_block}\n"
            f"{draft_block}"
        )
        upload_mic_audio = compact_audio_path

    print(
        f"[transcribe] 开始转写麦克风窗口 #{plan.index} "
        f"({format_mmss(abs_compact_start)}~{format_mmss(abs_compact_end)}，紧凑时长 {compact_dur:.1f}s)..."
    )
    try:
        mic_res: MicTranscription = _call_gemini_structured(
            api_key=api_key,
            model_name=config.transcribe.transcribe_model,
            prompt_text=prompt,
            audio_path=upload_mic_audio,
            frame_items=[],
            schema_cls=MicTranscription,
            global_api_concurrency=config.transcribe.global_max_api_concurrency,
            protocol=config.llm.api_protocol,
            base_url=config.llm.base_url,
            thinking_level=config.transcribe.transcribe_thinking_level,
            ffmpeg_path=config.paths.ffmpeg_path,
        )
        window_utterances = []
        for u in mic_res.utterances:
            text = u.text.strip()
            if not text:
                continue
            rel_s = max(0.0, min(float(u.rel_start_sec), compact_dur))
            rel_e = max(rel_s, min(float(u.rel_end_sec), compact_dur + 0.5))
            window_utterances.append(
                AbsoluteUtterance(
                    abs_start_sec=round(abs_compact_start + rel_s, 2),
                    abs_end_sec=round(abs_compact_start + rel_e, 2),
                    speaker="[我]",
                    speaker_name_hint="",
                    text=text,
                    source="mic",
                    chunk_index=plan.index,
                )
            )
        window_utterances.sort(key=lambda x: (x.abs_start_sec, x.abs_end_sec))
    except Exception as exc:
        if (
            effective_mode in {"hybrid", "local_asr_llm_vision"}
            and config.local_speech.offline_fallback
            and mic_asr_result is not None
            and len(mic_asr_result.segments) > 0
        ):
            safe_err = redact_secret(str(exc), api_key)
            print(
                f"[transcribe] 警告：麦克风窗口 #{plan.index} 云端调用失败，已启用 offline_fallback "
                f"降级使用本地麦克风 ASR 结果（{len(mic_asr_result.segments)} 段）：{safe_err}"
            )
            window_utterances = _build_local_mic_utterances(plan, mic_asr_result)
        else:
            raise

    payload = {
        "window_index": plan.index,
        "start_sec": round(plan.start_sec, 2),
        "end_sec": round(plan.end_sec, 2),
        "audio_file": compact_audio_path.name,
        "speech_start_sec": round(abs_compact_start, 2),
        "speech_end_sec": round(abs_compact_end, 2),
        "utterances": [u.model_dump() for u in window_utterances],
    }
    _atomic_write_text(cache_path, json.dumps(payload, ensure_ascii=False, indent=2))
    print(
        f"[transcribe] 麦克风窗口 #{plan.index} 完成：发言 {len(window_utterances)} 段 -> {cache_path.name}"
    )
    return window_utterances


def _load_mic_window_cache(cache_path: Path, plan: ChunkPlan) -> list[AbsoluteUtterance] | None:
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        cached_start = float(raw.get("start_sec", -1e9))
        cached_end = float(raw.get("end_sec", -1e9))
        if (
            abs(cached_start - plan.start_sec) <= 2.0
            and cached_end >= plan.end_sec - 2.0
            and abs(cached_end - plan.end_sec) <= 2.0
        ):
            raw_utts = raw.get("utterances", [])
            return [AbsoluteUtterance.model_validate(item) for item in raw_utts]
    except Exception:
        return None
    return None


def _transcribe_single_mic_window(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    mic_audio: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
    force: bool,
    fusion_mode: str | None = None,
    caps: _LocalSpeechCapabilities | None = None,
) -> tuple[ChunkPlan, list[AbsoluteUtterance]]:
    cache_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}.json"
    if not force:
        cached = _load_mic_window_cache(cache_path, plan)
        if cached is not None:
            print(f"[transcribe] 麦克风窗口 #{plan.index} 已存在缓存，直接复用：{cache_path.name}")
            return (plan, cached)

    window_audio_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}.ogg"
    if force or not window_audio_path.is_file() or window_audio_path.stat().st_size == 0:
        _slice_audio_ogg(
            config.paths.ffmpeg_path,
            mic_audio,
            window_audio_path,
            plan.start_sec,
            plan.duration_sec,
        )

    utts = transcribe_live_mic_window(
        plan=plan,
        bundle=bundle,
        window_audio_path=window_audio_path,
        glossary_text=glossary_text,
        config=config,
        api_key=api_key,
        fusion_mode=fusion_mode,
        force=force,
        _caps=caps,
    )
    return (plan, utts)


def _merge_mic_window_utterances(
    window_results: list[tuple[ChunkPlan, list[AbsoluteUtterance]]],
) -> list[AbsoluteUtterance]:
    """按窗口顺序合并麦克风发言并在相邻 5 秒重叠区内去重。"""
    sorted_windows = sorted(window_results, key=lambda item: (item[0].index, item[0].start_sec))
    merged: list[AbsoluteUtterance] = []
    prev_end: float | None = None
    prev_index: int | None = None

    for plan, utts in sorted_windows:
        sorted_utts = sorted(utts, key=lambda u: (u.abs_start_sec, u.abs_end_sec))
        for cand in sorted_utts:
            if not cand.text.strip() or not _normalize_text(cand.text):
                continue
            if (
                prev_end is not None
                and prev_index is not None
                and plan.start_sec < prev_end
                and cand.abs_start_sec <= prev_end + 1.5
            ):
                dup_idx: int | None = None
                for idx in range(len(merged) - 1, -1, -1):
                    prev_u = merged[idx]
                    if prev_u.chunk_index != prev_index:
                        continue
                    if prev_u.abs_end_sec < plan.start_sec - 2.0:
                        break
                    if _is_overlap_duplicate(prev_u, cand):
                        dup_idx = idx
                        break
                if dup_idx is not None:
                    prev_u = merged[dup_idx]
                    if (
                        len(_normalize_text(cand.text)) > len(_normalize_text(prev_u.text)) * 1.15
                        and abs(cand.abs_start_sec - prev_u.abs_start_sec) <= 2.5
                    ):
                        merged[dup_idx] = cand
                    continue
            merged.append(cand)
        prev_end = plan.end_sec
        prev_index = plan.index

    merged.sort(key=lambda u: (u.abs_start_sec, u.abs_end_sec))
    return merged


def _transcribe_mic_batch(
    *,
    batch_index: int,
    batch_start: float,
    batch_end: float,
    bundle: MeetingBundle,
    mic_audio: Path,
    glossary_block: str,
    config: AppConfig,
    api_key: str,
    force: bool,
) -> list[AbsoluteUtterance]:
    """转写单个麦克风大块，支持独立按块缓存断点续传。"""
    batch_cache_path = bundle.chunks_dir / f"mic_batch_{batch_index:03d}.json"
    if not force and batch_cache_path.is_file():
        raw = json.loads(batch_cache_path.read_text(encoding="utf-8"))
        raw_utts = raw.get("utterances", []) if isinstance(raw, dict) else raw
        print(f"[transcribe] 麦克风大块 #{batch_index} 已存在缓存，直接复用：{batch_cache_path.name}")
        return [AbsoluteUtterance.model_validate(item) for item in raw_utts]

    batch_dur = max(0.1, batch_end - batch_start)
    batch_audio_name = f"mic_batch_{batch_index:03d}.ogg"
    batch_audio = bundle.chunks_dir / batch_audio_name
    if force or not batch_audio.is_file() or batch_audio.stat().st_size == 0:
        _slice_audio_ogg(config.paths.ffmpeg_path, mic_audio, batch_audio, batch_start, batch_dur)

    prompt = (
        "以下是会议录制者本人的独立麦克风语音片段（可能包含多段发言与中间静音停顿）。"
        "请逐句完整转写所有中文及中英夹杂技术讨论，"
        "严禁缩写，跳过纯静音、呼吸声与按键噪声，切勿编造幻觉文本。\n"
        f"片内相对时间范围：0.0 ~ {batch_dur:.1f} 秒"
        f"（对应会议绝对时间 {format_mmss(batch_start)} ~ {format_mmss(batch_end)}）。\n\n"
        f"【参考术语表】\n{glossary_block}\n"
    )
    print(
        f"[transcribe] 开始转写麦克风大块 #{batch_index} "
        f"({format_mmss(batch_start)}~{format_mmss(batch_end)}，时长 {batch_dur:.1f}s)..."
    )
    mic_res: MicTranscription = _call_gemini_structured(
        api_key=api_key,
        model_name=config.transcribe.transcribe_model,
        prompt_text=prompt,
        audio_path=batch_audio,
        frame_items=[],
        schema_cls=MicTranscription,
        global_api_concurrency=config.transcribe.global_max_api_concurrency,
        protocol=config.llm.api_protocol,
        base_url=config.llm.base_url,
        thinking_level=config.transcribe.transcribe_thinking_level,
        ffmpeg_path=config.paths.ffmpeg_path,
    )

    batch_utterances: list[AbsoluteUtterance] = []
    for u in mic_res.utterances:
        text = u.text.strip()
        if not text:
            continue
        rel_s = max(0.0, min(float(u.rel_start_sec), batch_dur))
        rel_e = max(rel_s, min(float(u.rel_end_sec), batch_dur + 0.5))
        batch_utterances.append(
            AbsoluteUtterance(
                abs_start_sec=round(batch_start + rel_s, 2),
                abs_end_sec=round(batch_start + rel_e, 2),
                speaker="[我]",
                speaker_name_hint="",
                text=text,
                source="mic",
                chunk_index=batch_index,
            )
        )
    batch_utterances.sort(key=lambda x: (x.abs_start_sec, x.abs_end_sec))

    payload = {
        "batch_index": batch_index,
        "start_sec": round(batch_start, 2),
        "end_sec": round(batch_end, 2),
        "audio_file": batch_audio_name,
        "utterances": [u.model_dump() for u in batch_utterances],
    }
    _atomic_write_text(
        batch_cache_path,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    print(
        f"[transcribe] 麦克风大块 #{batch_index} 完成：发言 {len(batch_utterances)} 段 -> {batch_cache_path.name}"
    )
    return batch_utterances


def _transcribe_mic_track(
    *,
    bundle: MeetingBundle,
    mic_audio: Path,
    total_duration: float,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
    force: bool,
    plans: list[ChunkPlan] | None = None,
    fusion_mode: str | None = None,
    caps: _LocalSpeechCapabilities | None = None,
) -> list[AbsoluteUtterance]:
    """双轨模式下转写麦克风独立轨：优先无缝复用实时 mic_window_*.json 缓存，兼容旧 mic_batch_*.json 路径。"""
    resolved_caps = (
        caps
        if caps is not None
        else _probe_local_speech_capabilities(config, fusion_mode_override=fusion_mode)
    )
    cache_path = bundle.chunks_dir / "mic_segments.json"
    if not force and cache_path.is_file():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[transcribe] 麦克风轨已存在缓存，直接复用：{cache_path.name}")
        return [AbsoluteUtterance.model_validate(item) for item in raw]

    has_mic_window_cache = any(bundle.chunks_dir.glob("mic_window_*.json"))
    has_mic_batch_cache = any(bundle.chunks_dir.glob("mic_batch_*.json"))
    use_window_mode = bool(plans) and (has_mic_window_cache or not has_mic_batch_cache)

    if use_window_mode and plans:
        window_results: list[tuple[ChunkPlan, list[AbsoluteUtterance]]] = []
        max_workers = max(1, min(config.transcribe.max_concurrency, len(plans)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _transcribe_single_mic_window,
                    plan=plan,
                    bundle=bundle,
                    mic_audio=mic_audio,
                    glossary_text=glossary_text,
                    config=config,
                    api_key=api_key,
                    force=force,
                    fusion_mode=fusion_mode,
                    caps=resolved_caps,
                ): plan
                for plan in plans
            }
            for fut in as_completed(futures):
                window_results.append(fut.result())

        all_mic_utterances = _merge_mic_window_utterances(window_results)
        _atomic_write_text(
            cache_path,
            json.dumps([u.model_dump() for u in all_mic_utterances], ensure_ascii=False, indent=2),
        )
        return all_mic_utterances

    print("[transcribe] 双轨模式：正在检测麦克风非静音发言区间...")
    segments, _ = _detect_mic_speech_segments(
        mic_audio,
        total_duration,
        config,
        caps=resolved_caps,
        max_segment_sec=180.0,
        label="麦克风整轨",
    )
    windows = group_mic_speech_windows(segments)
    print(
        f"[transcribe] 检测到麦克风有效发言区间 {len(segments)} 段，"
        f"合并为 {len(windows)} 个转写大块。"
    )

    glossary_block = glossary_text if glossary_text else "（无额外术语表）"
    all_mic_utterances = []

    if windows:
        max_workers = max(1, min(config.transcribe.max_concurrency, len(windows)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _transcribe_mic_batch,
                    batch_index=idx,
                    batch_start=win_start,
                    batch_end=win_end,
                    bundle=bundle,
                    mic_audio=mic_audio,
                    glossary_block=glossary_block,
                    config=config,
                    api_key=api_key,
                    force=force,
                ): idx
                for idx, (win_start, win_end) in enumerate(windows)
            }
            for fut in as_completed(futures):
                all_mic_utterances.extend(fut.result())

    all_mic_utterances.sort(key=lambda x: (x.abs_start_sec, x.abs_end_sec))
    _atomic_write_text(
        cache_path,
        json.dumps([u.model_dump() for u in all_mic_utterances], ensure_ascii=False, indent=2),
    )
    return all_mic_utterances


def _resolve_primary_audio(bundle: MeetingBundle, meta: MeetingMeta) -> Path:
    candidates: list[str | None]
    if meta.audio_mode == "single_mixed":
        candidates = [meta.audio_files.mix, meta.audio_files.remote]
    else:
        candidates = [meta.audio_files.remote, meta.audio_files.mix]

    for ref in candidates:
        path = bundle.resolve_audio_path(ref)
        if path is not None and path.is_file():
            return path
    raise FileNotFoundError(f"在数据包 {bundle.root} 中未找到可用的主音轨文件（audio_files={meta.audio_files}）")


def _collect_speaker_windows_for_plans(
    chunks_dir: Path,
    plans: list[ChunkPlan],
) -> list[WindowSpeakerData]:
    """收集属于本次切片计划的有效单窗声纹缓存 chunks/spk_*.json。"""
    if not chunks_dir.is_dir() or not plans:
        return []
    plan_by_idx = {p.index: p for p in plans}
    windows: list[WindowSpeakerData] = []
    for spk_path in sorted(chunks_dir.glob("spk_*.json")):
        try:
            win = WindowSpeakerData.model_validate_json(spk_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        plan = plan_by_idx.get(int(win.chunk_index))
        if plan is None:
            continue
        if abs(win.start_sec - plan.start_sec) <= 2.0 and abs(win.end_sec - plan.end_sec) <= 2.0:
            windows.append(win)
    windows.sort(key=lambda w: w.chunk_index)
    return windows


def transcribe_bundle(
    bundle_dir: Path | str,
    config: AppConfig,
    *,
    force: bool = False,
    fusion_mode: str | None = None,
) -> tuple[MeetingBundle, MergedTimeline]:
    """执行整场会议的切片多模态转写与时间轴归并，更新 status.json 为 ready_for_minutes。"""
    bundle = MeetingBundle(bundle_dir)
    meta = bundle.read_meta()
    bundle.ensure_dirs()

    caps = _probe_local_speech_capabilities(config, fusion_mode_override=fusion_mode)
    api_key = "" if caps.effective_mode == "local_only" else get_gemini_api_key()
    glossary_text = _load_glossary_text(config.paths.glossary_path)
    primary_audio = _resolve_primary_audio(bundle, meta)

    duration_sec = meta.duration_sec
    if duration_sec <= 0:
        duration_sec = probe_media_duration(primary_audio, config.paths.ffprobe_path)
        meta.duration_sec = duration_sec
        bundle.write_meta(meta)

    eff_chunk_duration = (
        float(meta.chunk_duration_sec)
        if meta.chunk_duration_sec is not None and meta.chunk_duration_sec > 0
        else float(config.transcribe.chunk_duration_sec)
    )
    eff_chunk_overlap = (
        float(meta.chunk_overlap_sec)
        if meta.chunk_overlap_sec is not None and meta.chunk_overlap_sec >= 0
        else float(config.transcribe.chunk_overlap_sec)
    )
    cached_windows = None if force else _load_cached_remote_chunk_windows(bundle.chunks_dir)
    cached_ends = (
        {idx: end for idx, (_, end) in cached_windows.items()}
        if cached_windows
        else None
    )

    primary_speech_segments: list[tuple[float, float]] | None = None
    if (
        not _is_remote_fully_cached(cached_windows, duration_sec)
        and caps.vad_ready
        and duration_sec > eff_chunk_duration
    ):
        try:
            print("[transcribe] 正在使用 Silero VAD 检测主音轨语音停顿以优化切片边界...")
            full_samples = decode_audio_float32(primary_audio, config.paths.ffmpeg_path)
            primary_speech_segments = get_local_speech_runtime().detect_speech(
                full_samples,
                config,
                pad_sec=0.25,
                merge_gap_sec=0.8,
                max_segment_sec=25.0,
            )
        except Exception as exc:
            print(f"[transcribe] 警告：主音轨 Silero VAD 执行失败，回退至固定时长切片：{exc}")
            primary_speech_segments = None

    plans = plan_chunks(
        duration_sec,
        chunk_duration_sec=eff_chunk_duration,
        chunk_overlap_sec=eff_chunk_overlap,
        cached_chunk_ends=cached_ends,
        speech_segments=primary_speech_segments,
        cached_chunk_windows=cached_windows,
    )
    if not plans:
        raise RuntimeError(f"音频时长无效（{duration_sec}s），无法规划转写切片。")

    bundle.write_status(
        "transcribing",
        error=None,
        stats={
            "chunk_count": len(plans),
            "transcribe_model": config.transcribe.transcribe_model,
            "api_protocol": config.llm.api_protocol,
        },
    )

    try:
        chunk_results: list[ChunkResult] = []
        max_workers = max(1, min(config.transcribe.max_concurrency, len(plans)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _transcribe_single_chunk,
                    plan=plan,
                    bundle=bundle,
                    meta=meta,
                    src_audio=primary_audio,
                    glossary_text=glossary_text,
                    config=config,
                    api_key=api_key,
                    force=force,
                    fusion_mode=fusion_mode,
                    caps=caps,
                ): plan
                for plan in plans
            }
            for fut in as_completed(futures):
                chunk_results.append(fut.result())

        chunk_results.sort(key=lambda c: c.chunk_index)

        # 双轨模式下的麦克风独立音轨转写
        mic_utterances: list[AbsoluteUtterance] = []
        if meta.audio_mode == "dual_track" and meta.audio_files.mic:
            mic_path = bundle.resolve_audio_path(meta.audio_files.mic)
            if mic_path is not None and mic_path.is_file():
                mic_utterances = _transcribe_mic_track(
                    bundle=bundle,
                    mic_audio=mic_path,
                    total_duration=duration_sec,
                    glossary_text=glossary_text,
                    config=config,
                    api_key=api_key,
                    force=force,
                    plans=plans,
                    fusion_mode=fusion_mode,
                    caps=caps,
                )

        speaker_windows: list[WindowSpeakerData] | None = None
        if caps.local_enabled and config.local_speech.speaker_enabled:
            collected = _collect_speaker_windows_for_plans(bundle.chunks_dir, plans)
            if collected:
                speaker_windows = collected

        merged, timeline_path = merge_and_write_timeline(
            bundle,
            meta,
            chunk_results,
            mic_utterances=mic_utterances,
            speaker_windows=speaker_windows,
            speaker_cluster_threshold=config.local_speech.speaker_cluster_threshold,
        )

        ready_stats: dict[str, Any] = {
            "chunk_count": len(chunk_results),
            "keyframe_count": len(meta.frames),
            "utterance_count": len(merged.utterances),
            "mic_utterance_count": len(mic_utterances),
            "screen_fact_count": len(merged.screen_facts),
            "identifier_count": len(merged.visible_identifiers),
            "transcribe_model": config.transcribe.transcribe_model,
            "api_protocol": config.llm.api_protocol,
            "timeline_path": str(timeline_path),
        }
        if caps.local_enabled:
            ready_stats["local_speech_enabled"] = True
            ready_stats["asr_fusion_mode"] = caps.effective_mode
            ready_stats["asr_preset"] = config.local_speech.asr_preset

        bundle.write_status(
            "ready_for_minutes",
            error=None,
            stats=ready_stats,
        )
        print(
            f"[transcribe] 全部完成！已生成时间轴：{timeline_path}\n"
            f"  切片：{len(chunk_results)} | 发言总分段：{len(merged.utterances)} | "
            f"画面事实：{len(merged.screen_facts)} | 去重标识符：{len(merged.visible_identifiers)}"
        )
        return bundle, merged
    except Exception as exc:
        safe_err = redact_secret(str(exc), api_key)
        bundle.write_status("failed", error=safe_err)
        raise
