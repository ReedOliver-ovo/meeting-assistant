"""Gemini 多模态切片转写管线（含断点续传、并发调度与双轨麦克风 VAD 切片）。"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from meeting_assistant.bundle import FrameEntry, MeetingBundle, MeetingMeta, _atomic_write_text
from meeting_assistant.config import AppConfig, get_gemini_api_key, redact_secret
from meeting_assistant.timeline_merger import (
    AbsoluteUtterance,
    ChunkResult,
    ChunkTranscription,
    MergedTimeline,
    MicTranscription,
    _is_overlap_duplicate,
    _normalize_text,
    format_mmss,
    merge_and_write_timeline,
)
from meeting_assistant.video_importer import probe_media_duration

INLINE_PAYLOAD_LIMIT_BYTES = 18 * 1024 * 1024
MAX_FRAMES_PER_CHUNK = 12
MIN_TAIL_CHUNK_SEC = 30.0
MAX_API_RETRIES = 5
API_HTTP_TIMEOUT_MS = 300_000
NON_RETRYABLE_HTTP_CODES = frozenset({400, 401, 403, 404})
MIC_BATCH_MAX_WINDOW_SEC = 480.0
MIC_BATCH_MAX_INTERNAL_GAP_SEC = 90.0
DEFAULT_GLOBAL_MAX_API_CONCURRENCY = 6

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")

_GLOBAL_API_SEM_LOCK = threading.Lock()
_GLOBAL_API_SEM: threading.BoundedSemaphore | None = None
_GLOBAL_API_SEM_LIMIT: int = 0


def _subprocess_no_window_flags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def get_global_api_semaphore(
    limit: int = DEFAULT_GLOBAL_MAX_API_CONCURRENCY,
) -> threading.BoundedSemaphore:
    """获取进程级全局 Gemini API 并发信号量（首次创建或上限变化时受锁保护重建）。"""
    global _GLOBAL_API_SEM, _GLOBAL_API_SEM_LIMIT
    normalized = max(1, int(limit))
    with _GLOBAL_API_SEM_LOCK:
        if _GLOBAL_API_SEM is None or _GLOBAL_API_SEM_LIMIT != normalized:
            _GLOBAL_API_SEM = threading.BoundedSemaphore(normalized)
            _GLOBAL_API_SEM_LIMIT = normalized
        return _GLOBAL_API_SEM


def _resolve_api_semaphore(limit: int | None = None) -> threading.BoundedSemaphore:
    if limit is not None:
        return get_global_api_semaphore(limit)
    with _GLOBAL_API_SEM_LOCK:
        if _GLOBAL_API_SEM is not None:
            return _GLOBAL_API_SEM
    return get_global_api_semaphore(DEFAULT_GLOBAL_MAX_API_CONCURRENCY)


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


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


def _load_cached_remote_chunk_ends(chunks_dir: Path) -> dict[int, float]:
    """读取 chunks_dir 下已落盘的 remote_*.json 缓存的 end_sec 映射。"""
    ends: dict[int, float] = {}
    if not chunks_dir.is_dir():
        return ends
    for path in chunks_dir.glob("remote_*.json"):
        try:
            cached = ChunkResult.model_validate_json(path.read_text(encoding="utf-8"))
            ends[int(cached.chunk_index)] = float(cached.end_sec)
        except Exception:
            continue
    return ends


def plan_chunks(
    duration_sec: float,
    *,
    chunk_duration_sec: float = 480.0,
    chunk_overlap_sec: float = 5.0,
    min_tail_sec: float = MIN_TAIL_CHUNK_SEC,
    cached_chunk_ends: dict[int, float] | None = None,
) -> list[ChunkPlan]:
    """按固定时长与重叠窗口规划音频切片；尾片小于 min_tail_sec 时默认并入上一片，但保护已实时缓存切片不丢尾句。"""
    total = float(duration_sec)
    if total <= 0:
        return []
    if total <= chunk_duration_sec:
        return [ChunkPlan(index=0, start_sec=0.0, end_sec=round(total, 2))]

    plans: list[ChunkPlan] = []
    start = 0.0
    idx = 0
    while start < total:
        end = min(start + chunk_duration_sec, total)
        remaining = total - end
        if 0 < remaining < min_tail_sec:
            cached_end = cached_chunk_ends.get(idx) if cached_chunk_ends else None
            if cached_end is not None and cached_end < total - 1.0 and abs(cached_end - end) <= 2.0:
                pass
            else:
                end = total
        plans.append(ChunkPlan(index=idx, start_sec=round(start, 2), end_sec=round(end, 2)))
        if end >= total:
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


def _build_chunk_prompt(
    plan: ChunkPlan,
    selected_frames: list[FrameEntry],
    glossary_text: str,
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

    return (
        "你是一位专业的技术会议多模态转写专家。请结合提供的会议音频切片与按时间排列的屏幕关键帧，"
        "严格输出符合 JSON Schema 的结构化结果。\n\n"
        f"【当前切片信息】\n"
        f"- 切片序号：#{plan.index}\n"
        f"- 会议绝对时间段：{format_mmss(plan.start_sec)} ~ {format_mmss(plan.end_sec)} "
        f"（切片总时长约 {plan.duration_sec:.1f} 秒）\n"
        f"- 本切片随附的关键帧清单：\n{frames_block}\n\n"
        f"【团队花名册与项目专业术语表】\n{glossary_block}\n\n"
        "【严格转写要求】\n"
        "1. 逐句完整详尽转写音频中的中文及中英夹杂技术讨论：**严禁缩写成摘要**，不要遗漏具体方案细节、争论点、代码类名、分支名或待办讨论；遇到纯静音或无人声片段直接跳过，切勿编造幻觉文本。\n"
        "2. 时间戳精度：`rel_start_sec` 和 `rel_end_sec` 必须是相对于当前音频切片起点 `0.0` 的秒数（范围 `0.0` 到 "
        f"`{plan.duration_sec:.1f}`），按时间先后顺序输出。\n"
        "3. 说话人区分：使用 `Speaker 1`、`Speaker 2` 等保持本片内一致；仅当画面出现腾讯会议“正在讲话：XXX”提示或对话中出现明确称呼时，在 `speaker_name_hint` 填入人名线索，不确定必须留空字符串 `\"\"`，禁止猜测编造。\n"
        "4. 音画互校与屏幕事实：对照关键帧截图和术语表精准拼写代码类名、接口名、方法名、Git 分支名、数据库名、配置项与业务模块名。请为随附的每一张关键帧在 `screen_facts` 中生成一条记录，`frame_file` 必须与上述清单中的文件名完全一致，并在 `visible_identifiers` 中列出画面清晰可见的精确标识符列表。\n"
    )


def _is_non_retryable_error(exc: Exception) -> bool:
    """判断是否为明显的不可重试客户端错误（如 400/401/403/404）；429 等限流仍需重试。"""
    if isinstance(exc, genai_errors.ClientError):
        code = getattr(exc, "code", None)
        if code in NON_RETRYABLE_HTTP_CODES:
            return True
    return False


def _call_gemini_structured(
    *,
    api_key: str,
    model_name: str,
    prompt_text: str,
    audio_path: Path,
    frame_items: list[tuple[str, Path]],
    schema_cls: type[ChunkTranscription] | type[MicTranscription],
    global_api_concurrency: int | None = None,
) -> Any:
    """调用 Gemini 多模态结构化接口：<=18MB 使用 inline bytes，超限自动回退 Files API 并删除云端文件。"""
    audio_bytes = audio_path.read_bytes()
    frame_bytes_list: list[tuple[str, Path, bytes]] = []
    total_bytes = len(audio_bytes)
    for caption, fpath in frame_items:
        fbytes = fpath.read_bytes()
        total_bytes += len(fbytes)
        frame_bytes_list.append((caption, fpath, fbytes))

    use_files_api = total_bytes > INLINE_PAYLOAD_LIMIT_BYTES
    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema_cls,
        temperature=0.1,
    )
    http_options = types.HttpOptions(timeout=API_HTTP_TIMEOUT_MS)
    sem = _resolve_api_semaphore(global_api_concurrency)

    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        backoff: float | None = None
        client: Any = None
        uploaded_files: list[Any] = []
        try:
            with sem:
                # 每次重试重建独立 Client，避免复用代理断连后已损坏的 TLS 连接池
                client = genai.Client(api_key=api_key, http_options=http_options)
                contents: list[Any] = [prompt_text]
                if not use_files_api:
                    contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"))
                    for caption, _, fbytes in frame_bytes_list:
                        contents.append(caption)
                        contents.append(types.Part.from_bytes(data=fbytes, mime_type="image/webp"))
                else:
                    up_audio = client.files.upload(
                        file=str(audio_path),
                        config=types.UploadFileConfig(mime_type="audio/ogg"),
                    )
                    uploaded_files.append(up_audio)
                    contents.append(up_audio)
                    for caption, fpath, _ in frame_bytes_list:
                        up_img = client.files.upload(
                            file=str(fpath),
                            config=types.UploadFileConfig(mime_type="image/webp"),
                        )
                        uploaded_files.append(up_img)
                        contents.append(caption)
                        contents.append(up_img)

                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config,
                )

                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, schema_cls):
                    return parsed
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise RuntimeError("Gemini 返回了空响应文本")
                return schema_cls.model_validate_json(raw_text)
        except Exception as exc:
            last_exc = exc
            err_type = type(exc).__name__
            safe_msg = redact_secret(str(exc), api_key)
            if _is_non_retryable_error(exc):
                print(f"[transcribe] Gemini 调用遇到不可重试错误（{err_type}）：{safe_msg}")
                raise RuntimeError(
                    f"Gemini 调用遇到不可重试错误（{err_type}）：{safe_msg}"
                ) from exc
            if attempt < MAX_API_RETRIES:
                backoff = min(30.0, (2 ** attempt) + random.uniform(0.2, 1.2))
                print(
                    f"[transcribe] Gemini 调用失败（第 {attempt}/{MAX_API_RETRIES} 次，"
                    f"{err_type}），{backoff:.2f}s 后重试：{safe_msg}"
                )
        finally:
            if client is not None:
                for uf in uploaded_files:
                    try:
                        if getattr(uf, "name", None):
                            client.files.delete(name=uf.name)
                    except Exception:
                        pass
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

        if backoff is not None:
            time.sleep(backoff)

    err_type = type(last_exc).__name__ if last_exc is not None else "UnknownError"
    raise RuntimeError(
        f"Gemini 调用在重试 {MAX_API_RETRIES} 次后仍失败（{err_type}）："
        f"{redact_secret(str(last_exc), api_key)}"
    ) from last_exc


def transcribe_live_remote_window(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    frames: list[FrameEntry],
    chunk_audio_path: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
) -> ChunkResult:
    """对已准备好的单窗口远端 Opus 音频与该窗关键帧执行 Gemini 多模态转写并原子写入 remote_XXX.json。"""
    bundle.ensure_dirs()
    selected_frames = select_frames_for_chunk(frames, plan.start_sec, plan.end_sec)
    frame_items: list[tuple[str, Path]] = []
    selected_names: list[str] = []
    for idx, frame in enumerate(selected_frames, start=1):
        fpath = bundle.resolve_frame_path(frame.file)
        if not fpath.is_file():
            continue
        fname = Path(frame.file).name
        rel_sec = max(0.0, frame.offset_sec - plan.start_sec)
        caption = (
            f"[关键帧 #{idx} | 文件名: {fname} | 片内相对时间: {rel_sec:.1f}s "
            f"| 会议绝对时间: {format_mmss(frame.offset_sec)}]"
        )
        frame_items.append((caption, fpath))
        selected_names.append(fname)

    prompt = _build_chunk_prompt(plan, selected_frames, glossary_text)
    print(
        f"[transcribe] 开始转写切片 #{plan.index} "
        f"({format_mmss(plan.start_sec)}~{format_mmss(plan.end_sec)}，"
        f"关键帧 {len(frame_items)} 张，模型 {config.transcribe.gemini_model})..."
    )

    transcription: ChunkTranscription = _call_gemini_structured(
        api_key=api_key,
        model_name=config.transcribe.gemini_model,
        prompt_text=prompt,
        audio_path=chunk_audio_path,
        frame_items=frame_items,
        schema_cls=ChunkTranscription,
        global_api_concurrency=config.transcribe.global_max_api_concurrency,
    )

    cache_path = bundle.chunks_dir / f"remote_{plan.index:03d}.json"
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
    )


def transcribe_live_mic_window(
    *,
    plan: ChunkPlan,
    bundle: MeetingBundle,
    window_audio_path: Path,
    glossary_text: str,
    config: AppConfig,
    api_key: str,
) -> list[AbsoluteUtterance]:
    """对单窗口麦克风音频先执行 silencedetect；全静音零 API 落盘，有声则紧缩裁剪并转写写入 mic_window_XXX.json。"""
    bundle.ensure_dirs()
    window_dur = max(0.1, plan.duration_sec)
    cache_path = bundle.chunks_dir / f"mic_window_{plan.index:03d}.json"

    af = (
        f"silencedetect=noise={config.transcribe.mic_vad_noise_db:g}dB:"
        f"d={config.transcribe.mic_vad_min_silence_sec:g}"
    )
    proc = subprocess.run(
        [
            str(config.paths.ffmpeg_path),
            "-hide_banner",
            "-i",
            str(window_audio_path),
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
        raise RuntimeError(f"麦克风窗口 #{plan.index} silencedetect 执行失败：{proc.stderr.strip()[-500:]}")

    segments = extract_speech_segments_from_silencedetect(
        proc.stderr,
        total_duration=window_dur,
        pad_sec=0.3,
        merge_gap_sec=config.transcribe.mic_merge_gap_sec,
        min_duration_sec=0.5,
        max_segment_sec=max(180.0, window_dur),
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

    if first_speech_start > 0.2 or (window_dur - last_speech_end) > 0.2:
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
    prompt = (
        "以下是会议录制者本人的独立麦克风语音片段（可能包含多段发言与中间静音停顿）。"
        "请逐句完整转写所有中文及中英夹杂技术讨论，"
        "严禁缩写，跳过纯静音、呼吸声与按键噪声，切勿编造幻觉文本。\n"
        f"片内相对时间范围：0.0 ~ {compact_dur:.1f} 秒"
        f"（对应会议绝对时间 {format_mmss(abs_compact_start)} ~ {format_mmss(abs_compact_end)}）。\n\n"
        f"【参考术语表】\n{glossary_block}\n"
    )
    print(
        f"[transcribe] 开始转写麦克风窗口 #{plan.index} "
        f"({format_mmss(abs_compact_start)}~{format_mmss(abs_compact_end)}，紧凑时长 {compact_dur:.1f}s)..."
    )
    mic_res: MicTranscription = _call_gemini_structured(
        api_key=api_key,
        model_name=config.transcribe.gemini_model,
        prompt_text=prompt,
        audio_path=compact_audio_path,
        frame_items=[],
        schema_cls=MicTranscription,
        global_api_concurrency=config.transcribe.global_max_api_concurrency,
    )

    window_utterances: list[AbsoluteUtterance] = []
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
        model_name=config.transcribe.gemini_model,
        prompt_text=prompt,
        audio_path=batch_audio,
        frame_items=[],
        schema_cls=MicTranscription,
        global_api_concurrency=config.transcribe.global_max_api_concurrency,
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
) -> list[AbsoluteUtterance]:
    """双轨模式下转写麦克风独立轨：优先无缝复用实时 mic_window_*.json 缓存，兼容旧 mic_batch_*.json 路径。"""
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
    af = (
        f"silencedetect=noise={config.transcribe.mic_vad_noise_db:g}dB:"
        f"d={config.transcribe.mic_vad_min_silence_sec:g}"
    )
    proc = subprocess.run(
        [
            str(config.paths.ffmpeg_path),
            "-hide_banner",
            "-i",
            str(mic_audio),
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
        raise RuntimeError(f"麦克风 silencedetect 执行失败：{proc.stderr.strip()[-500:]}")

    segments = extract_speech_segments_from_silencedetect(
        proc.stderr,
        total_duration=total_duration,
        pad_sec=0.3,
        merge_gap_sec=config.transcribe.mic_merge_gap_sec,
        min_duration_sec=0.5,
        max_segment_sec=180.0,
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


def transcribe_bundle(
    bundle_dir: Path | str,
    config: AppConfig,
    *,
    force: bool = False,
) -> tuple[MeetingBundle, MergedTimeline]:
    """执行整场会议的切片多模态转写与时间轴归并，更新 status.json 为 ready_for_minutes。"""
    bundle = MeetingBundle(bundle_dir)
    meta = bundle.read_meta()
    bundle.ensure_dirs()

    api_key = get_gemini_api_key()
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
    cached_ends = None if force else _load_cached_remote_chunk_ends(bundle.chunks_dir)

    plans = plan_chunks(
        duration_sec,
        chunk_duration_sec=eff_chunk_duration,
        chunk_overlap_sec=eff_chunk_overlap,
        cached_chunk_ends=cached_ends,
    )
    if not plans:
        raise RuntimeError(f"音频时长无效（{duration_sec}s），无法规划转写切片。")

    bundle.write_status(
        "transcribing",
        error=None,
        stats={
            "chunk_count": len(plans),
            "gemini_model": config.transcribe.gemini_model,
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
                )

        merged, timeline_path = merge_and_write_timeline(
            bundle,
            meta,
            chunk_results,
            mic_utterances=mic_utterances,
        )

        bundle.write_status(
            "ready_for_minutes",
            error=None,
            stats={
                "chunk_count": len(chunk_results),
                "keyframe_count": len(meta.frames),
                "utterance_count": len(merged.utterances),
                "mic_utterance_count": len(mic_utterances),
                "screen_fact_count": len(merged.screen_facts),
                "identifier_count": len(merged.visible_identifiers),
                "timeline_path": str(timeline_path),
            },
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
