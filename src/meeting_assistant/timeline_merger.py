"""转写结果数据结构、跨切片 5 秒重叠去重与 timeline.md 生成器。"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from meeting_assistant.bundle import MeetingBundle, MeetingMeta

_PUNCT_AND_SPACE = re.compile(r"[\s，。！？、；：“”‘’（）()【】\[\],.!?;:'\"`~·\-—…]+")


class Utterance(BaseModel):
    rel_start_sec: float = Field(description="相对于当前音频切片起点(0.0)的发言开始秒数")
    rel_end_sec: float = Field(description="相对于当前音频切片起点(0.0)的发言结束秒数")
    speaker: str = Field(description="说话人标识，如 Speaker 1, Speaker 2")
    speaker_name_hint: str = Field(
        default="",
        description="若画面'正在讲话'提示或对话称呼能明确确认真实姓名则填写，不确定留空字符串",
    )
    text: str = Field(description="逐句完整详尽转写文本，严禁缩写成摘要")


class ScreenFact(BaseModel):
    frame_file: str = Field(description="关键帧文件名，例如 f_0001_00m00s.webp")
    rel_offset_sec: float = Field(description="该关键帧在当前切片内的相对秒数")
    scene_type: str = Field(description="画面场景类型，如 IDE代码 / XMind脑图 / 浏览器 / 文档 / 终端 / 会议视频")
    visible_identifiers: list[str] = Field(
        default_factory=list,
        description="画面中清晰可见的代码类名、接口名、方法名、Git分支名、配置项或模块名列表",
    )
    summary: str = Field(description="关键帧呈现的核心画面事实摘要")


class ChunkTranscription(BaseModel):
    utterances: list[Utterance] = Field(default_factory=list)
    screen_facts: list[ScreenFact] = Field(default_factory=list)


class ChunkResult(BaseModel):
    chunk_index: int
    start_sec: float
    end_sec: float
    audio_file: str
    selected_frames: list[str] = Field(default_factory=list)
    utterances: list[Utterance] = Field(default_factory=list)
    screen_facts: list[ScreenFact] = Field(default_factory=list)


class MicUtterance(BaseModel):
    rel_start_sec: float = Field(description="相对于当前麦克风语音段起点的开始秒数")
    rel_end_sec: float = Field(description="相对于当前麦克风语音段起点的结束秒数")
    text: str = Field(description="逐句完整转写文本")


class MicTranscription(BaseModel):
    utterances: list[MicUtterance] = Field(default_factory=list)


class AbsoluteUtterance(BaseModel):
    abs_start_sec: float
    abs_end_sec: float
    speaker: str
    speaker_name_hint: str = ""
    text: str
    source: Literal["remote", "mic"] = "remote"
    chunk_index: int = 0


class AbsoluteScreenFact(BaseModel):
    abs_offset_sec: float
    frame_file: str
    scene_type: str = ""
    visible_identifiers: list[str] = Field(default_factory=list)
    summary: str = ""


class MergedTimeline(BaseModel):
    utterances: list[AbsoluteUtterance] = Field(default_factory=list)
    screen_facts: list[AbsoluteScreenFact] = Field(default_factory=list)
    visible_identifiers: list[str] = Field(default_factory=list)


def format_mmss(seconds: float) -> str:
    """将秒数格式化为 MM:SS（向下/四舍五入至整秒）。"""
    total = max(0, int(round(seconds)))
    mm, ss = divmod(total, 60)
    return f"{mm:02d}:{ss:02d}"


def _normalize_text(text: str) -> str:
    return _PUNCT_AND_SPACE.sub("", text).lower()


def _is_overlap_duplicate(prev: AbsoluteUtterance, cand: AbsoluteUtterance) -> bool:
    """判断位于相邻切片重叠区内的两条发言是否重复。"""
    time_close = (
        abs(cand.abs_start_sec - prev.abs_start_sec) <= 4.0
        or (
            cand.abs_start_sec <= prev.abs_end_sec + 1.0
            and prev.abs_start_sec <= cand.abs_end_sec + 1.0
        )
    )
    if not time_close:
        return False

    n_prev = _normalize_text(prev.text)
    n_cand = _normalize_text(cand.text)
    if not n_prev or not n_cand:
        return False

    if n_prev == n_cand:
        return True

    shorter, longer = (n_prev, n_cand) if len(n_prev) <= len(n_cand) else (n_cand, n_prev)
    if len(shorter) >= 4 and shorter in longer:
        return True

    ratio = SequenceMatcher(None, n_prev, n_cand).ratio()
    if ratio >= 0.55:
        return True

    # 时间高度重叠时适度放宽文本相似度阈值（处理重叠边缘轻微措辞差异）
    overlap_start = max(prev.abs_start_sec, cand.abs_start_sec)
    overlap_end = min(prev.abs_end_sec, cand.abs_end_sec)
    if (overlap_end - overlap_start) >= 1.0 and ratio >= 0.42:
        return True

    return False


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _apply_cross_chunk_speakers(
    remote_utterances: list[AbsoluteUtterance],
    speaker_windows: list[Any],
    *,
    cluster_threshold: float = 0.55,
) -> None:
    """基于跨片声纹聚类与时间重叠对齐统一远端说话人标签，并跨片传播画面人名线索。"""
    if not remote_utterances or not speaker_windows:
        return

    from meeting_assistant.local_speech.speaker import (
        _GENERIC_NAME_HINTS,
        cluster_cross_chunk_speakers,
        propagate_screen_name_hints,
    )

    global_map = cluster_cross_chunk_speakers(
        speaker_windows,
        cluster_threshold=cluster_threshold,
    )
    win_by_chunk: dict[int, Any] = {int(win.chunk_index): win for win in speaker_windows}
    roster_confirmed_names: set[str] = set()
    for win in speaker_windows:
        for prof in getattr(win, "profiles", ()):
            m_name = str(getattr(prof, "matched_name", "") or "").strip()
            if m_name:
                roster_confirmed_names.add(m_name)

    for utt in remote_utterances:
        if utt.source != "remote":
            continue

        direct_key = (utt.chunk_index, utt.speaker)
        if direct_key in global_map:
            utt.speaker = global_map[direct_key]
        else:
            win = win_by_chunk.get(utt.chunk_index)
            segments = getattr(win, "segments", None) if win is not None else None
            if win is not None and segments:
                win_start = float(win.start_sec)
                rel_s = utt.abs_start_sec - win_start
                rel_e = utt.abs_end_sec - win_start
                best_overlap = 0.0
                best_seg: Any = None
                for seg in segments:
                    overlap = min(rel_e, float(seg.rel_end_sec)) - max(rel_s, float(seg.rel_start_sec))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_seg = seg
                if best_seg is not None and best_overlap >= 0.2:
                    aligned_key = (utt.chunk_index, str(best_seg.local_speaker))
                    if aligned_key in global_map:
                        utt.speaker = global_map[aligned_key]
                    else:
                        fallback_name = str(getattr(best_seg, "matched_name", "") or "").strip()
                        if fallback_name:
                            utt.speaker = fallback_name

        if utt.speaker_name_hint and utt.speaker_name_hint.strip() == utt.speaker.strip():
            utt.speaker_name_hint = ""

    remote_pairs = [
        (u.speaker, u.speaker_name_hint)
        for u in remote_utterances
        if u.source == "remote"
    ]
    propagated = propagate_screen_name_hints(remote_pairs)

    # 统计每个全局声纹簇的有效真名票数；仅当主导真名出现次数 >= 2 且占比 >= 0.7 时，
    # 才允许覆盖纠偏簇内零星误标（如对话中提及他人姓名被误填到 speaker_name_hint）
    hint_votes: dict[str, Counter[str]] = {}
    for global_label, raw_hint in remote_pairs:
        label = str(global_label or "").strip()
        hint = str(raw_hint or "").strip()
        if not label or not hint or hint.lower() in _GENERIC_NAME_HINTS:
            continue
        if label not in hint_votes:
            hint_votes[label] = Counter()
        hint_votes[label][hint] += 1

    high_confidence_hints: dict[str, str] = {}
    for label, top_name in propagated.items():
        clean_name = top_name.strip()
        if not clean_name:
            continue
        counter = hint_votes.get(label)
        if not counter:
            continue
        top_count = counter[clean_name]
        total = sum(counter.values())
        if top_count >= 2 and total > 0 and (top_count * 10 >= total * 7):
            high_confidence_hints[label] = clean_name

    for utt in remote_utterances:
        if utt.source != "remote":
            continue
        if utt.speaker in roster_confirmed_names:
            if utt.speaker_name_hint.strip() == utt.speaker.strip():
                utt.speaker_name_hint = ""
            continue
        dominant = high_confidence_hints.get(utt.speaker, "").strip()
        if dominant and dominant != utt.speaker.strip():
            utt.speaker_name_hint = dominant
        elif not utt.speaker_name_hint:
            hint = propagated.get(utt.speaker, "").strip()
            if hint and hint != utt.speaker.strip():
                utt.speaker_name_hint = hint
        elif utt.speaker_name_hint.strip() == utt.speaker.strip():
            utt.speaker_name_hint = ""


def merge_chunks(
    chunk_results: list[ChunkResult],
    *,
    meta: MeetingMeta | None = None,
    mic_utterances: list[AbsoluteUtterance] | None = None,
    speaker_windows: list[Any] | None = None,
    speaker_cluster_threshold: float = 0.55,
) -> MergedTimeline:
    """将多切片转写结果换算为绝对时间、在相邻重叠区去重并归并画面事实与麦克风发言。"""
    sorted_chunks = sorted(chunk_results, key=lambda c: (c.chunk_index, c.start_sec))
    merged_remote: list[AbsoluteUtterance] = []

    prev_chunk_end: float | None = None
    prev_chunk_index: int | None = None

    for chunk in sorted_chunks:
        chunk_len = max(0.0, chunk.end_sec - chunk.start_sec)
        sorted_utts = sorted(chunk.utterances, key=lambda u: (u.rel_start_sec, u.rel_end_sec))

        for utt in sorted_utts:
            text = utt.text.strip()
            if not text or not _normalize_text(text):
                continue

            rel_start = max(0.0, min(float(utt.rel_start_sec), chunk_len))
            rel_end = max(rel_start, min(float(utt.rel_end_sec), chunk_len + 1.0))
            abs_start = round(chunk.start_sec + rel_start, 2)
            abs_end = round(chunk.start_sec + rel_end, 2)

            cand = AbsoluteUtterance(
                abs_start_sec=abs_start,
                abs_end_sec=abs_end,
                speaker=(utt.speaker.strip() or "Speaker ?"),
                speaker_name_hint=utt.speaker_name_hint.strip(),
                text=text,
                source="remote",
                chunk_index=chunk.chunk_index,
            )

            # 跨片重叠区去重：仅对落在上一片尾部重叠窗口内的发言做比对
            if (
                prev_chunk_end is not None
                and prev_chunk_index is not None
                and chunk.start_sec < prev_chunk_end
                and cand.abs_start_sec <= prev_chunk_end + 1.5
            ):
                duplicate_idx: int | None = None
                for idx in range(len(merged_remote) - 1, -1, -1):
                    prev_u = merged_remote[idx]
                    if prev_u.chunk_index != prev_chunk_index:
                        continue
                    if prev_u.abs_end_sec < chunk.start_sec - 2.0:
                        break
                    if _is_overlap_duplicate(prev_u, cand):
                        duplicate_idx = idx
                        break

                if duplicate_idx is not None:
                    prev_u = merged_remote[duplicate_idx]
                    # 若当前片句尾未被截断且显著更完整，用更完整句替换
                    if (
                        len(_normalize_text(cand.text)) > len(_normalize_text(prev_u.text)) * 1.15
                        and abs(cand.abs_start_sec - prev_u.abs_start_sec) <= 2.5
                    ):
                        merged_remote[duplicate_idx] = cand
                    continue

            merged_remote.append(cand)

        prev_chunk_end = chunk.end_sec
        prev_chunk_index = chunk.chunk_index

    # 跨片声纹全局统一与画面人名传播（仅作用于远端发言，麦克风 [我] 永远不受影响）
    if speaker_windows:
        _apply_cross_chunk_speakers(
            merged_remote,
            speaker_windows,
            cluster_threshold=speaker_cluster_threshold,
        )

    # 合并麦克风 [我] 分段
    all_utterances = list(merged_remote)
    if mic_utterances:
        for m in mic_utterances:
            if m.text.strip():
                all_utterances.append(m)
    all_utterances.sort(key=lambda u: (u.abs_start_sec, u.abs_end_sec))

    # 建立帧名 -> 精确绝对偏移查找表
    frame_offset_map: dict[str, float] = {}
    if meta is not None:
        for frame in meta.frames:
            frame_offset_map[Path(frame.file).name] = float(frame.offset_sec)

    # 归并 screen_facts（同一关键帧可能被相邻重叠切片同时引用）
    fact_by_file: dict[str, AbsoluteScreenFact] = {}
    for chunk in sorted_chunks:
        for sf in chunk.screen_facts:
            fname = Path(sf.frame_file).name.strip()
            if not fname:
                continue
            abs_offset = frame_offset_map.get(
                fname,
                round(chunk.start_sec + max(0.0, float(sf.rel_offset_sec)), 2),
            )
            cleaned_ids = _dedupe_preserve_order(sf.visible_identifiers)
            summary = sf.summary.strip()
            scene_type = sf.scene_type.strip()

            if fname not in fact_by_file:
                fact_by_file[fname] = AbsoluteScreenFact(
                    abs_offset_sec=round(abs_offset, 2),
                    frame_file=fname,
                    scene_type=scene_type,
                    visible_identifiers=cleaned_ids,
                    summary=summary,
                )
            else:
                existing = fact_by_file[fname]
                existing.visible_identifiers = _dedupe_preserve_order(
                    existing.visible_identifiers + cleaned_ids
                )
                if len(summary) > len(existing.summary):
                    existing.summary = summary
                if not existing.scene_type and scene_type:
                    existing.scene_type = scene_type

    screen_facts = sorted(fact_by_file.values(), key=lambda f: (f.abs_offset_sec, f.frame_file))

    all_identifiers: list[str] = []
    for sf in screen_facts:
        all_identifiers.extend(sf.visible_identifiers)
    unique_identifiers = _dedupe_preserve_order(all_identifiers)

    return MergedTimeline(
        utterances=all_utterances,
        screen_facts=screen_facts,
        visible_identifiers=unique_identifiers,
    )


def render_timeline_markdown(
    meta: MeetingMeta,
    merged: MergedTimeline,
    *,
    chunk_count: int,
) -> str:
    """渲染结构清晰、音画对齐的 timeline.md。"""
    title_part = f" {meta.title}" if meta.title else ""
    lines: list[str] = [
        f"# 会议音画时间轴：{meta.meeting_id}{title_part}",
        "",
        "## 会议概况",
        f"- **会议 ID**：`{meta.meeting_id}`",
        f"- **来源类型**：`{meta.source_type}`",
    ]
    if meta.source_path:
        lines.append(f"- **原始文件**：`{meta.source_path}`")
    lines.extend(
        [
            f"- **会议时长**：{format_mmss(meta.duration_sec)}（{meta.duration_sec:.1f}s）",
            f"- **音轨模式**：`{meta.audio_mode}`",
            f"- **关键帧数量**：{len(meta.frames)} 张（已分析画面事实 {len(merged.screen_facts)} 张）",
            f"- **转写切片数**：{chunk_count} 片",
            f"- **转写发言总数**：{len(merged.utterances)} 段",
            "",
            "## 画面可见代码类 / 分支 / 标识符汇总",
        ]
    )

    if merged.visible_identifiers:
        lines.append("、".join(f"`{ident}`" for ident in merged.visible_identifiers))
    else:
        lines.append("（画面中未识别到明确的代码类、分支或配置标识符）")
    lines.append("")

    if meta.marks:
        lines.append("## 人工标记点")
        for mark in sorted(meta.marks, key=lambda m: m.offset_sec):
            frame_hint = f"（`frames/{Path(mark.frame_file).name}`）" if mark.frame_file else ""
            note_text = mark.note.strip() or "重点标记"
            lines.append(f"- **[{format_mmss(mark.offset_sec)}]** {note_text}{frame_hint}")
        lines.append("")

    # 将画面事实、人工标记、发言按绝对时间戳统一归并排序
    # 同时间戳排序优先级：0=人工标记，1=画面事实，2=发言
    events: list[tuple[float, int, str, Any]] = []
    for mark in meta.marks:
        events.append((float(mark.offset_sec), 0, "mark", mark))
    for sf in merged.screen_facts:
        events.append((float(sf.abs_offset_sec), 1, "screen", sf))
    for utt in merged.utterances:
        events.append((float(utt.abs_start_sec), 2, "utterance", utt))
    events.sort(key=lambda item: (item[0], item[1]))

    lines.append("## 完整音画时间轴")
    lines.append("")

    if not events:
        lines.append("（未产生有效语音或画面时间轴内容）")
        lines.append("")
        return "\n".join(lines)

    for _, _, kind, payload in events:
        if kind == "mark":
            frame_ref = f"`frames/{Path(payload.frame_file).name}`" if payload.frame_file else ""
            note_text = payload.note.strip() or "重点标记"
            extra = f" | {frame_ref}" if frame_ref else ""
            lines.append(f"> **[{format_mmss(payload.offset_sec)}] ★ 人工标记**{extra}：{note_text}")
            lines.append("")
        elif kind == "screen":
            scene = payload.scene_type or "屏幕画面"
            lines.append(
                f"> **[{format_mmss(payload.abs_offset_sec)}] 画面锚点** "
                f"(`frames/{payload.frame_file}` | 场景：{scene})"
            )
            if payload.summary:
                lines.append(f"> - 画面事实：{payload.summary}")
            if payload.visible_identifiers:
                id_str = "、".join(f"`{i}`" for i in payload.visible_identifiers)
                lines.append(f"> - 可见标识符：{id_str}")
            lines.append("")
        elif kind == "utterance":
            ts = f"{format_mmss(payload.abs_start_sec)}-{format_mmss(payload.abs_end_sec)}"
            speaker_label = payload.speaker
            if (
                payload.speaker_name_hint
                and payload.speaker != "[我]"
                and payload.speaker_name_hint.strip() != payload.speaker.strip()
            ):
                speaker_label = f"{payload.speaker}（疑似：{payload.speaker_name_hint}）"
            lines.append(f"- **[{ts}] {speaker_label}**：{payload.text}")

    lines.append("")
    return "\n".join(lines)


def merge_and_write_timeline(
    bundle: MeetingBundle,
    meta: MeetingMeta,
    chunk_results: list[ChunkResult],
    *,
    mic_utterances: list[AbsoluteUtterance] | None = None,
    speaker_windows: list[Any] | None = None,
    speaker_cluster_threshold: float = 0.55,
) -> tuple[MergedTimeline, Path]:
    """执行归并并将结果原子写入 <bundle>/timeline.md。"""
    merged = merge_chunks(
        chunk_results,
        meta=meta,
        mic_utterances=mic_utterances,
        speaker_windows=speaker_windows,
        speaker_cluster_threshold=speaker_cluster_threshold,
    )
    markdown = render_timeline_markdown(meta, merged, chunk_count=len(chunk_results))
    out_path = bundle.write_timeline(markdown)
    return merged, out_path
