"""方案 C：基于 sherpa-onnx 的多档位本地离线 ASR 转写与参考草稿格式化模块。"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel, Field

from meeting_assistant.local_speech.models import resolve_model_artifact


class LocalAsrSegment(BaseModel):
    """单条本地离线 ASR 识别分段。"""

    rel_start_sec: float
    rel_end_sec: float
    text: str
    speaker: str = ""
    matched_name: str = ""


class WindowLocalAsrResult(BaseModel):
    """单个时间窗的本地离线 ASR 识别结果汇总。"""

    chunk_index: int
    start_sec: float
    end_sec: float
    preset: str
    segments: list[LocalAsrSegment] = Field(default_factory=list)


def extract_hotwords_from_glossary(glossary_text: str, *, max_terms: int = 80) -> str:
    """从词表文本中提取高价值专有术语，格式化为换行分隔的热词字符串（供 Qwen3-ASR 注入）。"""
    if not glossary_text or not glossary_text.strip():
        return ""

    terms: list[str] = []
    seen: set[str] = set()
    for raw_line in glossary_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("---"):
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not cells or all(set(c) <= {"-", ":"} for c in cells if c):
                continue
            candidate = cells[0]
        else:
            cleaned = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
            candidate = re.split(r"[:：|—–\-(（]", cleaned, maxsplit=1)[0].strip()

        candidate = candidate.strip("`*'\" ")
        if not candidate or len(candidate) < 2 or len(candidate) > 40:
            continue
        lower_key = candidate.lower()
        if lower_key in seen or lower_key in {"术语", "词条", "名称", "姓名", "人名", "备注"}:
            continue
        seen.add(lower_key)
        terms.append(candidate)
        if len(terms) >= max_terms:
            break

    return "\n".join(terms)


def create_offline_recognizer(
    preset: str,
    models_dir: Path,
    *,
    num_threads: int = 4,
    provider: str = "cpu",
    glossary_text: str = "",
) -> Any:
    """按 ASR 档位构建 sherpa-onnx `OfflineRecognizer`（4 档全覆盖）。"""
    import sherpa_onnx

    normalized = str(preset or "").strip().lower()
    model_key = f"asr:{normalized}"
    artifacts = resolve_model_artifact(Path(models_dir), model_key)
    if artifacts is None:
        raise FileNotFoundError(
            f"本地 ASR 模型档位 `{normalized}` 尚未下载或不完整（目录：{models_dir}）；"
            f"请先运行 `meeting-assistant speech download --preset {normalized} --only asr`。"
        )

    threads = int(num_threads)
    prov = str(provider)

    if normalized == "firered-asr2-ctc":
        return sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
            model=str(artifacts["model"]),
            tokens=str(artifacts["tokens"]),
            num_threads=threads,
            decoding_method="greedy_search",
            debug=False,
            provider=prov,
        )

    if normalized == "sense-voice":
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(artifacts["model"]),
            tokens=str(artifacts["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            decoding_method="greedy_search",
            debug=False,
            provider=prov,
            language="",
            use_itn=True,
        )

    if normalized == "paraformer-zh":
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(artifacts["model"]),
            tokens=str(artifacts["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            decoding_method="greedy_search",
            debug=False,
            provider=prov,
        )

    if normalized == "qwen3-asr":
        hotwords = extract_hotwords_from_glossary(glossary_text)
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(artifacts["conv_frontend"]),
            encoder=str(artifacts["encoder"]),
            decoder=str(artifacts["decoder"]),
            tokenizer=str(artifacts["tokenizer"]),
            num_threads=threads,
            sample_rate=16000,
            decoding_method="greedy_search",
            debug=False,
            provider=prov,
            hotwords=hotwords,
        )

    raise ValueError(
        f"不支持的本地 ASR 档位 {preset!r}：仅支持 firered-asr2-ctc | sense-voice | paraformer-zh | qwen3-asr。"
    )


def _normalize_segment_tuple(
    item: Sequence[Any],
) -> tuple[float, float, str, str]:
    if len(item) == 2:
        return float(item[0]), float(item[1]), "", ""
    if len(item) == 3:
        return float(item[0]), float(item[1]), str(item[2] or ""), ""
    if len(item) >= 4:
        return float(item[0]), float(item[1]), str(item[2] or ""), str(item[3] or "")
    raise ValueError(f"非法的音频分段定义：{item!r}")


def transcribe_segments(
    samples: np.ndarray,
    segments: Sequence[tuple[Any, ...]],
    *,
    recognizer: Any,
    sample_rate: int = 16000,
    max_chunk_sec: float = 25.0,
) -> list[LocalAsrSegment]:
    """对给定时间段列表执行本地离线 ASR 逐段识别（超长段自动安全拆分）。"""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0 or not segments:
        return []

    total_duration = float(audio.size) / float(sample_rate)
    max_sec = max(1.0, float(max_chunk_sec))
    results: list[LocalAsrSegment] = []

    for raw_item in segments:
        rel_s, rel_e, speaker, matched_name = _normalize_segment_tuple(raw_item)
        s = max(0.0, rel_s)
        e = min(total_duration, rel_e)
        if e - s < 0.05:
            continue

        dur = e - s
        if dur > max_sec:
            num_parts = max(2, int(math.ceil(dur / max_sec)))
            step = dur / num_parts
            sub_ranges = [
                (s + idx * step, e if idx == num_parts - 1 else s + (idx + 1) * step)
                for idx in range(num_parts)
            ]
        else:
            sub_ranges = [(s, e)]

        for sub_s, sub_e in sub_ranges:
            start_idx = max(0, int(round(sub_s * sample_rate)))
            end_idx = min(int(audio.size), int(round(sub_e * sample_rate)))
            if end_idx - start_idx < int(0.05 * sample_rate):
                continue
            chunk = audio[start_idx:end_idx]
            stream = recognizer.create_stream()
            stream.accept_waveform(int(sample_rate), chunk)
            recognizer.decode_stream(stream)
            text = str(getattr(stream.result, "text", "") or "").strip()
            if not text:
                continue
            results.append(
                LocalAsrSegment(
                    rel_start_sec=round(sub_s, 3),
                    rel_end_sec=round(sub_e, 3),
                    text=text,
                    speaker=speaker,
                    matched_name=matched_name,
                )
            )

    return results


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_asr_draft_for_prompt(
    segments: Sequence[LocalAsrSegment],
    window_start_sec: float = 0.0,
) -> str:
    """将本地 ASR 识别结果格式化为紧凑中文参考时间轴文本，供多模态 Prompt 融合校对。"""
    if not segments:
        return ""

    base = max(0.0, float(window_start_sec))
    lines: list[str] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        abs_s = _format_ts(base + seg.rel_start_sec)
        abs_e = _format_ts(base + seg.rel_end_sec)
        who = seg.matched_name.strip() or seg.speaker.strip()
        if who:
            lines.append(f"[{abs_s}-{abs_e}] {who}: {text}")
        else:
            lines.append(f"[{abs_s}-{abs_e}] {text}")
    return "\n".join(lines)


__all__ = [
    "LocalAsrSegment",
    "WindowLocalAsrResult",
    "create_offline_recognizer",
    "extract_hotwords_from_glossary",
    "format_asr_draft_for_prompt",
    "transcribe_segments",
]
