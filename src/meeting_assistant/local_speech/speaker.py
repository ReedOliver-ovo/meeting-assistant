"""方案 B：基于 Pyannote + CAM++ 的说话人分离、团队声纹花名册、跨片聚类与画面人名传播。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel, Field

from meeting_assistant.local_speech.audio_io import decode_audio_float32, extract_wav_clip

_GENERIC_NAME_HINTS = frozenset(
    {
        "",
        "未知",
        "未知发言人",
        "发言人",
        "主持人",
        "参会人",
        "speaker",
        "unknown",
    }
)


class SpeakerSegment(BaseModel):
    """单个时间窗内的说话人分段。"""

    rel_start_sec: float
    rel_end_sec: float
    local_speaker: str
    matched_name: str = ""
    match_score: float = 0.0


class LocalSpeakerProfile(BaseModel):
    """单个时间窗内某位本地说话人的声纹摘要。"""

    local_speaker: str
    matched_name: str = ""
    match_score: float = 0.0
    total_speech_sec: float = 0.0
    embedding: list[float] = Field(default_factory=list)


class WindowSpeakerData(BaseModel):
    """单个时间窗的说话人分离与声纹提取完整结果。"""

    chunk_index: int
    start_sec: float
    end_sec: float
    segments: list[SpeakerSegment] = Field(default_factory=list)
    profiles: list[LocalSpeakerProfile] = Field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros(arr.size, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _safe_slug(name: str) -> str:
    ascii_part = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    digest = hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:8]
    if ascii_part:
        return f"{ascii_part[:24]}_{digest}"
    return f"voice_{digest}"


def create_embedding_extractor(
    embedding_model_path: Path,
    *,
    num_threads: int = 4,
    provider: str = "cpu",
) -> Any:
    """构建 sherpa-onnx CAM++ `SpeakerEmbeddingExtractor`。"""
    import sherpa_onnx

    model_file = Path(embedding_model_path)
    if not model_file.is_file():
        raise FileNotFoundError(
            f"未找到声纹提取模型：{model_file}；请先运行 `meeting-assistant speech download --only speaker`。"
        )
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model_file),
        num_threads=int(num_threads),
        debug=False,
        provider=str(provider),
    )
    return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)


def create_speaker_diarizer(
    segmentation_model_path: Path,
    embedding_model_path: Path,
    *,
    cluster_threshold: float = 0.55,
    num_threads: int = 4,
    provider: str = "cpu",
    min_duration_on: float = 0.3,
    min_duration_off: float = 0.5,
) -> Any:
    """构建 sherpa-onnx `OfflineSpeakerDiarization`（Pyannote 3.0 + CAM++）。"""
    import sherpa_onnx

    seg_file = Path(segmentation_model_path)
    emb_file = Path(embedding_model_path)
    if not seg_file.is_file():
        raise FileNotFoundError(
            f"未找到说话人分割模型：{seg_file}；请先运行 `meeting-assistant speech download --only speaker`。"
        )
    if not emb_file.is_file():
        raise FileNotFoundError(
            f"未找到声纹提取模型：{emb_file}；请先运行 `meeting-assistant speech download --only speaker`。"
        )

    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_file),
            ),
            num_threads=int(num_threads),
            debug=False,
            provider=str(provider),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_file),
            num_threads=int(num_threads),
            debug=False,
            provider=str(provider),
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=-1,
            threshold=float(cluster_threshold),
        ),
        min_duration_on=float(min_duration_on),
        min_duration_off=float(min_duration_off),
    )
    return sherpa_onnx.OfflineSpeakerDiarization(cfg)


def extract_speaker_embedding(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    extractor: Any = None,
    embedding_model_path: Path | None = None,
    num_threads: int = 4,
    provider: str = "cpu",
) -> np.ndarray:
    """对单声道 16kHz float32 语音提取 L2 归一化声纹向量。"""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)

    ext = extractor
    if ext is None:
        if embedding_model_path is None:
            raise ValueError("必须提供 extractor 或 embedding_model_path 之一。")
        ext = create_embedding_extractor(
            embedding_model_path,
            num_threads=num_threads,
            provider=provider,
        )

    stream = ext.create_stream()
    stream.accept_waveform(int(sample_rate), audio)
    stream.input_finished()
    if not ext.is_ready(stream):
        return np.zeros(0, dtype=np.float32)
    vec = ext.compute(stream)
    return _l2_normalize(vec)


class VoiceprintStore:
    """团队声纹花名册持久化存储与纯 numpy 余弦匹配器。"""

    def __init__(self, voices_dir: Path) -> None:
        self.voices_dir = Path(voices_dir)
        self.index_path = self.voices_dir / "index.json"
        self.samples_dir = self.voices_dir / "samples"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"version": 1, "voices": {}}
        with self.index_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {"version": 1, "voices": {}}
        voices = data.get("voices")
        if not isinstance(voices, dict):
            data["voices"] = {}
        return data

    def _save_index(self, data: dict[str, Any]) -> None:
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.voices_dir / f".index.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.index_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def list_voices(self) -> list[dict[str, Any]]:
        """列出花名册中所有已注册人名、样本数量、样本明细、累计时长与更新时间。"""
        data = self._load_index()
        rows: list[dict[str, Any]] = []
        for name in sorted(data["voices"].keys()):
            entry = data["voices"][name]
            raw_samples = entry.get("samples", [])
            samples_list = raw_samples if isinstance(raw_samples, list) else []
            emb = entry.get("embedding", [])
            sample_files: list[str] = []
            sample_details: list[dict[str, Any]] = []
            total_dur = 0.0
            for s in samples_list:
                if isinstance(s, dict):
                    rel_file = str(s.get("file", "") or "")
                    dur = float(s.get("duration_sec", 0.0) or 0.0)
                    added_at = str(s.get("added_at", "") or "")
                else:
                    rel_file = str(s or "")
                    dur = 0.0
                    added_at = ""
                sample_files.append(rel_file)
                if dur > 0.0:
                    total_dur += dur
                sample_details.append(
                    {
                        "file": rel_file,
                        "filename": Path(rel_file).name if rel_file else "",
                        "duration_sec": round(dur, 3),
                        "added_at": added_at,
                    }
                )
            rows.append(
                {
                    "name": name,
                    "sample_count": len(samples_list),
                    "samples": sample_files,
                    "sample_details": sample_details,
                    "total_duration_sec": round(total_dur, 2),
                    "embedding_dim": len(emb) if isinstance(emb, list) else 0,
                    "updated_at": str(entry.get("updated_at", "")),
                }
            )
        return rows

    def enroll(
        self,
        name: str,
        audio_path: Path,
        ffmpeg_path: Path,
        embedding_model_path: Path,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
        num_threads: int = 4,
        provider: str = "cpu",
        extractor: Any = None,
    ) -> dict[str, Any]:
        """从音视频中截取片段提取声纹并注册/追加到花名册，自动重算归一化均值向量。"""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("注册人名不能为空。")

        data = self._load_index()
        voices: dict[str, Any] = data["voices"]
        existing = voices.get(clean_name)
        existing_samples: list[dict[str, Any]] = []
        if isinstance(existing, dict) and isinstance(existing.get("samples"), list):
            for item in existing["samples"]:
                if isinstance(item, dict):
                    existing_samples.append(item)

        self.samples_dir.mkdir(parents=True, exist_ok=True)
        slug = _safe_slug(clean_name)
        next_idx = len(existing_samples) + 1
        while (self.samples_dir / f"{slug}_{next_idx:02d}.wav").exists():
            next_idx += 1
        dst_wav = self.samples_dir / f"{slug}_{next_idx:02d}.wav"

        try:
            extract_wav_clip(
                audio_path,
                dst_wav,
                ffmpeg_path,
                start_sec=start_sec,
                end_sec=end_sec,
                sample_rate=16000,
            )
            samples = decode_audio_float32(dst_wav, ffmpeg_path, sample_rate=16000)
            duration_sec = float(samples.size) / 16000.0
            if duration_sec < 0.4:
                raise ValueError(
                    f"截取的音频片段过短（{duration_sec:.2f}s），至少需要 0.4s 有效人声以提取稳定声纹。"
                )

            emb = extract_speaker_embedding(
                samples,
                sample_rate=16000,
                extractor=extractor,
                embedding_model_path=embedding_model_path,
                num_threads=num_threads,
                provider=provider,
            )
            if emb.size == 0 or float(np.linalg.norm(emb)) <= 1e-12:
                raise RuntimeError("未能从该音频片段提取有效声纹向量，请确认片段内包含清晰人声。")
        except Exception:
            dst_wav.unlink(missing_ok=True)
            raise

        now_iso = _utc_now_iso()
        rel_sample = f"samples/{dst_wav.name}"
        existing_samples.append(
            {
                "file": rel_sample,
                "duration_sec": round(duration_sec, 3),
                "added_at": now_iso,
                "embedding": [round(float(x), 6) for x in emb.tolist()],
            }
        )

        # 汇总该人名全部样本向量并重新做 L2 归一化均值
        vec_list: list[np.ndarray] = []
        for item in existing_samples:
            raw_v = item.get("embedding")
            if isinstance(raw_v, list) and len(raw_v) == emb.size:
                vec_list.append(_l2_normalize(raw_v))
        if not vec_list:
            vec_list.append(emb)

        mean_vec = _l2_normalize(np.mean(np.stack(vec_list, axis=0), axis=0))
        voices[clean_name] = {
            "name": clean_name,
            "samples": existing_samples,
            "embedding": [round(float(x), 6) for x in mean_vec.tolist()],
            "updated_at": now_iso,
        }
        self._save_index(data)
        return {
            "name": clean_name,
            "sample_file": str(dst_wav),
            "sample_count": len(existing_samples),
            "duration_sec": round(duration_sec, 3),
            "embedding_dim": int(mean_vec.size),
            "updated_at": now_iso,
        }

    def _safe_resolve_sample_path(self, rel_or_name: str) -> Path | None:
        """安全解析样本文件路径，确保严格位于 self.samples_dir 目录内。"""
        raw = str(rel_or_name or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw:
            return None
        parts = [p for p in raw.split("/") if p]
        if not parts or ".." in parts or "." in parts:
            return None
        if len(parts) == 1:
            filename = parts[0]
        elif len(parts) == 2 and parts[0] == "samples":
            filename = parts[1]
        else:
            return None
        if not filename:
            return None
        samples_root = self.samples_dir.resolve()
        candidate = (samples_root / filename).resolve()
        if not candidate.is_relative_to(samples_root) or candidate == samples_root:
            return None
        return candidate

    def remove_sample(self, name: str, sample_file: str) -> dict[str, Any]:
        """删除某人的单条声纹样本并自动重算均值向量；若删除最后一条则移除该人。"""
        clean_name = str(name or "").strip()
        if not clean_name:
            return {
                "removed": False,
                "person_removed": False,
                "remaining_samples": 0,
                "name": clean_name,
            }

        target_path = self._safe_resolve_sample_path(sample_file)
        if target_path is None:
            return {
                "removed": False,
                "person_removed": False,
                "remaining_samples": 0,
                "name": clean_name,
            }
        target_basename = target_path.name
        target_rel = f"samples/{target_basename}"

        data = self._load_index()
        voices: dict[str, Any] = data["voices"]
        entry = voices.get(clean_name)
        if not isinstance(entry, dict):
            return {
                "removed": False,
                "person_removed": False,
                "remaining_samples": 0,
                "name": clean_name,
            }

        raw_samples = entry.get("samples", [])
        if not isinstance(raw_samples, list):
            raw_samples = []

        removed_idx = -1
        for idx, item in enumerate(raw_samples):
            rel = str(item.get("file", "") if isinstance(item, dict) else item).replace("\\", "/")
            if rel == target_rel or Path(rel).name == target_basename:
                removed_idx = idx
                break

        if removed_idx < 0:
            return {
                "removed": False,
                "person_removed": False,
                "remaining_samples": len(raw_samples),
                "name": clean_name,
            }

        remaining = [item for idx, item in enumerate(raw_samples) if idx != removed_idx]
        target_path.unlink(missing_ok=True)

        if not remaining:
            voices.pop(clean_name, None)
            self._save_index(data)
            return {
                "removed": True,
                "person_removed": True,
                "remaining_samples": 0,
                "name": clean_name,
            }

        vec_list: list[np.ndarray] = []
        expected_dim: int | None = None
        for item in remaining:
            if not isinstance(item, dict):
                continue
            raw_v = item.get("embedding")
            if isinstance(raw_v, list) and raw_v:
                vec = _l2_normalize(raw_v)
                if vec.size > 0 and float(np.linalg.norm(vec)) > 1e-12:
                    if expected_dim is None:
                        expected_dim = int(vec.size)
                    if int(vec.size) == expected_dim:
                        vec_list.append(vec)

        if vec_list:
            mean_vec = _l2_normalize(np.mean(np.stack(vec_list, axis=0), axis=0))
            new_emb = [round(float(x), 6) for x in mean_vec.tolist()]
        else:
            existing_emb = entry.get("embedding", [])
            new_emb = existing_emb if isinstance(existing_emb, list) else []

        voices[clean_name] = {
            "name": clean_name,
            "samples": remaining,
            "embedding": new_emb,
            "updated_at": _utc_now_iso(),
        }
        self._save_index(data)
        return {
            "removed": True,
            "person_removed": False,
            "remaining_samples": len(remaining),
            "name": clean_name,
        }

    def remove(self, name: str) -> bool:
        """从花名册中移除指定人名及其关联 WAV 样本文件。"""
        clean_name = str(name or "").strip()
        if not clean_name:
            return False
        data = self._load_index()
        voices: dict[str, Any] = data["voices"]
        entry = voices.pop(clean_name, None)
        if entry is None:
            return False

        samples = entry.get("samples", []) if isinstance(entry, dict) else []
        if isinstance(samples, list):
            for item in samples:
                rel_file = item.get("file", "") if isinstance(item, dict) else str(item)
                if rel_file:
                    safe_path = self._safe_resolve_sample_path(rel_file)
                    if safe_path is not None:
                        safe_path.unlink(missing_ok=True)

        self._save_index(data)
        return True

    def verify_embedding(
        self,
        embedding: Sequence[float] | np.ndarray,
        *,
        threshold: float = 0.58,
        min_margin: float = 0.05,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """计算待测声纹向量与花名册全部人员的余弦相似度，返回 Top-K 候选项及判定原因。"""
        thr = float(threshold)
        margin = float(min_margin)
        k = max(1, int(top_k))
        query = _l2_normalize(embedding)
        if query.size == 0 or float(np.linalg.norm(query)) <= 1e-12:
            return {
                "matched": False,
                "matched_name": "",
                "matched_score": 0.0,
                "reason": "invalid_embedding",
                "threshold": thr,
                "min_margin": margin,
                "candidates": [],
            }

        data = self._load_index()
        voices: dict[str, Any] = data["voices"]
        if not voices:
            return {
                "matched": False,
                "matched_name": "",
                "matched_score": 0.0,
                "reason": "empty_roster",
                "threshold": thr,
                "min_margin": margin,
                "candidates": [],
            }

        scored: list[tuple[float, str]] = []
        for name, entry in voices.items():
            if not isinstance(entry, dict):
                continue
            raw_emb = entry.get("embedding")
            if not isinstance(raw_emb, list) or len(raw_emb) != query.size:
                continue
            ref = _l2_normalize(raw_emb)
            if float(np.linalg.norm(ref)) <= 1e-12:
                continue
            sim = float(np.dot(query, ref))
            scored.append((sim, str(name)))

        if not scored:
            return {
                "matched": False,
                "matched_name": "",
                "matched_score": 0.0,
                "reason": "empty_roster",
                "threshold": thr,
                "min_margin": margin,
                "candidates": [],
            }

        scored.sort(key=lambda item: (-item[0], item[1]))
        candidates = [
            {"name": name, "score": round(score, 4)}
            for score, name in scored[:k]
        ]
        best_score, best_name = scored[0]
        if best_score < thr:
            return {
                "matched": False,
                "matched_name": "",
                "matched_score": 0.0,
                "reason": "below_threshold",
                "threshold": thr,
                "min_margin": margin,
                "candidates": candidates,
            }

        if len(scored) >= 2:
            second_score = scored[1][0]
            if (best_score - second_score) < margin:
                return {
                    "matched": False,
                    "matched_name": "",
                    "matched_score": 0.0,
                    "reason": "ambiguous_margin",
                    "threshold": thr,
                    "min_margin": margin,
                    "candidates": candidates,
                }

        return {
            "matched": True,
            "matched_name": best_name,
            "matched_score": round(best_score, 4),
            "reason": "matched",
            "threshold": thr,
            "min_margin": margin,
            "candidates": candidates,
        }

    def match(
        self,
        embedding: Sequence[float] | np.ndarray,
        *,
        threshold: float = 0.58,
        min_margin: float = 0.05,
    ) -> tuple[str, float]:
        """用纯 numpy 余弦相似度匹配花名册；需同时满足阈值与第一/二名分差要求。"""
        res = self.verify_embedding(
            embedding,
            threshold=threshold,
            min_margin=min_margin,
            top_k=2,
        )
        if not res["matched"]:
            return "", 0.0
        return str(res["matched_name"]), float(res["matched_score"])


def _compute_speaker_profile_embedding(
    samples: np.ndarray,
    seg_ranges: list[tuple[float, float]],
    *,
    sample_rate: int,
    extractor: Any,
) -> np.ndarray:
    """对某位说话人的有效发言片段按能量/时长聚合提取 L2 归一化平均声纹向量。"""
    if samples.size == 0 or not seg_ranges:
        return np.zeros(0, dtype=np.float32)

    valid_slices: list[tuple[float, float, np.ndarray]] = []
    fallback_slices: list[tuple[float, np.ndarray]] = []
    for s_sec, e_sec in seg_ranges:
        s_idx = max(0, int(round(s_sec * sample_rate)))
        e_idx = min(int(samples.size), int(round(e_sec * sample_rate)))
        if e_idx <= s_idx:
            continue
        clip = samples[s_idx:e_idx]
        dur = float(clip.size) / float(sample_rate)
        if dur >= 0.4:
            rms = float(np.sqrt(np.mean(np.square(clip), dtype=np.float64)))
            score = dur * max(rms, 1e-4)
            valid_slices.append((score, dur, clip))
        else:
            fallback_slices.append((dur, clip))

    if valid_slices:
        # 优先选取能量与时长综合质量最高的最多 12 段（总时长上限约 30s），兼顾精度与速度
        valid_slices.sort(key=lambda item: item[0], reverse=True)
        weighted_vecs: list[np.ndarray] = []
        weights: list[float] = []
        accum_dur = 0.0
        for _, dur, clip in valid_slices[:12]:
            if accum_dur >= 30.0 and weighted_vecs:
                break
            vec = extract_speaker_embedding(clip, sample_rate=sample_rate, extractor=extractor)
            if vec.size > 0 and float(np.linalg.norm(vec)) > 1e-12:
                weighted_vecs.append(vec)
                weights.append(dur)
                accum_dur += dur

        if weighted_vecs:
            w = np.asarray(weights, dtype=np.float32)[:, None]
            stacked = np.stack(weighted_vecs, axis=0)
            avg = np.sum(stacked * w, axis=0) / float(np.sum(w))
            return _l2_normalize(avg)

    # 若全部单段都短于 0.4s，拼接后尝试提取一次
    if fallback_slices:
        concat = np.concatenate([c for _, c in fallback_slices])
        if concat.size >= int(0.25 * sample_rate):
            return extract_speaker_embedding(concat, sample_rate=sample_rate, extractor=extractor)

    return np.zeros(0, dtype=np.float32)


def diarize_window(
    samples: np.ndarray,
    *,
    chunk_index: int = 0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    sample_rate: int = 16000,
    segmentation_model_path: Path | None = None,
    embedding_model_path: Path | None = None,
    cluster_threshold: float = 0.55,
    voiceprint_store: VoiceprintStore | None = None,
    voiceprint_threshold: float = 0.58,
    voiceprint_min_margin: float = 0.05,
    num_threads: int = 4,
    provider: str = "cpu",
    diarizer: Any = None,
    extractor: Any = None,
) -> WindowSpeakerData:
    """对单个时间窗执行 Pyannote+CAM++ 说话人分离、声纹提取与花名册匹配。"""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration = float(audio.size) / float(sample_rate) if sample_rate > 0 else 0.0
    win_end = float(end_sec) if end_sec is not None else float(start_sec) + duration

    if audio.size == 0:
        return WindowSpeakerData(
            chunk_index=chunk_index,
            start_sec=float(start_sec),
            end_sec=win_end,
            segments=[],
            profiles=[],
        )

    diar = diarizer
    if diar is None:
        if segmentation_model_path is None or embedding_model_path is None:
            raise ValueError(
                "必须提供 diarizer 或同时提供 segmentation_model_path 与 embedding_model_path。"
            )
        diar = create_speaker_diarizer(
            segmentation_model_path,
            embedding_model_path,
            cluster_threshold=cluster_threshold,
            num_threads=num_threads,
            provider=provider,
        )

    ext = extractor
    if ext is None:
        if embedding_model_path is None:
            raise ValueError("必须提供 extractor 或 embedding_model_path。")
        ext = create_embedding_extractor(
            embedding_model_path,
            num_threads=num_threads,
            provider=provider,
        )

    raw_result = diar.process(audio)
    raw_segments = raw_result.sort_by_start_time()

    grouped_ranges: dict[str, list[tuple[float, float]]] = {}
    ordered_speakers: list[str] = []
    parsed_raw: list[tuple[float, float, str]] = []
    for seg in raw_segments:
        rel_s = max(0.0, float(seg.start))
        rel_e = min(duration, float(seg.end))
        if rel_e <= rel_s:
            continue
        spk_label = f"SPK_{int(seg.speaker):02d}"
        parsed_raw.append((rel_s, rel_e, spk_label))
        if spk_label not in grouped_ranges:
            grouped_ranges[spk_label] = []
            ordered_speakers.append(spk_label)
        grouped_ranges[spk_label].append((rel_s, rel_e))

    profiles: list[LocalSpeakerProfile] = []
    match_map: dict[str, tuple[str, float]] = {}
    for spk_label in ordered_speakers:
        ranges = grouped_ranges[spk_label]
        total_speech = sum(e - s for s, e in ranges)
        emb = _compute_speaker_profile_embedding(
            audio,
            ranges,
            sample_rate=sample_rate,
            extractor=ext,
        )
        matched_name = ""
        match_score = 0.0
        if voiceprint_store is not None and emb.size > 0:
            matched_name, match_score = voiceprint_store.match(
                emb,
                threshold=voiceprint_threshold,
                min_margin=voiceprint_min_margin,
            )
        match_map[spk_label] = (matched_name, match_score)
        profiles.append(
            LocalSpeakerProfile(
                local_speaker=spk_label,
                matched_name=matched_name,
                match_score=match_score,
                total_speech_sec=round(total_speech, 3),
                embedding=[round(float(x), 6) for x in emb.tolist()],
            )
        )

    segments: list[SpeakerSegment] = []
    for rel_s, rel_e, spk_label in parsed_raw:
        m_name, m_score = match_map.get(spk_label, ("", 0.0))
        segments.append(
            SpeakerSegment(
                rel_start_sec=round(rel_s, 3),
                rel_end_sec=round(rel_e, 3),
                local_speaker=spk_label,
                matched_name=m_name,
                match_score=m_score,
            )
        )

    return WindowSpeakerData(
        chunk_index=chunk_index,
        start_sec=round(float(start_sec), 3),
        end_sec=round(win_end, 3),
        segments=segments,
        profiles=profiles,
    )


def cluster_cross_chunk_speakers(
    windows: Sequence[WindowSpeakerData],
    *,
    cluster_threshold: float = 0.55,
) -> dict[tuple[int, str], str]:
    """对整场会议多个切片窗口的说话人声纹执行跨片全局聚类（纯 numpy 平均连接凝聚聚类）。

    参数语义：
    - `cluster_threshold` 表示**最大允许余弦距离**（取值 `(0, 1)`，默认 `0.55`），
      等价于**最小平均余弦相似度** `min_similarity = 1.0 - cluster_threshold`（默认 `0.45`）。
      当两个簇之间所有成员对的平均余弦相似度 `>= 1.0 - cluster_threshold` 时合并。
    - 已命中声纹花名册（`matched_name` 非空）的说话人直接映射到其真名，不参与匿名编号。
    - 未命中花名册的说话人按各聚类簇在整场会议中的首次出现时间顺序，赋予全局稳定标签
      `发言人 1`、`发言人 2`、`发言人 3`...
    """
    mapping: dict[tuple[int, str], str] = {}
    min_similarity = 1.0 - float(cluster_threshold)

    # 收集每个 (chunk_index, local_speaker) 的首次出现绝对时间
    first_seen: dict[tuple[int, str], float] = {}
    for win in windows:
        for seg in win.segments:
            key = (win.chunk_index, seg.local_speaker)
            abs_t = float(win.start_sec) + float(seg.rel_start_sec)
            if key not in first_seen or abs_t < first_seen[key]:
                first_seen[key] = abs_t

    unmatched_items: list[tuple[float, tuple[int, str], np.ndarray]] = []
    no_emb_items: list[tuple[float, tuple[int, str]]] = []
    seen_keys: set[tuple[int, str]] = set()

    for win in windows:
        for prof in win.profiles:
            key = (win.chunk_index, prof.local_speaker)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            clean_matched = prof.matched_name.strip()
            if clean_matched:
                mapping[key] = clean_matched
                continue

            appear_t = first_seen.get(key, float(win.start_sec))
            vec = _l2_normalize(prof.embedding)
            if vec.size == 0 or float(np.linalg.norm(vec)) <= 1e-12:
                no_emb_items.append((appear_t, key))
            else:
                unmatched_items.append((appear_t, key, vec))

    # 按维度分组聚类（通常全部为统一维度如 192/512），兼容异常混维防御
    clusters: list[tuple[float, list[tuple[int, str]]]] = []
    if unmatched_items:
        unmatched_items.sort(key=lambda item: (item[0], item[1][0], item[1][1]))
        dim_groups: dict[int, list[tuple[float, tuple[int, str], np.ndarray]]] = {}
        for item in unmatched_items:
            dim_groups.setdefault(int(item[2].size), []).append(item)

        for group in dim_groups.values():
            n = len(group)
            emb_mat = np.stack([item[2] for item in group], axis=0)
            sim_mat = np.matmul(emb_mat, emb_mat.T)
            active_clusters: list[list[int]] = [[i] for i in range(n)]

            while len(active_clusters) > 1:
                best_sim = -2.0
                best_pair: tuple[int, int] | None = None
                num_c = len(active_clusters)
                for i in range(num_c):
                    idx_i = active_clusters[i]
                    for j in range(i + 1, num_c):
                        idx_j = active_clusters[j]
                        sub = sim_mat[np.ix_(idx_i, idx_j)]
                        avg_sim = float(np.mean(sub))
                        if avg_sim > best_sim:
                            best_sim = avg_sim
                            best_pair = (i, j)
                if best_pair is None or best_sim < min_similarity:
                    break
                i, j = best_pair
                active_clusters[i] = active_clusters[i] + active_clusters[j]
                active_clusters.pop(j)

            for member_indices in active_clusters:
                earliest = min(group[idx][0] for idx in member_indices)
                keys = [group[idx][1] for idx in member_indices]
                clusters.append((earliest, keys))

    for appear_t, key in no_emb_items:
        clusters.append((appear_t, [key]))

    clusters.sort(key=lambda item: (item[0], item[1][0][0], item[1][0][1]))
    for label_idx, (_, keys) in enumerate(clusters, start=1):
        label = f"发言人 {label_idx}"
        for key in keys:
            mapping[key] = label

    return mapping


def propagate_screen_name_hints(
    utterance_speakers: Sequence[tuple[str, str]],
    *,
    min_majority_ratio: float = 0.6,
) -> dict[str, str]:
    """根据画面识别到的说话人姓名线索，为同一全局声纹簇传播统一真名。

    规则：
    - 统计每个全局声纹标签（如 `发言人 2`）关联到的全部非空有效姓名线索；
    - 仅当最高票真名不存在平票且占比 `>= min_majority_ratio`（默认 60%）时，
      输出 `{global_speaker_label: top_name}`，避免不同真名冲突导致误标。
    """
    votes: dict[str, Counter[str]] = {}
    for global_label, raw_hint in utterance_speakers:
        label = str(global_label or "").strip()
        hint = str(raw_hint or "").strip()
        if not label or not hint:
            continue
        if hint.lower() in _GENERIC_NAME_HINTS:
            continue
        if label not in votes:
            votes[label] = Counter()
        votes[label][hint] += 1

    resolved: dict[str, str] = {}
    for label, counter in votes.items():
        total = sum(counter.values())
        if total <= 0:
            continue
        ranked = counter.most_common(2)
        top_name, top_count = ranked[0]
        if len(ranked) >= 2 and ranked[1][1] == top_count:
            continue
        if (top_count / total) >= float(min_majority_ratio):
            resolved[label] = top_name

    return resolved


__all__ = [
    "LocalSpeakerProfile",
    "SpeakerSegment",
    "VoiceprintStore",
    "WindowSpeakerData",
    "cluster_cross_chunk_speakers",
    "create_embedding_extractor",
    "create_speaker_diarizer",
    "diarize_window",
    "extract_speaker_embedding",
    "propagate_screen_name_hints",
]
