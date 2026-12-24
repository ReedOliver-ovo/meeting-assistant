"""本地语音引擎（sherpa-onnx）模型注册表、状态检查与安全下载模块。"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import requests

ModelComponent = Literal["vad", "speaker", "asr"]
VALID_MODEL_COMPONENTS = frozenset({"vad", "speaker", "asr"})


@dataclass(frozen=True)
class ModelSpec:
    """单个本地语音模型元数据定义。"""

    key: str
    component: ModelComponent
    filename: str
    url: str
    archive: bool = False
    extract_dir: str = ""
    description: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "silero_vad": ModelSpec(
        key="silero_vad",
        component="vad",
        filename="silero_vad_v5.onnx",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
        archive=False,
        description="Silero VAD v5 语音活动检测模型",
    ),
    "speaker_segmentation": ModelSpec(
        key="speaker_segmentation",
        component="speaker",
        filename="sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        archive=True,
        extract_dir="sherpa-onnx-pyannote-segmentation-3-0",
        description="Pyannote 3.0 说话人分割模型",
    ),
    "speaker_embedding": ModelSpec(
        key="speaker_embedding",
        component="speaker",
        filename="3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        archive=False,
        description="3D-Speaker CAM++ 中英双语声纹提取模型",
    ),
    "asr:firered-asr2-ctc": ModelSpec(
        key="asr:firered-asr2-ctc",
        component="asr",
        filename="sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2",
        archive=True,
        extract_dir="sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25",
        description="FireRedASR2-CTC 中英混合离线语音识别模型（int8，默认）",
    ),
    "asr:sense-voice": ModelSpec(
        key="asr:sense-voice",
        component="asr",
        filename="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        archive=True,
        extract_dir="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
        description="SenseVoice 多语种离线语音识别模型（int8）",
    ),
    "asr:paraformer-zh": ModelSpec(
        key="asr:paraformer-zh",
        component="asr",
        filename="sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2",
        archive=True,
        extract_dir="sherpa-onnx-paraformer-zh-int8-2025-10-07",
        description="Paraformer-ZH 中文离线语音识别模型（int8）",
    ),
    "asr:qwen3-asr": ModelSpec(
        key="asr:qwen3-asr",
        component="asr",
        filename="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
        archive=True,
        extract_dir="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        description="Qwen3-ASR 0.6B 支持热词注入的离线语音识别模型（int8）",
    ),
}


def get_required_model_keys(
    asr_preset: str,
    components: set[str] | None = None,
) -> list[str]:
    """根据 ASR 档位与所需组件返回对应的模型注册表键列表。"""
    normalized_preset = str(asr_preset or "").strip().lower()
    asr_key = f"asr:{normalized_preset}"
    if components is None:
        selected = set(VALID_MODEL_COMPONENTS)
    else:
        selected = {str(c).strip().lower() for c in components if str(c).strip()}
        invalid = selected - VALID_MODEL_COMPONENTS
        if invalid:
            raise ValueError(
                f"未知的本地语音组件：{sorted(invalid)}；仅支持 vad、speaker、asr。"
            )

    keys: list[str] = []
    if "vad" in selected:
        keys.append("silero_vad")
    if "speaker" in selected:
        keys.extend(["speaker_segmentation", "speaker_embedding"])
    if "asr" in selected:
        if asr_key not in MODEL_REGISTRY:
            valid_presets = sorted(
                k.split(":", 1)[1] for k in MODEL_REGISTRY if k.startswith("asr:")
            )
            raise ValueError(
                f"未知的本地 ASR 档位 {asr_preset!r}：仅支持 {' | '.join(valid_presets)}。"
            )
        keys.append(asr_key)
    return keys


def _pick_onnx_file(directory: Path, preferred_names: tuple[str, ...]) -> Path | None:
    """在目录中按优先级匹配 ONNX 模型文件（兼容 int8 与 fp32 命名）。"""
    if not directory.is_dir():
        return None
    for name in preferred_names:
        candidate = directory / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    onnx_files = sorted(
        p for p in directory.glob("*.onnx") if p.is_file() and p.stat().st_size > 0
    )
    if onnx_files:
        for p in onnx_files:
            if ".int8." in p.name:
                return p
        return onnx_files[0]
    return None


def _pick_pattern_onnx(directory: Path, prefix: str) -> Path | None:
    """按前缀优先匹配 `prefix.int8.onnx` -> `prefix.onnx` -> `*prefix*.onnx`。"""
    if not directory.is_dir():
        return None
    for candidate_name in (f"{prefix}.int8.onnx", f"{prefix}.onnx"):
        candidate = directory / candidate_name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    matched = sorted(
        p
        for p in directory.glob(f"*{prefix}*.onnx")
        if p.is_file() and p.stat().st_size > 0
    )
    if matched:
        for p in matched:
            if ".int8." in p.name:
                return p
        return matched[0]
    return None


def _dir_total_size(path: Path) -> int:
    """计算文件或目录的总字节数。"""
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def resolve_model_artifact(models_dir: Path, model_key: str) -> dict[str, Path] | None:
    """解析指定模型键在本地目录中已就绪的真实文件映射；未就绪则返回 None。"""
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        raise ValueError(f"未知的模型键：{model_key!r}")

    if not spec.archive:
        target = models_dir / spec.filename
        if target.is_file() and target.stat().st_size > 0:
            return {"model": target}
        return None

    model_dir = models_dir / spec.extract_dir
    if not model_dir.is_dir():
        return None

    if model_key == "speaker_segmentation":
        model_file = _pick_onnx_file(model_dir, ("model.int8.onnx", "model.onnx"))
        if model_file is None:
            return None
        return {"model": model_file, "dir": model_dir}

    if model_key in {"asr:firered-asr2-ctc", "asr:sense-voice", "asr:paraformer-zh"}:
        model_file = _pick_onnx_file(model_dir, ("model.int8.onnx", "model.onnx"))
        tokens_file = model_dir / "tokens.txt"
        if model_file is None or not tokens_file.is_file() or tokens_file.stat().st_size == 0:
            return None
        return {"model": model_file, "tokens": tokens_file, "dir": model_dir}

    if model_key == "asr:qwen3-asr":
        conv_frontend = _pick_pattern_onnx(model_dir, "conv_frontend")
        encoder = _pick_pattern_onnx(model_dir, "encoder")
        decoder = _pick_pattern_onnx(model_dir, "decoder")
        tokenizer_dir = model_dir / "tokenizer"
        tokenizer_json = model_dir / "tokenizer.json"
        tokenizer: Path | None = None
        if tokenizer_dir.is_dir():
            tokenizer = tokenizer_dir
        elif tokenizer_json.is_file() and tokenizer_json.stat().st_size > 0:
            tokenizer = tokenizer_json
        if not (conv_frontend and encoder and decoder and tokenizer):
            return None
        return {
            "conv_frontend": conv_frontend,
            "encoder": encoder,
            "decoder": decoder,
            "tokenizer": tokenizer,
            "dir": model_dir,
        }

    return None


def inspect_models_status(models_dir: Path, asr_preset: str) -> dict[str, dict[str, Any]]:
    """检查指定 ASR 档位所需的全部本地语音模型就绪状态、路径与磁盘占用。"""
    keys = get_required_model_keys(asr_preset)
    result: dict[str, dict[str, Any]] = {}
    for key in keys:
        spec = MODEL_REGISTRY[key]
        artifacts = resolve_model_artifact(models_dir, key)
        if artifacts is None:
            primary_path: Path | None = None
            size_bytes = 0
            ready = False
        else:
            primary_path = artifacts.get("dir") or artifacts.get("model")
            size_bytes = _dir_total_size(primary_path) if primary_path is not None else 0
            ready = True

        result[key] = {
            "key": key,
            "component": spec.component,
            "description": spec.description,
            "ready": ready,
            "path": str(primary_path) if primary_path is not None else None,
            "artifacts": {k: str(v) for k, v in (artifacts or {}).items()},
            "size_bytes": size_bytes,
            "url": spec.url,
        }
    return result


def _validate_tar_member_path(member_name: str, dest_root: Path) -> Path:
    """校验 tar 成员路径，阻断绝对路径、盘符前缀与 `..` 路径穿越。"""
    raw = member_name.replace("\\", "/")
    if not raw or raw.startswith("/"):
        raise ValueError(f"压缩包包含非法绝对路径成员：{member_name!r}")

    posix_path = PurePosixPath(raw)
    if posix_path.is_absolute():
        raise ValueError(f"压缩包包含非法绝对路径成员：{member_name!r}")

    parts = [p for p in posix_path.parts if p not in ("", ".")]
    if not parts:
        return dest_root

    # 拦截 Windows 盘符路径（例如 C:/...）与任何 .. 穿越
    if ":" in parts[0]:
        raise ValueError(f"压缩包包含非法盘符路径成员：{member_name!r}")
    if any(part == ".." for part in parts):
        raise ValueError(f"压缩包包含路径穿越成员（..）：{member_name!r}")

    target = (dest_root / Path(*parts)).resolve()
    try:
        target.relative_to(dest_root)
    except ValueError as exc:
        raise ValueError(f"压缩包成员越界逃逸目标目录：{member_name!r}") from exc
    return target


def safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    """安全解压 `.tar.bz2` 归档，严格拦截绝对路径、`..` 穿越与 symlink/hardlink 逃逸。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()

    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        validated: list[tuple[tarfile.TarInfo, Path]] = []
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(
                    f"安全拦截：压缩包包含禁止的符号链接/硬链接成员 {member.name!r} -> {member.linkname!r}"
                )
            if not (member.isdir() or member.isfile()):
                raise ValueError(
                    f"安全拦截：压缩包包含不支持的特殊文件类型成员 {member.name!r}"
                )
            target_path = _validate_tar_member_path(member.name, dest_root)
            validated.append((member, target_path))

        for member, target_path in validated:
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"无法读取压缩包文件成员：{member.name!r}")
                with src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _stream_download_file(url: str, part_path: Path, label: str) -> None:
    """使用 requests 流式下载到 `.part` 临时文件并输出简洁进度。"""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(30, 300), allow_redirects=True) as resp:
        resp.raise_for_status()
        total_raw = resp.headers.get("Content-Length") or resp.headers.get("content-length")
        total_bytes = int(total_raw) if (total_raw and total_raw.isdigit()) else 0
        downloaded = 0
        last_reported_bucket = -1

        with part_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int(downloaded * 100 / total_bytes)
                    bucket = pct // 20
                    if bucket > last_reported_bucket:
                        last_reported_bucket = bucket
                        print(
                            f"[speech] 下载 {label}: {pct}% ({_format_mb(downloaded)} / {_format_mb(total_bytes)})",
                            flush=True,
                        )
                else:
                    bucket = downloaded // (10 * 1024 * 1024)
                    if bucket > last_reported_bucket:
                        last_reported_bucket = bucket
                        print(
                            f"[speech] 下载 {label}: 已接收 {_format_mb(downloaded)}",
                            flush=True,
                        )

        if total_bytes == 0 and downloaded > 0:
            print(
                f"[speech] 下载 {label}: 完成 ({_format_mb(downloaded)})",
                flush=True,
            )


def _install_archive_atomically(
    archive_part: Path,
    models_dir: Path,
    extract_dir_name: str,
) -> Path:
    """将归档安全解压到临时目录并原子替换到 `models_dir / extract_dir_name`。"""
    staging_dir = models_dir / f".staging_{extract_dir_name}_{uuid.uuid4().hex[:8]}"
    final_dir = models_dir / extract_dir_name
    backup_dir: Path | None = None
    try:
        safe_extract_tar_bz2(archive_part, staging_dir)
        nested = staging_dir / extract_dir_name
        source_dir = nested if nested.is_dir() else staging_dir

        if final_dir.exists():
            backup_dir = models_dir / f".backup_{extract_dir_name}_{uuid.uuid4().hex[:8]}"
            os.replace(final_dir, backup_dir)

        os.replace(source_dir, final_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return final_dir
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
            try:
                os.replace(backup_dir, final_dir)
            except OSError:
                pass
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def download_models(
    models_dir: Path,
    *,
    asr_preset: str = "firered-asr2-ctc",
    components: set[str] | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """下载并校验指定组件与 ASR 档位的本地模型到 `models_dir`。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    keys = get_required_model_keys(asr_preset, components=components)
    installed: dict[str, Path] = {}

    for key in keys:
        spec = MODEL_REGISTRY[key]
        existing = None if force else resolve_model_artifact(models_dir, key)
        if existing is not None:
            primary = existing.get("dir") or existing.get("model")
            assert primary is not None
            print(f"[speech] 模型已就绪，跳过下载：{key} -> {primary}", flush=True)
            installed[key] = primary
            continue

        part_path = models_dir / f".{spec.filename}.{uuid.uuid4().hex[:8]}.part"
        print(f"[speech] 开始下载 {key} ({spec.description}) ...", flush=True)
        try:
            _stream_download_file(spec.url, part_path, key)
            if not spec.archive:
                final_file = models_dir / spec.filename
                os.replace(part_path, final_file)
                installed[key] = final_file
                print(
                    f"[speech] 已就绪：{key} -> {final_file} ({_format_mb(final_file.stat().st_size)})",
                    flush=True,
                )
            else:
                final_dir = _install_archive_atomically(part_path, models_dir, spec.extract_dir)
                part_path.unlink(missing_ok=True)
                installed[key] = final_dir
                print(
                    f"[speech] 解压完成：{key} -> {final_dir} ({_format_mb(_dir_total_size(final_dir))})",
                    flush=True,
                )

            # 二次校验解压/落盘产物完整性
            verified = resolve_model_artifact(models_dir, key)
            if verified is None:
                raise RuntimeError(
                    f"模型 {key} 下载完成后未检测到预期的 ONNX/词表文件，请使用 --force 重试。"
                )
        except Exception:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            raise

    return installed


__all__ = [
    "MODEL_REGISTRY",
    "ModelComponent",
    "ModelSpec",
    "VALID_MODEL_COMPONENTS",
    "download_models",
    "get_required_model_keys",
    "inspect_models_status",
    "resolve_model_artifact",
    "safe_extract_tar_bz2",
]
