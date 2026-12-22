"""配置与环境变量加载模块。"""

from __future__ import annotations

import os
import shutil
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_executable_path(value: Path | str) -> Path:
    raw = str(value).strip()
    p = Path(raw).expanduser() if raw else Path("")
    if raw and "/" not in raw and "\\" not in raw and len(p.parts) == 1:
        found = shutil.which(str(p))
        if found:
            return Path(found)
    return p


def _resolve_orca_cli_path(value: Path | str = "orca") -> Path:
    raw = str(value).strip()
    if not raw or raw == "orca":
        env_cmd = os.environ.get("ORCA_CLI_COMMAND", "").strip()
        if env_cmd:
            return Path(env_cmd).expanduser()
        found = shutil.which("orca")
        if found:
            return Path(found)
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidate = (
                Path(local_app_data)
                / "Programs"
                / "orca"
                / "resources"
                / "bin"
                / "orca.exe"
            )
            if candidate.is_file():
                return candidate
        return Path("orca")
    return _resolve_executable_path(value)


class PathsConfig(BaseModel):
    records_root: Path = Field(default_factory=lambda: PROJECT_ROOT / "records")
    glossary_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "records" / "_config" / "glossary.md"
    )
    template_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT
        / "records"
        / "_config"
        / "templates"
        / "default.md"
    )
    ffmpeg_path: Path = Field(default_factory=lambda: _resolve_executable_path("ffmpeg"))
    ffprobe_path: Path = Field(default_factory=lambda: _resolve_executable_path("ffprobe"))
    orca_cli_path: Path = Field(default_factory=_resolve_orca_cli_path)

    @field_validator("ffmpeg_path", "ffprobe_path", mode="after")
    @classmethod
    def _validate_executable_path(cls, value: Path) -> Path:
        return _resolve_executable_path(value)

    @field_validator("orca_cli_path", mode="after")
    @classmethod
    def _validate_orca_cli_path(cls, value: Path) -> Path:
        return _resolve_orca_cli_path(value)


class CaptureConfig(BaseModel):
    audio_mode: Literal["dual_track", "remote_only"] = "dual_track"
    capture_target: str = "auto"
    frame_sample_interval_sec: float = Field(default=2.0, gt=0)
    frame_stabilize_sec: float = Field(default=1.5, ge=0)
    frame_min_gap_sec: float = Field(default=5.0, ge=0)
    frame_diff_threshold: float = Field(default=0.035, gt=0, lt=1)
    frame_max_width: int = Field(default=1920, gt=0)
    frame_webp_quality: int = Field(default=90, ge=1, le=100)
    hotkey_toggle: str = "alt+shift+r"
    hotkey_mark: str = "ctrl+shift+m"
    hotkey_pause: str = "ctrl+shift+p"
    overlay_exclude_from_capture: bool = True


class TranscribeConfig(BaseModel):
    gemini_model: str = "gemini-3.8-flash"
    chunk_duration_sec: int = Field(default=480, gt=0)
    chunk_overlap_sec: int = Field(default=5, ge=0)
    max_concurrency: int = Field(default=3, ge=1)
    live_transcribe_enabled: bool = True
    max_concurrent_meetings: int = Field(default=3, ge=1)
    global_max_api_concurrency: int = Field(default=6, ge=1)
    mic_vad_noise_db: float = -35.0
    mic_vad_min_silence_sec: float = Field(default=1.2, gt=0)
    mic_merge_gap_sec: float = Field(default=1.5, ge=0)


class OrcaConfig(BaseModel):
    automation_id: str = ""
    auto_trigger: bool = True


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    orca: OrcaConfig = Field(default_factory=OrcaConfig)
    config_file: Path | None = Field(default=None, exclude=True)


def resolve_config_path(config_path: Path | str | None = None) -> Path:
    """定位 config.toml 文件：显式参数 > 环境变量 > 当前目录 > 项目根目录。"""
    if config_path is not None:
        return Path(config_path).expanduser().resolve()

    env_cfg = os.environ.get("MEETING_ASSISTANT_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser().resolve()

    cwd_cfg = Path.cwd() / "config.toml"
    if cwd_cfg.is_file():
        return cwd_cfg.resolve()

    project_cfg = PROJECT_ROOT / "config.toml"
    if project_cfg.is_file():
        return project_cfg.resolve()

    return project_cfg


def load_env(config_dir: Path | None = None) -> None:
    """按优先级加载 .env 到内存环境变量（绝不覆盖已显式设置的环境变量，也不打印任何密钥）。"""
    candidates: list[Path] = []
    if config_dir is not None:
        candidates.append(config_dir / ".env")
    candidates.append(Path.cwd() / ".env")
    candidates.append(PROJECT_ROOT / ".env")

    seen: set[Path] = set()
    for env_file in candidates:
        resolved = env_file.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            load_dotenv(resolved, override=False)


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """加载强类型配置与 .env 环境变量。"""
    resolved_path = resolve_config_path(config_path)
    load_env(resolved_path.parent)

    if resolved_path.is_file():
        with resolved_path.open("rb") as fh:
            raw = tomllib.load(fh)
    else:
        raw = {}

    cfg = AppConfig.model_validate(raw)
    cfg.config_file = resolved_path if resolved_path.is_file() else None
    return cfg


def get_gemini_api_key() -> str:
    """从当前环境变量中读取 GEMINI_API_KEY。"""
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "未检测到 GEMINI_API_KEY 环境变量，请在项目根目录 .env 中配置后重试。"
        )
    return key


def redact_secret(text: str, secret: str | None = None) -> str:
    """在写入日志或状态错误前脱敏可能包含的密钥。"""
    if not text:
        return text
    token = secret if secret is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text
