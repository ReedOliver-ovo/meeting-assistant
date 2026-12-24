"""配置与环境变量加载模块。"""

from __future__ import annotations

import os
import shutil
import tomllib
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LlmProtocol = Literal["gemini", "openai"]
MinutesMode = Literal["auto", "local", "orca", "none"]
PublishProvider = Literal["ssh", "local_only"]
AsrFusionMode = Literal["hybrid", "local_asr_llm_vision", "local_only", "cloud_only"]
LocalAsrPreset = Literal["firered-asr2-ctc", "sense-voice", "paraformer-zh", "qwen3-asr"]
LocalSpeechProvider = Literal["cpu", "cuda"]
VALID_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})
VALID_LLM_PROTOCOLS = frozenset({"gemini", "openai"})
VALID_PUBLISH_PROVIDERS = frozenset({"ssh", "local_only"})
VALID_ASR_FUSION_MODES = frozenset(
    {"hybrid", "local_asr_llm_vision", "local_only", "cloud_only"}
)
VALID_LOCAL_ASR_PRESETS = frozenset(
    {"firered-asr2-ctc", "sense-voice", "paraformer-zh", "qwen3-asr"}
)
VALID_LOCAL_SPEECH_PROVIDERS = frozenset({"cpu", "cuda"})
_TRUE_BOOL_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_BOOL_VALUES = frozenset({"false", "0", "no", "off"})


def normalize_thinking_level(value: str | int | None) -> str:
    """统一校验并归一化思考程度配置。

    支持：
    - None / 空串 / "default" / "auto" -> ""（沿用模型默认行为）
    - "off" / "none" -> "0"
    - minimal | low | medium | high | xhigh（忽略大小写）-> 小写档位名
    - 非负整数或纯数字字符串（如 0 / "2048"）-> 规范数字字符串
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError(
            f"无效的思考程度配置 {value!r}：可选档位为 minimal | low | medium | high | xhigh、"
            "off | none | default | auto，或非负整数 token 预算（如 0 / 2048）。"
        )
    if isinstance(value, int):
        if value < 0:
            raise ValueError(
                f"无效的思考程度配置 {value!r}：token 预算必须为非负整数，"
                "或使用 minimal | low | medium | high | xhigh 档位。"
            )
        return str(value)

    raw = str(value).strip().lower()
    if not raw or raw in {"default", "auto"}:
        return ""
    if raw in {"off", "none"}:
        return "0"
    if raw in VALID_THINKING_LEVELS:
        return raw
    if raw.isdigit():
        return str(int(raw))

    raise ValueError(
        f"无效的思考程度配置 {value!r}：可选档位为 minimal | low | medium | high | xhigh、"
        "off | none | default | auto，或非负整数 token 预算（如 0 / 2048）。"
    )


def _normalize_protocol(value: Any, *, allow_empty: bool = False, field_name: str = "api_protocol") -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        if allow_empty:
            return ""
        return "gemini"
    if raw not in VALID_LLM_PROTOCOLS:
        raise ValueError(
            f"无效的 {field_name} 配置 {value!r}：仅支持 gemini 或 openai。"
        )
    return raw


def _normalize_publish_provider(value: Any, *, field_name: str = "publish.provider") -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "ssh"
    if raw not in VALID_PUBLISH_PROVIDERS:
        raise ValueError(
            f"无效的 {field_name} 配置 {value!r}：仅支持 ssh 或 local_only。"
        )
    return raw


def _normalize_asr_fusion_mode(
    value: Any, *, field_name: str = "local_speech.asr_fusion_mode"
) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "hybrid"
    if raw not in VALID_ASR_FUSION_MODES:
        raise ValueError(
            f"无效的 {field_name} 配置 {value!r}：仅支持 hybrid | local_asr_llm_vision | local_only | cloud_only。"
        )
    return raw


def _normalize_local_asr_preset(
    value: Any, *, field_name: str = "local_speech.asr_preset"
) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "firered-asr2-ctc"
    if raw not in VALID_LOCAL_ASR_PRESETS:
        raise ValueError(
            f"无效的 {field_name} 配置 {value!r}：仅支持 firered-asr2-ctc | sense-voice | paraformer-zh | qwen3-asr。"
        )
    return raw


def _normalize_local_speech_provider(
    value: Any, *, field_name: str = "local_speech.provider"
) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "cpu"
    if raw not in VALID_LOCAL_SPEECH_PROVIDERS:
        raise ValueError(
            f"无效的 {field_name} 配置 {value!r}：仅支持 cpu 或 cuda。"
        )
    return raw


def _normalize_optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def _parse_bool_env(value: str, *, field_name: str) -> bool:
    raw = value.strip().lower()
    if raw in _TRUE_BOOL_VALUES:
        return True
    if raw in _FALSE_BOOL_VALUES:
        return False
    raise ValueError(
        f"无效的 {field_name} 配置 {value!r}：仅支持 true/1/yes/on 或 false/0/no/off。"
    )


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


class LlmConfig(BaseModel):
    api_protocol: LlmProtocol = "gemini"
    base_url: str = ""

    @field_validator("api_protocol", mode="before")
    @classmethod
    def _validate_api_protocol(cls, value: Any) -> str:
        return _normalize_protocol(value, allow_empty=False, field_name="llm.api_protocol")

    @field_validator("base_url", mode="before")
    @classmethod
    def _validate_base_url(cls, value: Any) -> str:
        return str(value or "").strip()


class TranscribeConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    transcribe_model: str = Field(
        default="gemini-3.8-flash",
        validation_alias=AliasChoices("transcribe_model", "gemini_model"),
    )
    transcribe_thinking_level: str = ""
    chunk_duration_sec: int = Field(default=480, gt=0)
    chunk_overlap_sec: int = Field(default=5, ge=0)
    max_concurrency: int = Field(default=3, ge=1)
    live_transcribe_enabled: bool = True
    max_concurrent_meetings: int = Field(default=3, ge=1)
    global_max_api_concurrency: int = Field(default=6, ge=1)
    mic_vad_noise_db: float = -35.0
    mic_vad_min_silence_sec: float = Field(default=1.2, gt=0)
    mic_merge_gap_sec: float = Field(default=1.5, ge=0)

    @field_validator("transcribe_model", mode="before")
    @classmethod
    def _validate_transcribe_model(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        return cleaned or "gemini-3.8-flash"

    @field_validator("transcribe_thinking_level", mode="before")
    @classmethod
    def _validate_thinking_level(cls, value: Any) -> str:
        return normalize_thinking_level(value)

    @property
    def gemini_model(self) -> str:
        """向后兼容旧属性名，始终映射到 transcribe_model。"""
        return self.transcribe_model

    @gemini_model.setter
    def gemini_model(self, value: str) -> None:
        cleaned = str(value or "").strip()
        self.transcribe_model = cleaned or "gemini-3.8-flash"


class MinutesConfig(BaseModel):
    mode: MinutesMode = "auto"
    minutes_model: str = ""
    minutes_thinking_level: str = ""
    api_protocol: Literal["", "gemini", "openai"] = ""
    base_url: str = ""
    include_keyframes: bool = True
    max_keyframes: int = Field(default=8, ge=0, le=16)

    @field_validator("minutes_model", "base_url", mode="before")
    @classmethod
    def _strip_optional_str(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("minutes_thinking_level", mode="before")
    @classmethod
    def _validate_minutes_thinking_level(cls, value: Any) -> str:
        return normalize_thinking_level(value)

    @field_validator("api_protocol", mode="before")
    @classmethod
    def _validate_minutes_protocol(cls, value: Any) -> str:
        return _normalize_protocol(value, allow_empty=True, field_name="minutes.api_protocol")


class OrcaConfig(BaseModel):
    automation_id: str = ""
    auto_trigger: bool = True


class PublishConfig(BaseModel):
    auto_publish: bool = False
    provider: PublishProvider = "ssh"
    ssh_target: str = ""
    remote_dir: str = ""
    public_base_url: str = ""
    include_mark_frames: bool = True
    mark_image_max_width: int = Field(default=1280, ge=320, le=3840)
    mark_image_quality: int = Field(default=80, ge=30, le=100)
    max_mark_frames: int = Field(default=12, ge=0, le=32)

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, value: Any) -> str:
        return _normalize_publish_provider(value, field_name="publish.provider")

    @field_validator("ssh_target", "remote_dir", mode="before")
    @classmethod
    def _strip_publish_str(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("public_base_url", mode="before")
    @classmethod
    def _normalize_public_base_url(cls, value: Any) -> str:
        return str(value or "").strip().rstrip("/")


class LocalSpeechConfig(BaseModel):
    enabled: bool = False
    vad_enabled: bool = True
    speaker_enabled: bool = True
    asr_enabled: bool = True
    asr_fusion_mode: AsrFusionMode = "hybrid"
    asr_preset: LocalAsrPreset = "firered-asr2-ctc"
    provider: LocalSpeechProvider = "cpu"
    num_threads: int = Field(default=4, ge=1, le=32)
    idle_unload_sec: int = Field(default=300, ge=0)
    vad_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    vad_min_silence_sec: float = Field(default=0.4, gt=0.0)
    vad_min_speech_sec: float = Field(default=0.25, gt=0.0)
    speaker_cluster_threshold: float = Field(default=0.55, gt=0.0, lt=1.0)
    voiceprint_threshold: float = Field(default=0.58, gt=0.0, lt=1.0)
    voiceprint_min_margin: float = Field(default=0.05, ge=0.0, lt=1.0)
    offline_fallback: bool = True
    models_dir: Path | None = None
    voices_dir: Path | None = None

    @field_validator("asr_fusion_mode", mode="before")
    @classmethod
    def _validate_asr_fusion_mode(cls, value: Any) -> str:
        return _normalize_asr_fusion_mode(value, field_name="local_speech.asr_fusion_mode")

    @field_validator("asr_preset", mode="before")
    @classmethod
    def _validate_asr_preset(cls, value: Any) -> str:
        return _normalize_local_asr_preset(value, field_name="local_speech.asr_preset")

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, value: Any) -> str:
        return _normalize_local_speech_provider(value, field_name="local_speech.provider")

    @field_validator("models_dir", "voices_dir", mode="before")
    @classmethod
    def _validate_optional_dirs(cls, value: Any) -> Path | None:
        return _normalize_optional_path(value)


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    minutes: MinutesConfig = Field(default_factory=MinutesConfig)
    orca: OrcaConfig = Field(default_factory=OrcaConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)
    local_speech: LocalSpeechConfig = Field(default_factory=LocalSpeechConfig)
    config_file: Path | None = Field(default=None, exclude=True)


def resolve_minutes_delivery(config: AppConfig) -> Literal["local", "orca", "none"]:
    """根据 minutes.mode 与 orca 配置解析最终会议纪要交付路径。"""
    mode = config.minutes.mode
    if mode == "local":
        return "local"
    if mode == "orca":
        return "orca"
    if mode == "none":
        return "none"
    # mode == "auto"
    if config.orca.automation_id.strip() and config.orca.auto_trigger:
        return "orca"
    return "local"


def resolve_minutes_protocol(config: AppConfig) -> LlmProtocol:
    """解析本地纪要生成所用底层协议（未覆写则复用 llm.api_protocol）。"""
    return config.minutes.api_protocol or config.llm.api_protocol


def resolve_minutes_base_url(config: AppConfig) -> str:
    """解析本地纪要生成所用请求地址（未覆写则复用 llm.base_url）。"""
    return config.minutes.base_url.strip() or config.llm.base_url.strip()


def resolve_minutes_model(config: AppConfig) -> str:
    """解析本地纪要生成所用模型名称（未覆写则复用 transcribe.transcribe_model）。"""
    return config.minutes.minutes_model.strip() or config.transcribe.transcribe_model.strip()


def resolve_minutes_thinking_level(config: AppConfig) -> str:
    """解析本地纪要生成所用思考程度（未覆写则复用 transcribe.transcribe_thinking_level）。"""
    return (
        config.minutes.minutes_thinking_level.strip()
        or config.transcribe.transcribe_thinking_level.strip()
    )


def resolve_local_models_dir(config: AppConfig) -> Path:
    """解析本地语音模型存储目录（未显式设置时默认落盘在 records_root/_config/models）。"""
    if config.local_speech.models_dir is not None:
        return config.local_speech.models_dir
    return config.paths.records_root / "_config" / "models"


def resolve_local_voices_dir(config: AppConfig) -> Path:
    """解析团队声纹花名册存储目录（未显式设置时默认落盘在 records_root/_config/voices）。"""
    if config.local_speech.voices_dir is not None:
        return config.local_speech.voices_dir
    return config.paths.records_root / "_config" / "voices"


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


def _apply_env_overrides(cfg: AppConfig) -> AppConfig:
    """按 env > toml > default 应用环境变量覆盖（空串不覆盖）。"""
    llm_protocol = os.environ.get("LLM_API_PROTOCOL", "").strip()
    if llm_protocol:
        cfg.llm.api_protocol = _normalize_protocol(
            llm_protocol, allow_empty=False, field_name="LLM_API_PROTOCOL"
        )  # type: ignore[assignment]

    llm_base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if llm_base_url:
        cfg.llm.base_url = llm_base_url

    transcribe_model = os.environ.get("TRANSCRIBE_MODEL", "").strip()
    if transcribe_model:
        cfg.transcribe.transcribe_model = transcribe_model

    transcribe_thinking = os.environ.get("TRANSCRIBE_THINKING_LEVEL", "").strip()
    if transcribe_thinking:
        cfg.transcribe.transcribe_thinking_level = normalize_thinking_level(transcribe_thinking)

    minutes_model = os.environ.get("MINUTES_MODEL", "").strip()
    if minutes_model:
        cfg.minutes.minutes_model = minutes_model

    minutes_thinking = os.environ.get("MINUTES_THINKING_LEVEL", "").strip()
    if minutes_thinking:
        cfg.minutes.minutes_thinking_level = normalize_thinking_level(minutes_thinking)

    minutes_protocol = os.environ.get("MINUTES_API_PROTOCOL", "").strip()
    if minutes_protocol:
        cfg.minutes.api_protocol = _normalize_protocol(
            minutes_protocol, allow_empty=False, field_name="MINUTES_API_PROTOCOL"
        )  # type: ignore[assignment]

    minutes_base_url = os.environ.get("MINUTES_BASE_URL", "").strip()
    if minutes_base_url:
        cfg.minutes.base_url = minutes_base_url

    max_concurrent = os.environ.get("MAX_CONCURRENT_MEETINGS", "").strip()
    if max_concurrent:
        try:
            parsed_int = int(max_concurrent)
        except ValueError as exc:
            raise ValueError(
                f"无效的 MAX_CONCURRENT_MEETINGS 配置 {max_concurrent!r}：必须为大于等于 1 的正整数。"
            ) from exc
        if parsed_int < 1:
            raise ValueError(
                f"无效的 MAX_CONCURRENT_MEETINGS 配置 {max_concurrent!r}：必须为大于等于 1 的正整数。"
            )
        cfg.transcribe.max_concurrent_meetings = parsed_int

    publish_auto = os.environ.get("PUBLISH_AUTO", "").strip()
    if publish_auto:
        cfg.publish.auto_publish = _parse_bool_env(publish_auto, field_name="PUBLISH_AUTO")

    publish_provider = os.environ.get("PUBLISH_PROVIDER", "").strip()
    if publish_provider:
        cfg.publish.provider = _normalize_publish_provider(
            publish_provider, field_name="PUBLISH_PROVIDER"
        )  # type: ignore[assignment]

    publish_ssh_target = os.environ.get("PUBLISH_SSH_TARGET", "").strip()
    if publish_ssh_target:
        cfg.publish.ssh_target = publish_ssh_target

    publish_remote_dir = os.environ.get("PUBLISH_REMOTE_DIR", "").strip()
    if publish_remote_dir:
        cfg.publish.remote_dir = publish_remote_dir

    publish_base_url = os.environ.get("PUBLISH_PUBLIC_BASE_URL", "").strip()
    if publish_base_url:
        cfg.publish.public_base_url = publish_base_url.rstrip("/")

    publish_include_marks = os.environ.get("PUBLISH_INCLUDE_MARK_FRAMES", "").strip()
    if publish_include_marks:
        cfg.publish.include_mark_frames = _parse_bool_env(
            publish_include_marks, field_name="PUBLISH_INCLUDE_MARK_FRAMES"
        )

    ls_enabled = os.environ.get("LOCAL_SPEECH_ENABLED", "").strip()
    if ls_enabled:
        cfg.local_speech.enabled = _parse_bool_env(
            ls_enabled, field_name="LOCAL_SPEECH_ENABLED"
        )

    ls_fusion_mode = os.environ.get("LOCAL_SPEECH_ASR_FUSION_MODE", "").strip()
    if ls_fusion_mode:
        cfg.local_speech.asr_fusion_mode = _normalize_asr_fusion_mode(
            ls_fusion_mode, field_name="LOCAL_SPEECH_ASR_FUSION_MODE"
        )  # type: ignore[assignment]

    ls_preset = os.environ.get("LOCAL_SPEECH_ASR_PRESET", "").strip()
    if ls_preset:
        cfg.local_speech.asr_preset = _normalize_local_asr_preset(
            ls_preset, field_name="LOCAL_SPEECH_ASR_PRESET"
        )  # type: ignore[assignment]

    ls_provider = os.environ.get("LOCAL_SPEECH_PROVIDER", "").strip()
    if ls_provider:
        cfg.local_speech.provider = _normalize_local_speech_provider(
            ls_provider, field_name="LOCAL_SPEECH_PROVIDER"
        )  # type: ignore[assignment]

    ls_threads = os.environ.get("LOCAL_SPEECH_NUM_THREADS", "").strip()
    if ls_threads:
        try:
            parsed_threads = int(ls_threads)
        except ValueError as exc:
            raise ValueError(
                f"无效的 LOCAL_SPEECH_NUM_THREADS 配置 {ls_threads!r}：必须为 1~32 之间的整数。"
            ) from exc
        if parsed_threads < 1 or parsed_threads > 32:
            raise ValueError(
                f"无效的 LOCAL_SPEECH_NUM_THREADS 配置 {ls_threads!r}：必须为 1~32 之间的整数。"
            )
        cfg.local_speech.num_threads = parsed_threads

    ls_models_dir = os.environ.get("LOCAL_SPEECH_MODELS_DIR", "").strip()
    if ls_models_dir:
        cfg.local_speech.models_dir = Path(ls_models_dir).expanduser()

    ls_voices_dir = os.environ.get("LOCAL_SPEECH_VOICES_DIR", "").strip()
    if ls_voices_dir:
        cfg.local_speech.voices_dir = Path(ls_voices_dir).expanduser()

    return cfg


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """加载强类型配置与 .env 环境变量（优先级：系统环境变量 / .env > config.toml > 默认值）。"""
    resolved_path = resolve_config_path(config_path)
    load_env(resolved_path.parent)

    if resolved_path.is_file():
        with resolved_path.open("rb") as fh:
            raw = tomllib.load(fh)
    else:
        raw = {}

    cfg = AppConfig.model_validate(raw)
    cfg = _apply_env_overrides(cfg)
    cfg.config_file = resolved_path if resolved_path.is_file() else None
    return cfg


def get_llm_api_key(*, purpose: Literal["transcribe", "minutes"] = "transcribe") -> str:
    """从当前环境变量中读取大模型 API 密钥（向后兼容旧变量 GEMINI_API_KEY）。"""
    load_env()
    if purpose == "minutes":
        candidates = ("MINUTES_API_KEY", "LLM_API_KEY", "GEMINI_API_KEY")
    else:
        candidates = ("LLM_API_KEY", "GEMINI_API_KEY")

    for env_name in candidates:
        key = os.environ.get(env_name, "").strip()
        if key:
            return key

    raise RuntimeError(
        "未检测到 LLM_API_KEY（或兼容变量 GEMINI_API_KEY）环境变量，请在项目根目录 .env 中配置后重试。"
    )


def get_gemini_api_key() -> str:
    """向后兼容旧密钥读取入口，映射到 get_llm_api_key(purpose='transcribe')。"""
    return get_llm_api_key(purpose="transcribe")


def redact_secret(text: str, secret: str | None = None) -> str:
    """在写入日志或状态错误前脱敏可能包含的全部 API 密钥。"""
    if not text:
        return text

    tokens: list[str] = []
    if secret:
        cleaned = secret.strip()
        if cleaned:
            tokens.append(cleaned)
    for env_name in ("LLM_API_KEY", "MINUTES_API_KEY", "GEMINI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val and val not in tokens:
            tokens.append(val)

    # 按长度降序替换，防止短前缀提前截断较长密钥
    result = text
    for token in sorted(tokens, key=len, reverse=True):
        if token in result:
            result = result.replace(token, "[REDACTED]")
    return result
