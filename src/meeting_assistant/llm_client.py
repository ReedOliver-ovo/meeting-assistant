"""统一双协议（Gemini 原生 + OpenAI 兼容）大模型调用客户端。"""

from __future__ import annotations

import base64
import json
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from meeting_assistant.config import LlmProtocol, normalize_thinking_level, redact_secret

INLINE_PAYLOAD_LIMIT_BYTES = 18 * 1024 * 1024
DEFAULT_GLOBAL_MAX_API_CONCURRENCY = 6
MAX_API_RETRIES = 5
API_HTTP_TIMEOUT_MS = 300_000
NON_RETRYABLE_HTTP_CODES = frozenset({400, 401, 403, 404})

_OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_CODE_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_-]+)?\s*\r?\n([\s\S]*?)\r?\n```\s*$")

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
    """获取进程级全局大模型 API 并发信号量（首次创建或上限变化时受锁保护重建）。"""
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


def build_gemini_http_options(
    *,
    timeout_ms: int = API_HTTP_TIMEOUT_MS,
    base_url: str = "",
) -> types.HttpOptions:
    """构造 Gemini SDK HttpOptions；仅在 base_url 非空时注入自定义网关地址。"""
    cleaned = (base_url or "").strip().rstrip("/")
    if cleaned:
        return types.HttpOptions(timeout=timeout_ms, base_url=cleaned)
    return types.HttpOptions(timeout=timeout_ms)


def build_gemini_thinking_config(thinking_level: str = "") -> types.ThinkingConfig | None:
    """将归一化后的思考程度转换为 Gemini SDK ThinkingConfig。"""
    norm = normalize_thinking_level(thinking_level)
    if not norm:
        return None
    if norm.isdigit():
        return types.ThinkingConfig(thinking_budget=int(norm))
    level_enum = getattr(types.ThinkingLevel, norm.upper())
    return types.ThinkingConfig(thinking_level=level_enum)


def resolve_openai_chat_completions_url(base_url: str = "") -> str:
    """将用户输入的 OpenAI 兼容网关地址归一化为完整 /chat/completions 端点。"""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return f"{_OPENAI_DEFAULT_BASE_URL}/chat/completions"
    if cleaned.lower().endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def build_openai_reasoning_effort(thinking_level: str = "") -> str | None:
    """将思考程度映射为 OpenAI 兼容协议的 reasoning_effort 参数。"""
    norm = normalize_thinking_level(thinking_level)
    if not norm or norm == "0" or norm.isdigit():
        return None
    if norm == "xhigh":
        return "high"
    if norm in {"minimal", "low", "medium", "high"}:
        return norm
    return None


def transcode_audio_to_mp3_bytes(audio_path: Path, ffmpeg_path: Path) -> bytes:
    """使用 ffmpeg 将音频切片（如 Ogg/Opus）实时转为单声道 16kHz 32kbps MP3 字节流。"""
    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "32k",
        "-f",
        "mp3",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=_subprocess_no_window_flags(),
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()[-600:] if proc.stderr else ""
        raise RuntimeError(
            f"ffmpeg 转码音频为 MP3 失败（{audio_path.name}）：{stderr_text or '空输出'}"
        )
    return bytes(proc.stdout)


def extract_json_text(raw_text: str) -> str:
    """剥离可能存在的 Markdown 代码围栏，并截取最外层 JSON 对象文本。"""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return ""
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def strip_markdown_fences(raw_text: str) -> str:
    """剥离整篇响应外层多余的 ```markdown ... ``` 代码围栏。"""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return ""
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


class _OpenAIHttpError(RuntimeError):
    """封装 OpenAI 兼容接口的非 2xx HTTP 状态码错误。"""

    def __init__(self, status_code: int, message: str, response_text: str = "") -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.response_text = response_text


def _is_non_retryable_error(exc: Exception) -> bool:
    """判断是否为明显的不可重试客户端错误（400/401/403/404）；429 与 5xx 仍需重试。"""
    if isinstance(exc, genai_errors.ClientError):
        code = getattr(exc, "code", None)
        if code in NON_RETRYABLE_HTTP_CODES:
            return True
    if isinstance(exc, _OpenAIHttpError):
        if exc.status_code in NON_RETRYABLE_HTTP_CODES:
            return True
    return False


def _extract_openai_message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return ""


def _should_drop_response_format_on_400(err_text: str) -> bool:
    low = (err_text or "").lower()
    return any(
        kw in low
        for kw in (
            "response_format",
            "json_object",
            "structured output",
            "not supported",
            "unsupported",
        )
    )


def _post_openai_chat(
    *,
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    session = requests.Session()
    try:
        resp = session.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout_sec,
        )
        if resp.status_code >= 400:
            body_preview = (resp.text or "").strip()[:1000]
            raise _OpenAIHttpError(
                resp.status_code,
                f"HTTP {resp.status_code}：{body_preview or resp.reason}",
                response_text=body_preview,
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise RuntimeError(f"OpenAI 兼容接口返回了非法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("OpenAI 兼容接口响应格式异常（顶层非对象）")
        return data
    finally:
        try:
            session.close()
        except Exception:
            pass


def call_gemini_structured(
    *,
    api_key: str,
    base_url: str = "",
    model_name: str,
    thinking_level: str = "",
    prompt_text: str,
    audio_path: Path | None = None,
    frame_items: list[tuple[str, Path]],
    schema_cls: type[BaseModel],
    global_api_concurrency: int | None = None,
    genai_module: Any = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> Any:
    """调用 Gemini 多模态结构化接口：<=18MB 使用 inline bytes，超限自动回退 Files API 并删除云端文件；audio_path=None 时仅发送图文。"""
    sdk = genai_module if genai_module is not None else genai
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    audio_bytes = audio_path.read_bytes() if audio_path is not None else None
    frame_bytes_list: list[tuple[str, Path, bytes]] = []
    total_bytes = len(audio_bytes) if audio_bytes is not None else len(prompt_text.encode("utf-8"))
    for caption, fpath in frame_items:
        fbytes = fpath.read_bytes()
        total_bytes += len(fbytes)
        frame_bytes_list.append((caption, fpath, fbytes))

    use_files_api = total_bytes > INLINE_PAYLOAD_LIMIT_BYTES
    config_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": schema_cls,
        "temperature": 0.1,
    }
    thinking_cfg = build_gemini_thinking_config(thinking_level)
    if thinking_cfg is not None:
        config_kwargs["thinking_config"] = thinking_cfg
    gen_config = types.GenerateContentConfig(**config_kwargs)
    http_options = build_gemini_http_options(timeout_ms=API_HTTP_TIMEOUT_MS, base_url=base_url)
    sem = _resolve_api_semaphore(global_api_concurrency)

    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        backoff: float | None = None
        client: Any = None
        uploaded_files: list[Any] = []
        try:
            with sem:
                # 每次重试重建独立 Client，避免复用代理断连后已损坏的 TLS 连接池
                client = sdk.Client(api_key=api_key, http_options=http_options)
                contents: list[Any] = [prompt_text]
                if not use_files_api:
                    if audio_bytes is not None:
                        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"))
                    for caption, _, fbytes in frame_bytes_list:
                        contents.append(caption)
                        contents.append(types.Part.from_bytes(data=fbytes, mime_type="image/webp"))
                else:
                    if audio_path is not None:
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
                backoff = min(30.0, (2**attempt) + random.uniform(0.2, 1.2))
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
            sleeper(backoff)

    err_type = type(last_exc).__name__ if last_exc is not None else "UnknownError"
    raise RuntimeError(
        f"Gemini 调用在重试 {MAX_API_RETRIES} 次后仍失败（{err_type}）："
        f"{redact_secret(str(last_exc), api_key)}"
    ) from last_exc


def call_openai_structured(
    *,
    api_key: str,
    base_url: str = "",
    model_name: str,
    thinking_level: str = "",
    prompt_text: str,
    audio_path: Path | None = None,
    frame_items: list[tuple[str, Path]],
    schema_cls: type[BaseModel],
    ffmpeg_path: Path | None = None,
    global_api_concurrency: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> Any:
    """调用 OpenAI 兼容 /chat/completions 多模态结构化接口（audio_path 非空时转 MP3 base64，None 时仅发送图文）。"""
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    compact_schema = json.dumps(
        schema_cls.model_json_schema(),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    full_prompt = (
        f"{prompt_text.rstrip()}\n\n"
        "【严格输出格式要求】\n"
        "请仅输出一个合法的 JSON 对象（不要使用 Markdown 代码块或任何额外说明文字），"
        "字段结构必须严格符合以下 JSON Schema：\n"
        f"{compact_schema}"
    )

    content: list[dict[str, Any]] = [
        {"type": "text", "text": full_prompt},
    ]
    if audio_path is not None:
        ffmpeg_exe = ffmpeg_path if ffmpeg_path is not None else Path("ffmpeg")
        mp3_bytes = transcode_audio_to_mp3_bytes(audio_path, ffmpeg_exe)
        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
        content.append(
            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "mp3"}}
        )
    for caption, fpath in frame_items:
        img_b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        content.append({"type": "text", "text": caption})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/webp;base64,{img_b64}"},
            }
        )

    url = resolve_openai_chat_completions_url(base_url)
    reasoning_effort = build_openai_reasoning_effort(thinking_level)
    timeout_sec = API_HTTP_TIMEOUT_MS / 1000.0
    sem = _resolve_api_semaphore(global_api_concurrency)

    use_response_format = True
    last_exc: Exception | None = None

    for attempt in range(1, MAX_API_RETRIES + 1):
        backoff: float | None = None
        try:
            with sem:
                while True:
                    payload: dict[str, Any] = {
                        "model": model_name,
                        "messages": [{"role": "user", "content": content}],
                        "temperature": 0.1,
                    }
                    if use_response_format:
                        payload["response_format"] = {"type": "json_object"}
                    if reasoning_effort is not None:
                        payload["reasoning_effort"] = reasoning_effort

                    try:
                        data = _post_openai_chat(
                            url=url,
                            api_key=api_key,
                            payload=payload,
                            timeout_sec=timeout_sec,
                        )
                        break
                    except _OpenAIHttpError as exc:
                        if (
                            exc.status_code == 400
                            and use_response_format
                            and _should_drop_response_format_on_400(exc.response_text or str(exc))
                        ):
                            print(
                                "[transcribe] 当前 OpenAI 兼容网关不支持 response_format=json_object，"
                                "已自动移除该字段并立即重试..."
                            )
                            use_response_format = False
                            continue
                        raise

                raw_text = _extract_openai_message_text(data)
                if not raw_text:
                    raise RuntimeError("OpenAI 兼容接口返回了空响应文本")
                json_text = extract_json_text(raw_text)
                return schema_cls.model_validate_json(json_text)
        except Exception as exc:
            last_exc = exc
            err_type = type(exc).__name__
            safe_msg = redact_secret(str(exc), api_key)
            if _is_non_retryable_error(exc):
                print(f"[transcribe] OpenAI 兼容接口遇到不可重试错误（{err_type}）：{safe_msg}")
                raise RuntimeError(
                    f"OpenAI 兼容接口遇到不可重试错误（{err_type}）：{safe_msg}"
                ) from exc
            if attempt < MAX_API_RETRIES:
                backoff = min(30.0, (2**attempt) + random.uniform(0.2, 1.2))
                print(
                    f"[transcribe] OpenAI 兼容接口调用失败（第 {attempt}/{MAX_API_RETRIES} 次，"
                    f"{err_type}），{backoff:.2f}s 后重试：{safe_msg}"
                )

        if backoff is not None:
            sleeper(backoff)

    err_type = type(last_exc).__name__ if last_exc is not None else "UnknownError"
    raise RuntimeError(
        f"OpenAI 兼容接口调用在重试 {MAX_API_RETRIES} 次后仍失败（{err_type}）："
        f"{redact_secret(str(last_exc), api_key)}"
    ) from last_exc


def call_llm_structured(
    *,
    protocol: LlmProtocol,
    api_key: str,
    base_url: str,
    model_name: str,
    thinking_level: str,
    prompt_text: str,
    audio_path: Path | None = None,
    frame_items: list[tuple[str, Path]],
    schema_cls: type[BaseModel],
    ffmpeg_path: Path | None = None,
    global_api_concurrency: int | None = None,
) -> Any:
    """统一双协议多模态结构化调用入口。"""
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
    )


def _call_gemini_markdown(
    *,
    api_key: str,
    base_url: str,
    model_name: str,
    thinking_level: str,
    system_prompt: str,
    user_prompt: str,
    frame_items: list[tuple[str, Path]],
    global_api_concurrency: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> str:
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    frame_bytes_list: list[tuple[str, Path, bytes]] = []
    total_bytes = len(system_prompt.encode("utf-8")) + len(user_prompt.encode("utf-8"))
    for caption, fpath in frame_items:
        fbytes = fpath.read_bytes()
        total_bytes += len(fbytes)
        frame_bytes_list.append((caption, fpath, fbytes))

    use_files_api = total_bytes > INLINE_PAYLOAD_LIMIT_BYTES
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": 0.2,
    }
    thinking_cfg = build_gemini_thinking_config(thinking_level)
    if thinking_cfg is not None:
        config_kwargs["thinking_config"] = thinking_cfg
    gen_config = types.GenerateContentConfig(**config_kwargs)
    http_options = build_gemini_http_options(timeout_ms=API_HTTP_TIMEOUT_MS, base_url=base_url)
    sem = _resolve_api_semaphore(global_api_concurrency)

    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        backoff: float | None = None
        client: Any = None
        uploaded_files: list[Any] = []
        try:
            with sem:
                client = genai.Client(api_key=api_key, http_options=http_options)
                contents: list[Any] = [user_prompt]
                if not use_files_api:
                    for caption, _, fbytes in frame_bytes_list:
                        contents.append(caption)
                        contents.append(types.Part.from_bytes(data=fbytes, mime_type="image/webp"))
                else:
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
                raw_text = strip_markdown_fences(getattr(response, "text", None) or "")
                if not raw_text:
                    raise RuntimeError("Gemini 返回了空的会议纪要正文")
                return raw_text
        except Exception as exc:
            last_exc = exc
            err_type = type(exc).__name__
            safe_msg = redact_secret(str(exc), api_key)
            if _is_non_retryable_error(exc):
                print(f"[minutes] Gemini 调用遇到不可重试错误（{err_type}）：{safe_msg}")
                raise RuntimeError(
                    f"Gemini 调用遇到不可重试错误（{err_type}）：{safe_msg}"
                ) from exc
            if attempt < MAX_API_RETRIES:
                backoff = min(30.0, (2**attempt) + random.uniform(0.2, 1.2))
                print(
                    f"[minutes] Gemini 调用失败（第 {attempt}/{MAX_API_RETRIES} 次，"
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
            sleeper(backoff)

    err_type = type(last_exc).__name__ if last_exc is not None else "UnknownError"
    raise RuntimeError(
        f"Gemini 纪要生成在重试 {MAX_API_RETRIES} 次后仍失败（{err_type}）："
        f"{redact_secret(str(last_exc), api_key)}"
    ) from last_exc


def _call_openai_markdown(
    *,
    api_key: str,
    base_url: str,
    model_name: str,
    thinking_level: str,
    system_prompt: str,
    user_prompt: str,
    frame_items: list[tuple[str, Path]],
    global_api_concurrency: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> str:
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    url = resolve_openai_chat_completions_url(base_url)
    reasoning_effort = build_openai_reasoning_effort(thinking_level)
    timeout_sec = API_HTTP_TIMEOUT_MS / 1000.0
    sem = _resolve_api_semaphore(global_api_concurrency)

    multimodal_content: list[dict[str, Any]] | None = None
    if frame_items:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for caption, fpath in frame_items:
            img_b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            parts.append({"type": "text", "text": caption})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/webp;base64,{img_b64}"},
                }
            )
        multimodal_content = parts

    include_images = multimodal_content is not None
    last_exc: Exception | None = None

    for attempt in range(1, MAX_API_RETRIES + 1):
        backoff: float | None = None
        try:
            with sem:
                while True:
                    user_content: Any = multimodal_content if include_images else user_prompt
                    payload: dict[str, Any] = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                        "temperature": 0.2,
                    }
                    if reasoning_effort is not None:
                        payload["reasoning_effort"] = reasoning_effort

                    try:
                        data = _post_openai_chat(
                            url=url,
                            api_key=api_key,
                            payload=payload,
                            timeout_sec=timeout_sec,
                        )
                        break
                    except _OpenAIHttpError as exc:
                        if exc.status_code == 400 and include_images:
                            print(
                                f"[minutes] 模型 `{model_name}` 不支持多模态图片输入（HTTP 400），"
                                "已自动降级为纯文本模式重试生成纪要..."
                            )
                            include_images = False
                            continue
                        raise

                raw_text = strip_markdown_fences(_extract_openai_message_text(data))
                if not raw_text:
                    raise RuntimeError("OpenAI 兼容接口返回了空的会议纪要正文")
                return raw_text
        except Exception as exc:
            last_exc = exc
            err_type = type(exc).__name__
            safe_msg = redact_secret(str(exc), api_key)
            if _is_non_retryable_error(exc):
                print(f"[minutes] OpenAI 兼容接口遇到不可重试错误（{err_type}）：{safe_msg}")
                raise RuntimeError(
                    f"OpenAI 兼容接口遇到不可重试错误（{err_type}）：{safe_msg}"
                ) from exc
            if attempt < MAX_API_RETRIES:
                backoff = min(30.0, (2**attempt) + random.uniform(0.2, 1.2))
                print(
                    f"[minutes] OpenAI 兼容接口调用失败（第 {attempt}/{MAX_API_RETRIES} 次，"
                    f"{err_type}），{backoff:.2f}s 后重试：{safe_msg}"
                )

        if backoff is not None:
            sleeper(backoff)

    err_type = type(last_exc).__name__ if last_exc is not None else "UnknownError"
    raise RuntimeError(
        f"OpenAI 兼容接口纪要生成在重试 {MAX_API_RETRIES} 次后仍失败（{err_type}）："
        f"{redact_secret(str(last_exc), api_key)}"
    ) from last_exc


def call_llm_markdown(
    *,
    protocol: LlmProtocol,
    api_key: str,
    base_url: str,
    model_name: str,
    thinking_level: str,
    system_prompt: str,
    user_prompt: str,
    frame_items: list[tuple[str, Path]],
    global_api_concurrency: int | None = None,
) -> str:
    """统一双协议 Markdown 纪要生成调用入口（支持视觉关键帧与纯文本模型自动降级）。"""
    if protocol == "openai":
        return _call_openai_markdown(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            thinking_level=thinking_level,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frame_items=frame_items,
            global_api_concurrency=global_api_concurrency,
        )
    return _call_gemini_markdown(
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        thinking_level=thinking_level,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        frame_items=frame_items,
        global_api_concurrency=global_api_concurrency,
    )
