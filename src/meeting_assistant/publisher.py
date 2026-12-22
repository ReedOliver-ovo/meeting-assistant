"""高熵随机链接静态发布与撤回引擎（支持 SSH/SCP 原子上线与 local_only 模式）。"""

from __future__ import annotations

import os
import posixpath
import re
import secrets
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from meeting_assistant.bundle import BundleStage, MeetingBundle, now_iso
from meeting_assistant.config import AppConfig, PublishProvider
from meeting_assistant.html_renderer import render_bundle_html

_SHARE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{12,64}$")
_SSH_COMMON_ARGS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=15")


@dataclass
class PublishResult:
    """会议纪要 HTML 发布结果。"""

    bundle_dir: Path
    html_path: Path
    share_id: str
    share_url: str
    reused_id: bool
    mark_frames_embedded: int
    provider: PublishProvider


def generate_share_id() -> str:
    """生成 24 位 URL-safe 高熵随机 ID（144-bit 熵，仅含 [A-Za-z0-9_-]）。"""
    return secrets.token_urlsafe(18)


def is_valid_share_id(share_id: str) -> bool:
    """严格校验 share_id 合法性，防止路径穿越或远端命令注入。"""
    return isinstance(share_id, str) and bool(_SHARE_ID_RE.fullmatch(share_id))


def _run_remote_cmd(cmd: list[str], *, action_desc: str) -> None:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{action_desc}失败：未找到可执行命令 `{cmd[0]}`，请确认已安装 OpenSSH 客户端。") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"退出码 {proc.returncode}"
        raise RuntimeError(f"{action_desc}失败（exit={proc.returncode}）：{detail}")


def _validate_ssh_publish_config(config: AppConfig, *, require_base_url: bool) -> tuple[str, str, str]:
    ssh_target = config.publish.ssh_target.strip()
    remote_dir = config.publish.remote_dir.strip()
    public_base_url = config.publish.public_base_url.strip().rstrip("/")

    missing: list[str] = []
    if not ssh_target:
        missing.append("publish.ssh_target (PUBLISH_SSH_TARGET)")
    if not remote_dir:
        missing.append("publish.remote_dir (PUBLISH_REMOTE_DIR)")
    if require_base_url and not public_base_url:
        missing.append("publish.public_base_url (PUBLISH_PUBLIC_BASE_URL)")

    if missing:
        raise ValueError(
            "SSH 发布配置不完整，请先在 config.toml 的 [publish] 或 .env 中填写："
            + "、".join(missing)
        )

    if ssh_target.startswith("-"):
        raise ValueError(f"无效的 publish.ssh_target 配置 {ssh_target!r}：不能以 '-' 开头。")

    return ssh_target, remote_dir, public_base_url


def _resolve_status_preserve(bundle: MeetingBundle) -> tuple[BundleStage, str | None, dict[str, object]]:
    existing = bundle.read_status()
    if existing is not None:
        return existing.stage, existing.error, dict(existing.stats)
    return "done", None, {}


def publish_bundle(
    bundle_dir: Path | str,
    config: AppConfig,
    *,
    include_mark_frames: bool | None = None,
    new_id: bool = False,
) -> PublishResult:
    """渲染 minutes.html 并按配置发布（ssh 原子上线或 local_only 仅落盘）。"""
    bundle = MeetingBundle(bundle_dir)
    render_res = render_bundle_html(
        bundle.root,
        config,
        include_mark_frames=include_mark_frames,
    )

    stage, error, existing_stats = _resolve_status_preserve(bundle)
    base_stats = {
        "html_file": render_res.html_path.name,
        "html_bytes": render_res.bytes_size,
        "mark_frames_embedded": render_res.mark_frames_embedded,
    }

    if config.publish.provider == "local_only":
        bundle.write_status(stage, error=error, stats=base_stats)
        return PublishResult(
            bundle_dir=bundle.root,
            html_path=render_res.html_path,
            share_id="",
            share_url="",
            reused_id=False,
            mark_frames_embedded=render_res.mark_frames_embedded,
            provider="local_only",
        )

    ssh_target, remote_dir, public_base_url = _validate_ssh_publish_config(
        config, require_base_url=True
    )

    existing_share_id = existing_stats.get("share_id")
    if (
        not new_id
        and isinstance(existing_share_id, str)
        and is_valid_share_id(existing_share_id)
    ):
        share_id = existing_share_id
        reused_id = True
    else:
        share_id = generate_share_id()
        reused_id = False

    remote_base = remote_dir.rstrip("/") or "/"
    remote_final = posixpath.join(remote_base, f"{share_id}.html")
    remote_tmp = posixpath.join(remote_base, f"{share_id}.html.tmp")

    # 1) 确保远端目录存在
    _run_remote_cmd(
        ["ssh", *_SSH_COMMON_ARGS, ssh_target, f"mkdir -p {shlex.quote(remote_base)}"],
        action_desc="远端创建发布目录",
    )
    # 2) 上传至临时文件，避免半截文件窗口
    _run_remote_cmd(
        ["scp", *_SSH_COMMON_ARGS, str(render_res.html_path), f"{ssh_target}:{remote_tmp}"],
        action_desc="上传会议纪要 HTML 临时文件",
    )
    # 3) 设权并原子 mv 覆盖上线
    _run_remote_cmd(
        [
            "ssh",
            *_SSH_COMMON_ARGS,
            ssh_target,
            f"chmod 644 {shlex.quote(remote_tmp)} && mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_final)}",
        ],
        action_desc="远端原子替换上线 HTML",
    )

    share_url = f"{public_base_url}/{share_id}"
    bundle.write_status(
        stage,
        error=error,
        stats={
            **base_stats,
            "share_id": share_id,
            "share_url": share_url,
            "published_at": now_iso(),
        },
    )

    return PublishResult(
        bundle_dir=bundle.root,
        html_path=render_res.html_path,
        share_id=share_id,
        share_url=share_url,
        reused_id=reused_id,
        mark_frames_embedded=render_res.mark_frames_embedded,
        provider="ssh",
    )


def unpublish_bundle(bundle_dir: Path | str, config: AppConfig) -> str | None:
    """撤回远端已发布的会议纪要 HTML 并清理 status.json 中的分享状态。"""
    bundle = MeetingBundle(bundle_dir)
    stage, error, existing_stats = _resolve_status_preserve(bundle)

    raw_share_id = existing_stats.get("share_id")
    if not isinstance(raw_share_id, str) or not raw_share_id.strip():
        return None

    share_id = raw_share_id.strip()
    if not is_valid_share_id(share_id):
        raise ValueError(f"status.json 中的 share_id 非法，已拒绝执行远端删除：{share_id!r}")

    ssh_target, remote_dir, _ = _validate_ssh_publish_config(
        config, require_base_url=False
    )

    remote_base = remote_dir.rstrip("/") or "/"
    remote_final = posixpath.join(remote_base, f"{share_id}.html")
    remote_tmp = posixpath.join(remote_base, f"{share_id}.html.tmp")

    _run_remote_cmd(
        [
            "ssh",
            *_SSH_COMMON_ARGS,
            ssh_target,
            f"rm -f {shlex.quote(remote_final)} {shlex.quote(remote_tmp)}",
        ],
        action_desc="远端撤回会议纪要 HTML",
    )

    bundle.write_status(
        stage,
        error=error,
        stats={
            "share_id": "",
            "share_url": "",
            "unpublished_at": now_iso(),
        },
    )
    return share_id
