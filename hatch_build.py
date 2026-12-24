"""Hatchling 自定义构建钩子：在 Windows 可编辑安装时自动编译无黑框原生启动器。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface
except ImportError:
    class BuildHookInterface:  # type: ignore[no-redef]
        def __init__(self, root: str = "", *args: Any, **kwargs: Any) -> None:
            self.root = root


_CSC_CANDIDATES = (
    Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
    Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
)


def _find_csc_exe() -> Path | None:
    for candidate in _CSC_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def build_windows_launcher(project_root: Path, *, force: bool = False) -> Path | None:
    """在 Windows 上增量编译根目录的 MeetingAssistant.exe；失败时仅警告不阻断安装。"""
    if sys.platform != "win32":
        return None

    cs_path = project_root / "launcher" / "MeetingAssistant.cs"
    icon_path = project_root / "src" / "meeting_assistant" / "assets" / "app-icon.ico"
    exe_path = project_root / "MeetingAssistant.exe"

    if not cs_path.is_file() or not icon_path.is_file():
        return None

    if not force and exe_path.is_file():
        try:
            if exe_path.stat().st_mtime_ns >= max(
                cs_path.stat().st_mtime_ns,
                icon_path.stat().st_mtime_ns,
            ):
                return exe_path
        except OSError:
            pass

    csc = _find_csc_exe()
    if csc is None:
        print(
            "[meeting-assistant] 警告：未找到 .NET Framework 4 的 csc.exe，已跳过 MeetingAssistant.exe 自动编译。",
            file=sys.stderr,
        )
        return None

    cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/utf8output",
        f"/win32icon:{icon_path}",
        f"/out:{exe_path}",
        str(cs_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(
            f"[meeting-assistant] 警告：自动编译 MeetingAssistant.exe 失败（{exc}），已跳过。",
            file=sys.stderr,
        )
        return None

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        suffix = f"：{detail}" if detail else ""
        print(
            f"[meeting-assistant] 警告：csc.exe 编译 MeetingAssistant.exe 返回退出码 {proc.returncode}{suffix}，已跳过。",
            file=sys.stderr,
        )
        return None

    return exe_path


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable":
            build_windows_launcher(Path(self.root))
