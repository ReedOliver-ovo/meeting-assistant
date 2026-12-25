"""Windows 系统托盘助手、原生 Win32 全局热键与常驻可视化悬浮操作条。"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import signal
import sys
import threading
import time
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    from meeting_assistant.voice_studio import VoiceStudioServer

import pystray
from PIL import Image, ImageDraw

from meeting_assistant.audio_capture import AudioCaptureMode
from meeting_assistant.bundle import MeetingBundle
from meeting_assistant.config import (
    PROJECT_ROOT,
    AppConfig,
    redact_secret,
    resolve_minutes_delivery,
)
from meeting_assistant.recorder import (
    LiveRecordingSession,
    PendingFinalization,
    process_pending_recording,
)
from meeting_assistant.timeline_merger import format_mmss
from meeting_assistant.window_capture import (
    MonitorInfo,
    ensure_dpi_awareness,
    find_primary_monitor,
    list_monitors,
    resolve_target_monitor,
)

# Win32 热键常量
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_QUIT = 0x0012
WM_HOTKEY = 0x0312
PM_NOREMOVE = 0x0000

# Win32 单实例、窗口隐身与虚拟屏常量
ERROR_ALREADY_EXISTS = 183
MB_OK = 0x00000000
MB_ICONWARNING = 0x00000030
MB_ICONINFORMATION = 0x00000040
EVENT_MODIFY_STATE = 0x0002
WAIT_OBJECT_0 = 0x00000000

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2

HIGHLIGHT_BORDER_COLOR = "#38BDF8"
HIGHLIGHT_BORDER_WIDTH = 6
HIGHLIGHT_DURATION_MS = 1000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

TRAY_MUTEX_NAME = "Local\\MeetingAssistantTrayMutex"
TRAY_SHOW_EVENT_NAME = "Local\\MeetingAssistantTrayShowEvent"

STOP_CONFIRM_TIMEOUT_SEC = 3.0
TITLE_PLACEHOLDER = "留空按时间戳命名"
UI_STATE_FILENAME = ".ui_state.json"

_MODIFIER_MAP: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "windows": MOD_WIN,
    "super": MOD_WIN,
    "meta": MOD_WIN,
}

_SPECIAL_VK_MAP: dict[str, int] = {
    "space": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "tab": 0x09,
    "backspace": 0x08,
    "pause": 0x13,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
}

TrayState = Literal["idle", "recording", "paused", "self_test"]
TrayIconState = Literal["idle", "recording", "paused", "transcribing", "done", "error", "self_test"]
BackgroundStage = Literal[
    "queued",
    "encoding",
    "transcribing",
    "generating_minutes",
    "triggering",
    "done",
    "failed",
]


@dataclass
class BackgroundJob:
    """后台并发池中的单场会议后处理任务状态。"""

    job_id: int
    meeting_id: str
    label: str
    bundle_dir: Path
    stage: BackgroundStage = "queued"
    error: str = ""
    delivery: Literal["local", "orca", "none"] = "local"


def _build_job_label(meeting_id: str, title: str = "") -> str:
    """生成紧凑可读的会议标签（优先会议主题，否则取时间戳 HH-MM-SS）。"""
    cleaned_title = (title or "").strip()
    if cleaned_title:
        return cleaned_title
    mid = (meeting_id or "").strip()
    if len(mid) >= 19 and mid[10] == "_":
        return mid[11:19]
    return mid or "未命名会议"


def _truncate_text(text: str, max_len: int = 14) -> str:
    """过长文本截断加省略号，避免展开面板撑爆宽度。"""
    s = (text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max(1, max_len - 1)] + "…"


def parse_hotkey(hotkey_str: str, *, include_norepeat: bool = True) -> tuple[int, int]:
    """解析热键字符串（如 'ctrl+shift+r'）为 Win32 (modifiers, vk_code)。"""
    raw = (hotkey_str or "").strip()
    if not raw:
        raise ValueError("热键字符串不能为空。")

    parts = [part.strip().lower() for part in raw.split("+") if part.strip()]
    if not parts:
        raise ValueError(f"无效热键字符串：{hotkey_str!r}")

    modifiers = 0
    vk_code: int | None = None

    for token in parts:
        if token in _MODIFIER_MAP:
            modifiers |= _MODIFIER_MAP[token]
            continue

        if vk_code is not None:
            raise ValueError(f"热键 {hotkey_str!r} 包含多个主键，无法解析。")

        if len(token) == 1 and "a" <= token <= "z":
            vk_code = ord(token.upper())
        elif len(token) == 1 and "0" <= token <= "9":
            vk_code = ord(token)
        elif token.startswith("f") and token[1:].isdigit():
            f_num = int(token[1:])
            if 1 <= f_num <= 24:
                vk_code = 0x70 + (f_num - 1)
            else:
                raise ValueError(f"不支持的功能键：{token!r}")
        elif token in _SPECIAL_VK_MAP:
            vk_code = _SPECIAL_VK_MAP[token]
        else:
            raise ValueError(f"无法识别的热键按键：{token!r}（来自 {hotkey_str!r}）")

    if vk_code is None:
        raise ValueError(f"热键 {hotkey_str!r} 缺少主键（仅包含修饰键）。")

    if include_norepeat:
        modifiers |= MOD_NOREPEAT

    return (modifiers, vk_code)


def format_hotkey_label(hotkey_str: str) -> str:
    """将 'ctrl+shift+r' 格式化为可读标签 'Ctrl+Shift+R'。"""
    tokens = [t.strip() for t in (hotkey_str or "").split("+") if t.strip()]
    pretty: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in ("ctrl", "control"):
            pretty.append("Ctrl")
        elif low == "shift":
            pretty.append("Shift")
        elif low == "alt":
            pretty.append("Alt")
        elif low in ("win", "windows", "super", "meta"):
            pretty.append("Win")
        else:
            pretty.append(tok.upper() if len(tok) <= 3 else tok.capitalize())
    return "+".join(pretty)


def resolve_ui_state_path(config: AppConfig) -> Path:
    """解析悬浮条坐标状态文件路径，优先与 config.toml 同目录，否则回退项目根目录。"""
    if config.config_file is not None:
        return config.config_file.parent / UI_STATE_FILENAME
    return PROJECT_ROOT / UI_STATE_FILENAME


def get_virtual_screen_bounds(root: tk.Tk | None = None) -> tuple[int, int, int, int]:
    """获取当前多屏虚拟桌面边界 (vx, vy, vw, vh)。"""
    if os.name == "nt":
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            user32.GetSystemMetrics.restype = ctypes.c_int
            vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
            vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
            vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
            vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
            if vw > 0 and vh > 0:
                return (vx, vy, vw, vh)
        except Exception:
            pass

    if root is not None:
        try:
            sw = int(root.winfo_screenwidth())
            sh = int(root.winfo_screenheight())
            if sw > 0 and sh > 0:
                return (0, 0, sw, sh)
        except Exception:
            pass

    return (0, 0, 1920, 1080)


def clamp_position_to_virtual_screen(
    x: int,
    y: int,
    win_w: int,
    win_h: int,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int] | None:
    """校验并钳位窗口坐标到虚拟屏幕边界内；若几乎完全落出屏外则返回 None。"""
    vx, vy, vw, vh = bounds
    if vw <= 0 or vh <= 0:
        return None

    eff_w = max(1, int(win_w))
    eff_h = max(1, int(win_h))
    right = vx + vw
    bottom = vy + vh

    overlap_w = min(x + eff_w, right) - max(x, vx)
    overlap_h = min(y + eff_h, bottom) - max(y, vy)

    min_visible_w = min(60, eff_w)
    min_visible_h = min(24, eff_h)
    if overlap_w < min_visible_w or overlap_h < min_visible_h:
        return None

    max_x = max(vx, right - eff_w)
    max_y = max(vy, bottom - eff_h)
    clamped_x = max(vx, min(int(x), max_x))
    clamped_y = max(vy, min(int(y), max_y))
    return (clamped_x, clamped_y)


def load_ui_state(path: Path) -> dict[str, Any]:
    """从 .ui_state.json 读取已保存的悬浮条状态（坐标与截屏目标）；异常时安全返回空字典。"""
    try:
        if not path.is_file():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        state: dict[str, Any] = {}
        x = raw.get("x")
        y = raw.get("y")
        if (
            isinstance(x, int)
            and not isinstance(x, bool)
            and isinstance(y, int)
            and not isinstance(y, bool)
        ):
            state["x"] = x
            state["y"] = y
        capture_target = raw.get("capture_target")
        if isinstance(capture_target, str) and capture_target.strip():
            state["capture_target"] = capture_target.strip()
        return state
    except Exception:
        return {}


def save_ui_state(
    path: Path,
    *,
    x: int | None = None,
    y: int | None = None,
    capture_target: str | None = None,
) -> bool:
    """局部合并更新并原子写回 .ui_state.json，避免坐标与截屏目标互相覆盖。"""
    try:
        state = load_ui_state(path)
        if x is not None and y is not None:
            state["x"] = int(x)
            state["y"] = int(y)
        if capture_target is not None:
            norm_target = capture_target.strip()
            state["capture_target"] = norm_target if norm_target else "auto"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
        return True
    except Exception:
        return False


def load_ui_position(path: Path) -> tuple[int, int] | None:
    """从 .ui_state.json 读取保存的悬浮条坐标；文件缺失或损坏时安全返回 None。"""
    state = load_ui_state(path)
    if "x" in state and "y" in state:
        return (int(state["x"]), int(state["y"]))
    return None


def save_ui_position(path: Path, x: int, y: int) -> bool:
    """保存悬浮条坐标到 .ui_state.json（保留其他状态字段并原子写回，异常静默返回 False）。"""
    return save_ui_state(path, x=int(x), y=int(y))


def apply_exclude_from_capture(root: tk.Tk | tk.Toplevel, enabled: bool) -> bool:
    """在 Windows 上对 Tk/Toplevel 窗口设置 WDA_EXCLUDEFROMCAPTURE，使截屏与共享屏幕自动隐身。"""
    if os.name != "nt" or not enabled:
        return False
    try:
        root.update_idletasks()
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

        raw_id = int(root.winfo_id())
        anc_hwnd = user32.GetAncestor(raw_id, GA_ROOT)
        if anc_hwnd:
            hwnd = int(anc_hwnd)
        else:
            parent_hwnd = user32.GetParent(raw_id)
            hwnd = int(parent_hwnd) if parent_hwnd else raw_id
        if not hwnd:
            return False
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


class ScreenHighlightOverlay:
    """在目标显示器四周闪现 1 秒亮蓝边框与顶部提示徽标，并对所有窗口开启截屏隐身保护。"""

    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._windows: list[tk.Toplevel] = []
        self._timer_id: str | None = None
        self._excluded_count: int = 0

    @property
    def active(self) -> bool:
        return bool(self._windows)

    @property
    def excluded_count(self) -> int:
        return self._excluded_count

    def clear(self) -> None:
        """立即取消定时器并销毁所有闪框窗口。"""
        if self._timer_id is not None:
            try:
                self._root.after_cancel(self._timer_id)
            except Exception:
                pass
            self._timer_id = None

        windows = self._windows
        self._windows = []
        self._excluded_count = 0
        for win in windows:
            try:
                win.destroy()
            except Exception:
                pass

    def show(
        self,
        monitor: MonitorInfo,
        label_text: str,
        *,
        duration_ms: int = HIGHLIGHT_DURATION_MS,
    ) -> list[tk.Toplevel]:
        """在指定物理屏幕四周显示亮蓝边框与顶部居中提示，并在 duration_ms 后自动清理。"""
        self.clear()

        left = int(monitor.left)
        top = int(monitor.top)
        width = max(HIGHLIGHT_BORDER_WIDTH * 2 + 1, int(monitor.width))
        height = max(HIGHLIGHT_BORDER_WIDTH * 2 + 1, int(monitor.height))
        t = HIGHLIGHT_BORDER_WIDTH
        side_h = max(1, height - 2 * t)

        edge_geometries = (
            f"{width}x{t}+{left}+{top}",
            f"{width}x{t}+{left}+{top + height - t}",
            f"{t}x{side_h}+{left}+{top + t}",
            f"{t}x{side_h}+{left + width - t}+{top + t}",
        )

        created: list[tk.Toplevel] = []
        for geom in edge_geometries:
            bar = tk.Toplevel(self._root)
            bar.overrideredirect(True)
            bar.attributes("-topmost", True)
            bar.configure(bg=HIGHLIGHT_BORDER_COLOR)
            bar.geometry(geom)
            created.append(bar)

        badge = tk.Toplevel(self._root)
        badge.overrideredirect(True)
        badge.attributes("-topmost", True)
        try:
            badge.attributes("-alpha", 0.90)
        except Exception:
            pass
        badge.configure(bg=HIGHLIGHT_BORDER_COLOR)
        inner = tk.Frame(badge, bg="#0F172A", padx=12, pady=6)
        inner.pack(padx=1, pady=1)
        tk.Label(
            inner,
            text=label_text,
            fg="#E0F2FE",
            bg="#0F172A",
            font=("Segoe UI", 10, "bold"),
        ).pack()
        badge.update_idletasks()
        badge_w = badge.winfo_reqwidth()
        badge_h = badge.winfo_reqheight()
        badge_x = left + max(0, (width - badge_w) // 2)
        badge_y = top + 18
        badge.geometry(f"{badge_w}x{badge_h}+{badge_x}+{badge_y}")
        created.append(badge)

        excluded = 0
        for win in created:
            if apply_exclude_from_capture(win, True):
                excluded += 1

        self._windows = created
        self._excluded_count = excluded
        self._timer_id = self._root.after(max(50, int(duration_ms)), self.clear)
        return list(created)


@dataclass(frozen=True)
class HotkeyRegistrationStatus:
    name: str
    hotkey: str
    registered: bool
    error: str = ""


class Win32HotkeyManager:
    """基于 Win32 原生 RegisterHotKey + 独立消息泵线程的全局热键监听器。"""

    def __init__(self, bindings: dict[str, tuple[str, Callable[[], None]]]) -> None:
        self._bindings = dict(bindings)
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._ready_event = threading.Event()
        self._statuses: dict[str, HotkeyRegistrationStatus] = {}

    @property
    def statuses(self) -> dict[str, HotkeyRegistrationStatus]:
        return dict(self._statuses)

    def start(self) -> dict[str, HotkeyRegistrationStatus]:
        if os.name != "nt":
            return {}
        if self._thread is not None and self._thread.is_alive():
            return self.statuses

        self._ready_event.clear()
        self._statuses.clear()
        self._thread = threading.Thread(
            target=self._message_loop,
            name="meeting-win32-hotkeys",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=3.0)
        return self.statuses

    def _message_loop(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.PeekMessageW.restype = wintypes.BOOL

        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.GetMessageW.restype = wintypes.BOOL

        user32.RegisterHotKey.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.RegisterHotKey.restype = wintypes.BOOL

        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL

        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        # 强制系统为本线程初始化消息队列
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)
        self._thread_id = int(kernel32.GetCurrentThreadId())

        id_to_callback: dict[int, Callable[[], None]] = {}
        registered_ids: list[int] = []

        for idx, (name, (hk_str, callback)) in enumerate(self._bindings.items(), start=1):
            try:
                modifiers, vk = parse_hotkey(hk_str, include_norepeat=True)
            except ValueError as exc:
                self._statuses[name] = HotkeyRegistrationStatus(
                    name=name,
                    hotkey=hk_str,
                    registered=False,
                    error=str(exc),
                )
                print(f"[tray] 警告：热键 {name} ({hk_str}) 解析失败：{exc}", file=sys.stderr)
                continue

            ok = bool(user32.RegisterHotKey(None, idx, modifiers, vk))
            if ok:
                registered_ids.append(idx)
                id_to_callback[idx] = callback
                self._statuses[name] = HotkeyRegistrationStatus(
                    name=name,
                    hotkey=hk_str,
                    registered=True,
                )
            else:
                err_code = ctypes.get_last_error()
                err_msg = f"Win32 错误码 {err_code}（可能已被其他程序占用）"
                self._statuses[name] = HotkeyRegistrationStatus(
                    name=name,
                    hotkey=hk_str,
                    registered=False,
                    error=err_msg,
                )
                print(
                    f"[tray] 警告：全局热键 {name} ({hk_str}) 注册失败：{err_msg}，仍可通过悬浮条或托盘菜单操作。",
                    file=sys.stderr,
                )

        self._ready_event.set()

        try:
            while True:
                res = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if res <= 0:
                    break
                if msg.message == WM_HOTKEY:
                    cb = id_to_callback.get(int(msg.wParam))
                    if cb is not None:
                        try:
                            cb()
                        except Exception as exc:
                            print(f"[tray] 热键回调异常：{exc}", file=sys.stderr)
        finally:
            for hk_id in registered_ids:
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
            self._thread_id = 0

    def stop(self) -> None:
        if os.name != "nt":
            return
        tid = self._thread_id
        if tid:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.PostThreadMessageW.argtypes = [
                wintypes.DWORD,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            user32.PostThreadMessageW.restype = wintypes.BOOL
            try:
                user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


_TRAY_APP_ICON_PATH = Path(__file__).resolve().parent / "assets" / "app-icon.png"


def _render_fallback_tray_icon(state: TrayIconState) -> Image.Image:
    """资产缺失或读取异常时的原有 Pillow 4x 超采样几何圆点回退绘制（64x64 RGBA）。"""
    hi = 256
    img = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if state == "recording":
        # 亮红实心圆点 + 柔红微光外环
        draw.ellipse((14, 14, hi - 14, hi - 14), fill=(252, 165, 165, 90))
        draw.ellipse((34, 34, hi - 34, hi - 34), fill=(239, 68, 68, 255))
        draw.ellipse((86, 86, hi - 86, hi - 86), fill=(255, 255, 255, 65))
    elif state == "paused":
        # 琥珀色圆点 + 白色双竖暂停符号
        draw.ellipse((24, 24, hi - 24, hi - 24), fill=(245, 158, 11, 255))
        draw.rounded_rectangle((86, 76, 114, 180), radius=10, fill=(255, 255, 255, 255))
        draw.rounded_rectangle((142, 76, 170, 180), radius=10, fill=(255, 255, 255, 255))
    elif state in ("transcribing", "self_test"):
        # 蓝色圆点 + 白色内圆环
        draw.ellipse((24, 24, hi - 24, hi - 24), fill=(59, 130, 246, 255))
        draw.ellipse((74, 74, hi - 74, hi - 74), outline=(255, 255, 255, 235), width=22)
    elif state == "done":
        draw.ellipse((24, 24, hi - 24, hi - 24), fill=(16, 185, 129, 255))
    elif state == "error":
        draw.ellipse((24, 24, hi - 24, hi - 24), fill=(220, 38, 38, 255))
    else:
        # 待机深灰圆环
        draw.ellipse((22, 22, hi - 22, hi - 22), fill=(30, 41, 59, 245))
        draw.ellipse((28, 28, hi - 28, hi - 28), outline=(148, 163, 184, 255), width=26)
        draw.ellipse((98, 98, hi - 98, hi - 98), fill=(148, 163, 184, 220))

    return img.resize((64, 64), Image.Resampling.LANCZOS)


@lru_cache(maxsize=16)
def _render_tray_icon_cached(
    state: TrayIconState,
    icon_path_str: str,
    mtime_ns: int,
) -> Image.Image:
    """加载方案 A 应用图标底图并在 256x256 画布上叠加右下角高对比状态角标。"""
    if mtime_ns < 0:
        return _render_fallback_tray_icon(state)

    hi = 256
    target = 248
    try:
        with Image.open(icon_path_str) as raw_icon:
            base = raw_icon.convert("RGBA")
        bbox = base.getbbox()
        if bbox is not None:
            base = base.crop(bbox)
        w, h = base.size
        if w <= 0 or h <= 0:
            return _render_fallback_tray_icon(state)
        if w == h:
            resized = base.resize((target, target), Image.Resampling.LANCZOS)
        else:
            scale = target / max(w, h)
            resized = base.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
    except Exception:
        return _render_fallback_tray_icon(state)

    canvas = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    canvas.paste(
        resized,
        ((hi - resized.width) // 2, (hi - resized.height) // 2),
        resized,
    )

    if state != "idle":
        # 通过 alpha_composite 正确合成半透明白环与微光，避免在 RGBA 画布上覆写 alpha 挖洞
        ring_layer = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
        ImageDraw.Draw(ring_layer).ellipse((132, 132, 252, 252), fill=(255, 255, 255, 245))
        canvas = Image.alpha_composite(canvas, ring_layer)

        badge_layer = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
        draw = ImageDraw.Draw(badge_layer)
        inner_box = (141, 141, 243, 243)

        if state == "recording":
            draw.ellipse(inner_box, fill=(239, 68, 68, 255))
            canvas = Image.alpha_composite(canvas, badge_layer)
            glow_layer = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
            ImageDraw.Draw(glow_layer).ellipse((168, 168, 216, 216), fill=(255, 255, 255, 90))
            canvas = Image.alpha_composite(canvas, glow_layer)
        else:
            if state == "paused":
                draw.ellipse(inner_box, fill=(245, 158, 11, 255))
                draw.rounded_rectangle((171, 164, 186, 220), radius=5, fill=(255, 255, 255, 255))
                draw.rounded_rectangle((198, 164, 213, 220), radius=5, fill=(255, 255, 255, 255))
            elif state in ("transcribing", "self_test"):
                draw.ellipse(inner_box, fill=(59, 130, 246, 255))
                draw.ellipse((163, 163, 221, 221), outline=(255, 255, 255, 255), width=12)
            elif state == "done":
                draw.ellipse(inner_box, fill=(16, 185, 129, 255))
                check_pts = [(165, 194), (184, 213), (221, 173)]
                draw.line(check_pts, fill=(255, 255, 255, 255), width=14, joint="curve")
                for cx, cy in (check_pts[0], check_pts[-1]):
                    draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(255, 255, 255, 255))
            elif state == "error":
                draw.ellipse(inner_box, fill=(220, 38, 38, 255))
                draw.rounded_rectangle((184, 160, 200, 202), radius=7, fill=(255, 255, 255, 255))
                draw.ellipse((184, 210, 200, 226), fill=(255, 255, 255, 255))
            canvas = Image.alpha_composite(canvas, badge_layer)

    return canvas.resize((64, 64), Image.Resampling.LANCZOS)


def create_tray_icon_image(state: TrayIconState) -> Image.Image:
    """使用方案 A 底图与右下角状态角标生成系统托盘状态图标（64x64 RGBA）。"""
    icon_path = _TRAY_APP_ICON_PATH
    try:
        mtime_ns = icon_path.stat().st_mtime_ns if icon_path.is_file() else -1
    except OSError:
        mtime_ns = -1
    return _render_tray_icon_cached(state, str(icon_path), mtime_ns).copy()


class MeetingTrayApp:
    """系统托盘 + Win32 全局热键 + 常驻可视化悬浮操作条一体化控制器。"""

    def __init__(
        self,
        config: AppConfig,
        *,
        self_test: bool = False,
        self_test_sec: float = 1.0,
    ) -> None:
        self.config = config
        self.self_test = bool(self_test)
        self.self_test_sec = max(0.2, float(self_test_sec))

        self._audio_mode: AudioCaptureMode = config.capture.audio_mode
        saved_state = load_ui_state(resolve_ui_state_path(config))
        raw_target = str(saved_state.get("capture_target") or config.capture.capture_target).strip()
        self._capture_target: str = (
            "auto" if not raw_target or raw_target.lower() == "auto" else raw_target
        )
        self._monitors: list[MonitorInfo] = []
        self._state: TrayState = "idle"
        self._status_message: str = ""
        self._banner_kind: Literal["", "done", "error"] = ""
        self._banner_text: str = ""
        self._banner_until: float = 0.0
        self._mark_flash_until: float = 0.0
        self._stop_confirm_until: float = 0.0
        self._blink_on: bool = True
        self._shutting_down: bool = False

        self._overlay_hidden: bool = False
        self._expanded: bool = False
        self._panel_mapped: bool = False
        self._title_is_placeholder: bool = True
        self._reset_title_on_idle: bool = False
        self._active_title: str = ""
        self._exclude_from_capture_applied: bool = False

        self._session: LiveRecordingSession | None = None
        self._session_seq: int = 0
        self._active_session_token: int = 0
        self._live_progress: tuple[int, int, int] = (0, 0, 0)
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()

        # 后台有界并发池（默认最多 3 场并发收尾，与前台录制状态彻底解耦）
        self._bg_executor: ThreadPoolExecutor | None = None
        self._bg_futures: set[Future[Any]] = set()
        self._bg_jobs_lock = threading.Lock()
        self._bg_next_job_id: int = 1
        self._bg_active_jobs: dict[int, BackgroundJob] = {}
        self._bg_last_finished: BackgroundJob | None = None

        self._root: tk.Tk | None = None
        self._container: tk.Frame | None = None
        self._top_bar: tk.Frame | None = None
        self._status_area: tk.Frame | None = None
        self._action_area: tk.Frame | None = None
        self._dot_label: tk.Label | None = None
        self._text_label: tk.Label | None = None

        self._btn_start: tk.Button | None = None
        self._btn_mark: tk.Button | None = None
        self._btn_pause: tk.Button | None = None
        self._btn_stop: tk.Button | None = None
        self._btn_expand: tk.Button | None = None
        self._btn_hide: tk.Button | None = None
        self._last_visible_buttons: tuple[tk.Widget, ...] = ()

        self._panel_sep: tk.Frame | None = None
        self._panel_frame: tk.Frame | None = None
        self._title_entry: tk.Entry | None = None
        self._capture_row: tk.Frame | None = None
        self._capture_btns_frame: tk.Frame | None = None
        self._capture_buttons: dict[str, tk.Button] = {}
        self._btn_refresh_monitors: tk.Button | None = None
        self._highlight_overlay: ScreenHighlightOverlay | None = None
        self._btn_audio_mode: tk.Button | None = None
        self._stats_label: tk.Label | None = None
        self._bg_status_label: tk.Label | None = None
        self._btn_open_records: tk.Button | None = None
        self._btn_voice_studio: tk.Button | None = None
        self._btn_quit: tk.Button | None = None
        self._voice_studio: VoiceStudioServer | None = None

        self._drag_offset: tuple[int, int] = (0, 0)
        self._drag_start_pos: tuple[int, int] = (0, 0)
        self._dragging: bool = False
        self._user_dragged: bool = False
        self._poll_job: str | None = None

        self._tray_icon: pystray.Icon | None = None
        self._tray_thread: threading.Thread | None = None
        self._hotkey_mgr: Win32HotkeyManager | None = None
        self._mutex_handle: Any = None
        self._show_event_handle: Any = None
        self._show_event_thread: threading.Thread | None = None

    def _show_already_running_dialog(self) -> None:
        if os.name != "nt":
            return
        hk_toggle = format_hotkey_label(self.config.capture.hotkey_toggle)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.MessageBoxW.argtypes = [
            wintypes.HWND,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.UINT,
        ]
        user32.MessageBoxW.restype = ctypes.c_int
        user32.MessageBoxW(
            0,
            (
                "会议录制托盘助手已在系统托盘运行中。\n"
                f"直接按 {hk_toggle} 即可开始/停止录制（右下角 ^ 托盘区可单击图标显隐操作条）。"
            ),
            "Meeting Assistant",
            MB_ICONINFORMATION,
        )

    def _signal_existing_instance_show(self) -> bool:
        """尝试触发已有主实例的命名事件，唤醒悬浮操作条。"""
        if os.name != "nt":
            return False
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
            kernel32.OpenEventW.restype = wintypes.HANDLE
            kernel32.SetEvent.argtypes = [wintypes.HANDLE]
            kernel32.SetEvent.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenEventW(EVENT_MODIFY_STATE, False, TRAY_SHOW_EVENT_NAME)
            if not handle:
                return False
            try:
                return bool(kernel32.SetEvent(handle))
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    def _acquire_single_instance_mutex(self) -> bool:
        """获取单实例互斥锁；若已有实例运行则优先唤醒已有浮条，失败再弹窗提示。"""
        if self.self_test or os.name != "nt":
            return True

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        ctypes.set_last_error(0)
        handle = kernel32.CreateMutexW(None, False, TRAY_MUTEX_NAME)
        last_err = ctypes.get_last_error()

        if last_err == ERROR_ALREADY_EXISTS:
            if handle:
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass
            if not self._signal_existing_instance_show():
                self._show_already_running_dialog()
            return False

        if handle:
            self._mutex_handle = handle
        return True

    def _release_single_instance_mutex(self) -> None:
        handle = self._mutex_handle
        self._mutex_handle = None
        if handle and os.name == "nt":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.CloseHandle(handle)
            except Exception:
                pass

    def _start_show_event_listener(self) -> None:
        """创建跨实例命名事件并在后台线程等待唤醒信号。"""
        if self.self_test or os.name != "nt":
            return
        if self._show_event_handle is not None:
            return
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateEventW.argtypes = [
                wintypes.LPVOID,
                wintypes.BOOL,
                wintypes.BOOL,
                wintypes.LPCWSTR,
            ]
            kernel32.CreateEventW.restype = wintypes.HANDLE
            handle = kernel32.CreateEventW(None, False, False, TRAY_SHOW_EVENT_NAME)
            if not handle:
                return
            self._show_event_handle = handle
            self._show_event_thread = threading.Thread(
                target=self._show_event_loop,
                args=(handle,),
                name="meeting-tray-show-event",
                daemon=True,
            )
            self._show_event_thread.start()
        except Exception as exc:
            print(f"[tray] 警告：创建单实例唤醒事件失败：{exc}", file=sys.stderr)

    def _show_event_loop(self, handle: Any) -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD

        while not self._shutting_down and self._show_event_handle is handle:
            try:
                res = int(kernel32.WaitForSingleObject(handle, 400))
            except Exception:
                break
            if self._shutting_down:
                break
            if res == WAIT_OBJECT_0:
                self._enqueue("show_overlay")

    def _stop_show_event_listener(self) -> None:
        handle = self._show_event_handle
        self._show_event_handle = None
        if handle and os.name == "nt":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.SetEvent.argtypes = [wintypes.HANDLE]
                kernel32.SetEvent.restype = wintypes.BOOL
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.SetEvent(handle)
            except Exception:
                pass

        thread = self._show_event_thread
        self._show_event_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

        if handle and os.name == "nt":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.CloseHandle(handle)
            except Exception:
                pass

    def _enqueue(self, event_name: str, payload: Any = None) -> None:
        self._events.put((event_name, payload))

    def _bind_drag_widget(self, widget: tk.Widget) -> None:
        widget.bind("<ButtonPress-1>", self._on_drag_start)
        widget.bind("<B1-Motion>", self._on_drag_motion)
        widget.bind("<ButtonRelease-1>", self._on_drag_end)

    def _build_overlay_ui(self) -> None:
        ensure_dpi_awareness()
        root = tk.Tk()
        root.title("Meeting Assistant Overlay")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.92)
        root.configure(bg="#3F3F46")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", lambda: self._enqueue("quit"))

        container = tk.Frame(root, bg="#18181B", padx=10, pady=6)
        container.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        # 顶部主操作行（紧凑态）
        top_bar = tk.Frame(container, bg="#18181B")
        top_bar.pack(fill=tk.X)

        status_area = tk.Frame(top_bar, bg="#18181B", cursor="fleur")
        status_area.pack(side=tk.LEFT, padx=(0, 8))

        dot_label = tk.Label(
            status_area,
            text="●",
            fg="#34D399",
            bg="#18181B",
            font=("Segoe UI", 10, "bold"),
            cursor="fleur",
        )
        dot_label.pack(side=tk.LEFT, padx=(0, 5))

        text_label = tk.Label(
            status_area,
            text="待机",
            fg="#F4F4F5",
            bg="#18181B",
            font=("Segoe UI", 9, "bold"),
            cursor="fleur",
        )
        text_label.pack(side=tk.LEFT)

        action_area = tk.Frame(top_bar, bg="#18181B")
        action_area.pack(side=tk.RIGHT)

        base_btn: dict[str, Any] = {
            "bg": "#27272A",
            "fg": "#E4E4E7",
            "activebackground": "#3F3F46",
            "activeforeground": "#FFFFFF",
            "relief": tk.FLAT,
            "bd": 0,
            "padx": 8,
            "pady": 3,
            "font": ("Segoe UI", 8),
            "cursor": "hand2",
        }
        compact_icon_btn: dict[str, Any] = {
            **base_btn,
            "fg": "#A1A1AA",
            "padx": 6,
            "font": ("Segoe UI", 8, "bold"),
        }

        btn_start = tk.Button(
            action_area,
            text="▶ 开始",
            command=lambda: self._enqueue("start_recording"),
            bg="#DC2626",
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=9,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        btn_mark = tk.Button(
            action_area,
            text="⭐ 打标",
            command=lambda: self._enqueue("mark"),
            **{**base_btn, "fg": "#FDE68A", "activeforeground": "#FEF3C7"},
        )
        btn_pause = tk.Button(
            action_area,
            text="❚❚ 暂停",
            command=lambda: self._enqueue("toggle_pause"),
            **base_btn,
        )
        btn_stop = tk.Button(
            action_area,
            text="■ 结束",
            command=lambda: self._enqueue("request_stop_confirm"),
            bg="#7F1D1D",
            fg="#FEE2E2",
            activebackground="#991B1B",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        btn_expand = tk.Button(
            action_area,
            text="▾",
            command=lambda: self._enqueue("toggle_expand"),
            **compact_icon_btn,
        )
        btn_hide = tk.Button(
            action_area,
            text="—",
            command=lambda: self._enqueue("hide_overlay"),
            **compact_icon_btn,
        )

        # 展开态分隔线 + 迷你面板（默认折叠不 pack）
        panel_sep = tk.Frame(container, bg="#27272A", height=1)
        panel_frame = tk.Frame(container, bg="#18181B", pady=4)

        # Row 1: 会议主题输入行
        row_title = tk.Frame(panel_frame, bg="#18181B")
        row_title.pack(fill=tk.X, pady=(2, 6))
        title_lbl = tk.Label(
            row_title,
            text="主题",
            fg="#A1A1AA",
            bg="#18181B",
            font=("Segoe UI", 8),
            cursor="fleur",
        )
        title_lbl.pack(side=tk.LEFT, padx=(0, 6))

        title_entry = tk.Entry(
            row_title,
            width=24,
            bg="#27272A",
            fg="#71717A",
            disabledbackground="#222226",
            disabledforeground="#A1A1AA",
            insertbackground="#FAFAFA",
            relief=tk.FLAT,
            bd=4,
            font=("Segoe UI", 8),
        )
        title_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        title_entry.bind("<Button-1>", self._on_title_entry_click)
        title_entry.bind("<FocusIn>", self._on_title_focus_in)
        title_entry.bind("<FocusOut>", self._on_title_focus_out)
        title_entry.bind("<Return>", self._on_title_return)

        # Row 2: 截屏目标选择行（自动 / 各物理屏幕 + 刷新）
        row_capture = tk.Frame(panel_frame, bg="#18181B")
        row_capture.pack(fill=tk.X, pady=(0, 6))
        capture_lbl = tk.Label(
            row_capture,
            text="截屏",
            fg="#A1A1AA",
            bg="#18181B",
            font=("Segoe UI", 8),
            cursor="fleur",
        )
        capture_lbl.pack(side=tk.LEFT, padx=(0, 6), anchor="n", pady=(2, 0))

        capture_btns_frame = tk.Frame(row_capture, bg="#18181B")
        capture_btns_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        btn_refresh_monitors = tk.Button(
            row_capture,
            text="↻",
            command=lambda: self._enqueue("refresh_monitors"),
            **{**compact_icon_btn, "padx": 5, "pady": 2},
        )
        btn_refresh_monitors.pack(side=tk.RIGHT, padx=(4, 0), anchor="n")

        # Row 3: 收音模式与实时统计行
        row_audio = tk.Frame(panel_frame, bg="#18181B")
        row_audio.pack(fill=tk.X, pady=(0, 6))
        btn_audio_mode = tk.Button(
            row_audio,
            text="🎧 双轨耳机",
            command=lambda: self._enqueue("toggle_audio_mode"),
            disabledforeground="#71717A",
            **base_btn,
        )
        btn_audio_mode.pack(side=tk.LEFT)

        stats_label = tk.Label(
            row_audio,
            text="帧: 0  标: 0",
            fg="#A1A1AA",
            bg="#18181B",
            font=("Segoe UI", 8),
            cursor="fleur",
        )
        stats_label.pack(side=tk.RIGHT, padx=(8, 0))

        # Row 4: 后台状态行
        row_bg = tk.Frame(panel_frame, bg="#18181B")
        row_bg.pack(fill=tk.X, pady=(0, 6))
        bg_lbl = tk.Label(
            row_bg,
            text="后台",
            fg="#A1A1AA",
            bg="#18181B",
            font=("Segoe UI", 8),
            cursor="fleur",
        )
        bg_lbl.pack(side=tk.LEFT, padx=(0, 6))

        bg_status_label = tk.Label(
            row_bg,
            text="空闲",
            fg="#71717A",
            bg="#18181B",
            font=("Segoe UI", 8),
            anchor="w",
            cursor="fleur",
        )
        bg_status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Row 5: 快捷工具行
        row_tools = tk.Frame(panel_frame, bg="#18181B")
        row_tools.pack(fill=tk.X)
        btn_open_records = tk.Button(
            row_tools,
            text="📂 会议记录",
            command=lambda: self._enqueue("open_records"),
            **base_btn,
        )
        btn_open_records.pack(side=tk.LEFT)

        btn_voice_studio = tk.Button(
            row_tools,
            text="🎙 声纹库",
            command=lambda: self._enqueue("open_voice_studio"),
            **base_btn,
        )
        btn_voice_studio.pack(side=tk.LEFT, padx=(6, 0))

        btn_quit = tk.Button(
            row_tools,
            text="✕ 退出",
            command=lambda: self._enqueue("quit"),
            bg="#27272A",
            fg="#FCA5A5",
            disabledforeground="#71717A",
            activebackground="#7F1D1D",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=3,
            font=("Segoe UI", 8),
            cursor="hand2",
        )
        btn_quit.pack(side=tk.RIGHT)

        # 绑定可拖动区域
        for widget in (
            container,
            top_bar,
            status_area,
            dot_label,
            text_label,
            panel_frame,
            row_title,
            title_lbl,
            row_capture,
            capture_lbl,
            capture_btns_frame,
            row_audio,
            stats_label,
            row_bg,
            bg_lbl,
            bg_status_label,
            row_tools,
        ):
            self._bind_drag_widget(widget)

        self._root = root
        self._container = container
        self._top_bar = top_bar
        self._status_area = status_area
        self._action_area = action_area
        self._dot_label = dot_label
        self._text_label = text_label

        self._btn_start = btn_start
        self._btn_mark = btn_mark
        self._btn_pause = btn_pause
        self._btn_stop = btn_stop
        self._btn_expand = btn_expand
        self._btn_hide = btn_hide
        self._last_visible_buttons = ()

        self._panel_sep = panel_sep
        self._panel_frame = panel_frame
        self._title_entry = title_entry
        self._capture_row = row_capture
        self._capture_btns_frame = capture_btns_frame
        self._btn_refresh_monitors = btn_refresh_monitors
        self._btn_audio_mode = btn_audio_mode
        self._stats_label = stats_label
        self._bg_status_label = bg_status_label
        self._btn_open_records = btn_open_records
        self._btn_voice_studio = btn_voice_studio
        self._btn_quit = btn_quit

        self._set_title_placeholder()
        self._refresh_monitors()
        self._rebuild_capture_buttons()
        self._sync_action_buttons((btn_start, btn_expand, btn_hide))
        root.update_idletasks()
        self._apply_initial_position()
        self._ensure_exclude_from_capture()

    def _ensure_exclude_from_capture(self) -> bool:
        """确保已按配置对悬浮条应用 WDA_EXCLUDEFROMCAPTURE。"""
        if self._root is None:
            return False
        if not self.config.capture.overlay_exclude_from_capture:
            self._exclude_from_capture_applied = False
            return False
        if not self._exclude_from_capture_applied:
            self._exclude_from_capture_applied = apply_exclude_from_capture(self._root, True)
        return self._exclude_from_capture_applied

    def _apply_initial_position(self) -> None:
        """恢复上次拖动的有效坐标；若无效或不存在则停靠默认主屏右上角。"""
        if self._root is None:
            return
        self._root.update_idletasks()
        win_w = self._root.winfo_reqwidth()
        win_h = self._root.winfo_reqheight()

        if not self.self_test:
            saved = load_ui_position(resolve_ui_state_path(self.config))
            if saved is not None:
                bounds = get_virtual_screen_bounds(self._root)
                clamped = clamp_position_to_virtual_screen(saved[0], saved[1], win_w, win_h, bounds)
                if clamped is not None:
                    self._user_dragged = True
                    self._root.geometry(f"{win_w}x{win_h}+{clamped[0]}+{clamped[1]}")
                    return

        self._user_dragged = False
        self._dock_top_right()

    def _dock_top_right(self) -> None:
        if self._root is None or self._user_dragged:
            return
        self._root.update_idletasks()
        win_w = self._root.winfo_reqwidth()
        win_h = self._root.winfo_reqheight()
        screen_w = self._root.winfo_screenwidth()
        x = max(0, screen_w - win_w - 24)
        y = 16
        self._root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    def _sync_geometry(self) -> None:
        """根据当前内容尺寸同步窗口宽高，并在展开或按钮变化时防止超出屏幕边缘。"""
        if self._root is None or self._dragging:
            return
        self._root.update_idletasks()
        win_w = self._root.winfo_reqwidth()
        win_h = self._root.winfo_reqheight()

        if not self._user_dragged:
            self._dock_top_right()
            return

        cur_x = self._root.winfo_x()
        cur_y = self._root.winfo_y()
        bounds = get_virtual_screen_bounds(self._root)
        vx, vy, vw, vh = bounds
        if vw > 0 and vh > 0:
            max_x = max(vx, vx + vw - win_w)
            max_y = max(vy, vy + vh - win_h)
            cur_x = max(vx, min(cur_x, max_x))
            cur_y = max(vy, min(cur_y, max_y))
        self._root.geometry(f"{win_w}x{win_h}+{cur_x}+{cur_y}")

    def _on_drag_start(self, event: tk.Event) -> None:
        if self._root is None:
            return
        self._dragging = True
        cur_x = self._root.winfo_x()
        cur_y = self._root.winfo_y()
        self._drag_start_pos = (cur_x, cur_y)
        self._drag_offset = (event.x_root - cur_x, event.y_root - cur_y)

    def _on_drag_motion(self, event: tk.Event) -> None:
        if self._root is None or not self._dragging:
            return
        self._user_dragged = True
        new_x = event.x_root - self._drag_offset[0]
        new_y = event.y_root - self._drag_offset[1]
        self._root.geometry(f"+{new_x}+{new_y}")

    def _on_drag_end(self, _event: tk.Event) -> None:
        if self._root is None or not self._dragging:
            return
        self._dragging = False
        cur_x = self._root.winfo_x()
        cur_y = self._root.winfo_y()
        win_w = self._root.winfo_width() or self._root.winfo_reqwidth()
        win_h = self._root.winfo_height() or self._root.winfo_reqheight()

        bounds = get_virtual_screen_bounds(self._root)
        clamped = clamp_position_to_virtual_screen(cur_x, cur_y, win_w, win_h, bounds)
        if clamped is None:
            self._user_dragged = False
            self._dock_top_right()
            return

        if clamped != (cur_x, cur_y):
            cur_x, cur_y = clamped
            self._root.geometry(f"+{cur_x}+{cur_y}")

        if not self.self_test and (cur_x, cur_y) != self._drag_start_pos:
            save_ui_position(resolve_ui_state_path(self.config), cur_x, cur_y)

    def _set_title_placeholder(self) -> None:
        if self._title_entry is None:
            return
        self._title_entry.configure(state=tk.NORMAL, fg="#71717A")
        self._title_entry.delete(0, tk.END)
        self._title_entry.insert(0, TITLE_PLACEHOLDER)
        self._title_is_placeholder = True

    def _lock_title_entry(self, title: str) -> None:
        if self._title_entry is None:
            return
        self._title_entry.configure(state=tk.NORMAL)
        self._title_entry.delete(0, tk.END)
        if title:
            self._title_entry.configure(fg="#E4E4E7")
            self._title_entry.insert(0, title)
            self._title_is_placeholder = False
        else:
            self._title_entry.configure(fg="#71717A")
            self._title_entry.insert(0, TITLE_PLACEHOLDER)
            self._title_is_placeholder = True
        self._title_entry.configure(state=tk.DISABLED)

    def _on_title_entry_click(self, _event: tk.Event) -> None:
        if self._title_entry is None or str(self._title_entry.cget("state")) == "disabled":
            return
        self._title_entry.focus_force()

    def _on_title_focus_in(self, _event: tk.Event) -> None:
        if self._title_entry is None or str(self._title_entry.cget("state")) == "disabled":
            return
        if self._title_is_placeholder:
            self._title_entry.delete(0, tk.END)
            self._title_entry.configure(fg="#FAFAFA")
            self._title_is_placeholder = False

    def _on_title_focus_out(self, _event: tk.Event) -> None:
        if self._title_entry is None or str(self._title_entry.cget("state")) == "disabled":
            return
        if not self._title_is_placeholder and not self._title_entry.get().strip():
            self._set_title_placeholder()

    def _on_title_return(self, _event: tk.Event) -> None:
        if self._state == "idle":
            self._enqueue("start_recording")

    def get_effective_title(self) -> str:
        """读取展开面板主题框内的实际文本；为空、禁用或占位提示时返回空字符串。"""
        if self._title_entry is None or self._title_is_placeholder:
            return ""
        if str(self._title_entry.cget("state")) == "disabled":
            return ""
        text = self._title_entry.get().strip()
        if not text or text == TITLE_PLACEHOLDER:
            return ""
        return text

    def _sync_action_buttons(self, desired: tuple[tk.Widget, ...]) -> None:
        if desired == self._last_visible_buttons:
            return
        all_buttons = (
            self._btn_start,
            self._btn_mark,
            self._btn_pause,
            self._btn_stop,
            self._btn_expand,
            self._btn_hide,
        )
        for btn in all_buttons:
            if btn is not None and btn.winfo_ismapped():
                btn.pack_forget()
        for idx, btn in enumerate(desired):
            btn.pack(side=tk.LEFT, padx=(0 if idx == 0 else 4, 0))
        self._last_visible_buttons = desired

    def _build_tray_menu(self) -> pystray.Menu:
        hk_toggle = format_hotkey_label(self.config.capture.hotkey_toggle)
        hk_mark = format_hotkey_label(self.config.capture.hotkey_mark)
        hk_pause = format_hotkey_label(self.config.capture.hotkey_pause)

        def _toggle_label(_item: Any) -> str:
            if self._state in ("recording", "paused"):
                return f"结束录制 ({hk_toggle})"
            return f"开始录制 ({hk_toggle})"

        def _pause_label(_item: Any) -> str:
            if self._state == "paused":
                return f"继续录制 ({hk_pause})"
            return f"暂停录制 ({hk_pause})"

        def _quit_label(_item: Any) -> str:
            if self._can_quit():
                return "退出托盘助手"
            return "退出托盘助手（录制/处理中不可退出）"

        return pystray.Menu(
            pystray.MenuItem(
                "显示 / 隐藏操作条",
                lambda icon, item: self._enqueue("toggle_overlay"),
                default=True,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                _toggle_label,
                lambda icon, item: self._enqueue("toggle_record"),
            ),
            pystray.MenuItem(
                f"重点打标截帧 ({hk_mark})",
                lambda icon, item: self._enqueue("mark"),
                enabled=lambda item: self._state in ("recording", "paused"),
            ),
            pystray.MenuItem(
                _pause_label,
                lambda icon, item: self._enqueue("toggle_pause"),
                enabled=lambda item: self._state in ("recording", "paused"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "双轨耳机模式",
                lambda icon, item: self._enqueue("toggle_audio_mode"),
                checked=lambda item: self._audio_mode == "dual_track",
                enabled=lambda item: self._state not in ("recording", "paused"),
            ),
            pystray.MenuItem(
                "打开会议记录目录",
                lambda icon, item: self._enqueue("open_records"),
            ),
            pystray.MenuItem(
                "团队声纹标注工作台...",
                lambda icon, item: self._enqueue("open_voice_studio"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                _quit_label,
                lambda icon, item: self._enqueue("quit"),
                enabled=lambda item: self._can_quit(),
            ),
        )

    def _start_tray_icon(self) -> None:
        icon = pystray.Icon(
            name="meeting-assistant",
            icon=create_tray_icon_image(self._state),
            title="会议助手（待机）",
            menu=self._build_tray_menu(),
        )
        self._tray_icon = icon
        self._tray_thread = threading.Thread(
            target=icon.run,
            name="meeting-pystray",
            daemon=True,
        )
        self._tray_thread.start()

    def _start_hotkeys(self) -> dict[str, HotkeyRegistrationStatus]:
        bindings = {
            "toggle": (self.config.capture.hotkey_toggle, lambda: self._enqueue("toggle_record")),
            "mark": (self.config.capture.hotkey_mark, lambda: self._enqueue("mark")),
            "pause": (self.config.capture.hotkey_pause, lambda: self._enqueue("toggle_pause")),
        }
        self._hotkey_mgr = Win32HotkeyManager(bindings)
        return self._hotkey_mgr.start()

    def _get_live_progress(self) -> tuple[int, int, int]:
        """读取当前录制会话的实时预解析进度 (completed, inflight, failed)。"""
        if self._state not in ("recording", "paused"):
            return (0, 0, 0)
        sess = self._session
        if sess is not None and hasattr(sess, "live_completed_chunks"):
            s_done = int(getattr(sess, "live_completed_chunks", 0))
            s_inflight = int(getattr(sess, "live_inflight_chunks", 0))
            s_failed = int(getattr(sess, "live_failed_chunks", 0))
            if s_done or s_inflight or s_failed:
                return (s_done, s_inflight, s_failed)
        return self._live_progress

    def _snapshot_bg_state(self) -> tuple[int, list[BackgroundJob], BackgroundJob | None]:
        """线程安全地读取后台并发池快照：(未完成数, 活跃任务列表, 最近已结束任务)。"""
        with self._bg_jobs_lock:
            active_copies = [
                BackgroundJob(
                    job_id=j.job_id,
                    meeting_id=j.meeting_id,
                    label=j.label,
                    bundle_dir=j.bundle_dir,
                    stage=j.stage,
                    error=j.error,
                    delivery=j.delivery,
                )
                for j in sorted(self._bg_active_jobs.values(), key=lambda x: x.job_id)
            ]
            last = self._bg_last_finished
            last_copy = (
                BackgroundJob(
                    job_id=last.job_id,
                    meeting_id=last.meeting_id,
                    label=last.label,
                    bundle_dir=last.bundle_dir,
                    stage=last.stage,
                    error=last.error,
                    delivery=last.delivery,
                )
                if last is not None
                else None
            )
            return (len(active_copies), active_copies, last_copy)

    @staticmethod
    def _format_active_bg_stages(active_jobs: list[BackgroundJob]) -> str:
        """将后台活跃任务的阶段格式化为去重保序的中文摘要。"""
        stage_labels = {
            "queued": "排队中",
            "encoding": "压码中",
            "transcribing": "转写中",
            "generating_minutes": "生成纪要中",
            "triggering": "推送中",
        }
        seen: set[str] = set()
        ordered: list[str] = []
        for job in active_jobs:
            text = stage_labels.get(job.stage, "处理中")
            if text not in seen:
                seen.add(text)
                ordered.append(text)
        return "、".join(ordered) if ordered else "处理中"

    def _get_quit_block_reason(self) -> str | None:
        """统一忙态退出守卫：会议录制/暂停或后台处理中返回中文阻拦原因，否则返回 None。"""
        bg_count, active_jobs, _ = self._snapshot_bg_state()
        recording_active = self._state in ("recording", "paused")
        stage_summary = self._format_active_bg_stages(active_jobs) if bg_count > 0 else ""

        if recording_active and bg_count > 0:
            rec_desc = (
                "当前正在录制会议"
                if self._state == "recording"
                else "当前会议录制已暂停（尚未结束）"
            )
            return (
                f"{rec_desc}，且后台还有 {bg_count} 场会议正在处理（{stage_summary}）。\n"
                "请先结束录制并等待后台处理全部完成后再退出。"
            )
        if recording_active:
            if self._state == "recording":
                return (
                    "当前正在录制会议，录制期间禁止退出。\n"
                    "请先点击「结束」停止录制，并等待后台处理完成后再退出。"
                )
            return (
                "当前会议录制已暂停但尚未结束，期间禁止退出。\n"
                "请先点击「结束」停止录制，并等待后台处理完成后再退出。"
            )
        if bg_count > 0:
            return (
                f"后台还有 {bg_count} 场会议正在处理（{stage_summary}），处理期间禁止退出。\n"
                "请等待全部处理完成后再退出。"
            )
        return None

    def _can_quit(self) -> bool:
        """当前是否允许安全退出。"""
        return self._get_quit_block_reason() is None

    def _update_quit_button_state(self) -> None:
        """同步展开面板「✕ 退出」按钮的可用态与指针样式。"""
        if self._btn_quit is None:
            return
        if self._can_quit():
            self._btn_quit.configure(state=tk.NORMAL, cursor="hand2")
        else:
            self._btn_quit.configure(state=tk.DISABLED, cursor="")

    def _set_banner(
        self,
        kind: Literal["done", "error"],
        text: str,
        *,
        duration_sec: float,
    ) -> None:
        self._banner_kind = kind
        self._banner_text = text
        self._banner_until = (time.monotonic() + duration_sec) if duration_sec > 0 else 0.0

    def _clear_banner(self) -> None:
        self._banner_kind = ""
        self._banner_text = ""
        self._banner_until = 0.0

    def _refresh_tray_visual(self) -> None:
        icon = self._tray_icon
        if icon is None:
            return
        bg_count, _, _ = self._snapshot_bg_state()
        live_done, live_inflight, _ = self._get_live_progress()
        base_titles: dict[str, str] = {
            "idle": "待机",
            "recording": "录制中",
            "paused": "已暂停",
            "self_test": "自检中",
        }
        parts = [base_titles.get(self._state, "待机")]
        if live_done > 0:
            parts.append(f"实时已解 {live_done} 片")
        elif live_inflight > 0:
            parts.append("实时解析中")
        if bg_count == 1:
            parts.append("后台 1 场整理中")
        elif bg_count >= 2:
            parts.append(f"并发 {bg_count} 场整理中")
        title = f"会议助手（{' · '.join(parts)}）"

        icon_state: TrayIconState = self._state
        if self._state == "idle":
            if bg_count > 0:
                icon_state = "transcribing"
            elif self._banner_until > 0.0 and time.monotonic() < self._banner_until:
                if self._banner_kind == "done":
                    icon_state = "done"
                elif self._banner_kind == "error":
                    icon_state = "error"
        try:
            icon.icon = create_tray_icon_image(icon_state)
            icon.title = title
            icon.update_menu()
        except Exception:
            pass

    def _set_state(
        self,
        new_state: TrayIconState,
        *,
        message: str = "",
        transient_sec: float = 0.0,
    ) -> None:
        if new_state in ("done", "error"):
            # 前台保持待机态不阻塞新录制，仅在紧凑条展示瞬态轻提示
            self._state = "idle"
            self._status_message = ""
            self._set_banner(new_state, message, duration_sec=transient_sec)
        elif new_state == "transcribing":
            self._state = "idle"
            self._status_message = ""
        else:
            self._state = new_state
            self._status_message = message
            if new_state in ("recording", "paused", "self_test"):
                self._clear_banner()
            elif transient_sec <= 0.0:
                self._clear_banner()

        self._stop_confirm_until = 0.0
        if self._state == "idle" and self._reset_title_on_idle:
            self._reset_title_on_idle = False
            self._active_title = ""
            self._set_title_placeholder()
        self._refresh_tray_visual()
        self._render_overlay()

    def _refresh_monitors(self) -> list[MonitorInfo]:
        """重新枚举物理显示器列表，异常时安全保留空列表。"""
        try:
            self._monitors = list_monitors()
        except Exception as exc:
            print(f"[tray] 警告：枚举显示器列表失败：{exc}", file=sys.stderr)
            self._monitors = []
        return list(self._monitors)

    def _effective_ui_capture_target(self) -> str:
        """返回 UI 上应高亮的选屏键；若已保存的显示器已拔出则优雅回退高亮 'auto'。"""
        target = self._capture_target
        if not target or target.lower() == "auto":
            return "auto"
        for mon in self._monitors:
            if mon.unique_id == target:
                return mon.unique_id
        idx_str = target[6:].strip() if target.lower().startswith("index:") else target
        if idx_str.isdigit():
            idx_val = int(idx_str)
            for mon in self._monitors:
                if mon.index == idx_val:
                    return mon.unique_id
        return "auto"

    def _rebuild_capture_buttons(self) -> None:
        """按当前检测到的物理屏幕动态渲染平铺选屏按钮组（超过 3 块屏时自动折行）。"""
        frame = self._capture_btns_frame
        if frame is None:
            return
        for child in frame.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass
        self._capture_buttons.clear()

        items: list[tuple[str, str]] = [("auto", "自动")]
        for mon in self._monitors:
            items.append((mon.unique_id, mon.short_label))

        max_per_row = 4 if len(self._monitors) <= 3 else 3
        rows: list[list[tuple[str, str]]] = [
            items[i : i + max_per_row] for i in range(0, len(items), max_per_row)
        ]

        for row_idx, row_items in enumerate(rows):
            row_container = tk.Frame(frame, bg="#18181B")
            row_container.pack(fill=tk.X, pady=(0 if row_idx == 0 else 4, 0))
            self._bind_drag_widget(row_container)
            for col_idx, (target_key, label_text) in enumerate(row_items):
                btn = tk.Button(
                    row_container,
                    text=label_text,
                    command=lambda t=target_key: self._enqueue("select_capture_target", t),
                    bg="#27272A",
                    fg="#D4D4D8",
                    activebackground="#3F3F46",
                    activeforeground="#FFFFFF",
                    relief=tk.FLAT,
                    bd=0,
                    padx=6,
                    pady=2,
                    font=("Segoe UI", 8),
                    cursor="hand2",
                )
                btn.pack(side=tk.LEFT, padx=(0 if col_idx == 0 else 4, 0))
                self._capture_buttons[target_key] = btn

        self._update_capture_button_styles()

    def _update_capture_button_styles(self) -> None:
        """根据当前有效截屏目标更新平铺选屏按钮高亮样式。"""
        active_key = self._effective_ui_capture_target()
        for key, btn in self._capture_buttons.items():
            if key == active_key:
                btn.configure(
                    bg="#2563EB",
                    fg="#FFFFFF",
                    activebackground="#1D4ED8",
                    activeforeground="#FFFFFF",
                )
            else:
                btn.configure(
                    bg="#27272A",
                    fg="#D4D4D8",
                    activebackground="#3F3F46",
                    activeforeground="#FFFFFF",
                )

    @staticmethod
    def _format_highlight_label(target: str, monitor: MonitorInfo) -> str:
        """构造 1 秒亮蓝边框顶部提示徽标文案。"""
        if not target or target.lower() == "auto":
            mon_desc = monitor.brand or monitor.short_label
            return f"已选截屏：自动（腾讯会议窗 → 主屏 {mon_desc}）"
        pos_primary = f"{monitor.position_hint}{'主' if monitor.is_primary else ''}"
        head = f"屏{monitor.index}·{pos_primary}" if pos_primary else f"屏{monitor.index}"
        detail = (
            f"{monitor.brand} {monitor.width}×{monitor.height}"
            if monitor.brand
            else f"{monitor.width}×{monitor.height}"
        )
        return f"已选截屏：{head} ({detail})"

    def _flash_monitor_border(self, target: str) -> None:
        """在目标屏幕四周闪现 1 秒亮蓝边框与提示标签，且对闪框自身启用截屏隐身。"""
        if self._root is None:
            return
        if not self._monitors:
            self._refresh_monitors()
        mon = (
            find_primary_monitor(self._monitors)
            if not target or target.lower() == "auto"
            else resolve_target_monitor(target, self._monitors)
        )
        if mon is None:
            return
        if self._highlight_overlay is None:
            self._highlight_overlay = ScreenHighlightOverlay(self._root)
        label_text = self._format_highlight_label(target, mon)
        self._highlight_overlay.show(mon, label_text, duration_ms=HIGHLIGHT_DURATION_MS)
        try:
            self._root.lift()
        except Exception:
            pass

    def _format_bg_status_row(self) -> tuple[str, str]:
        """格式化展开面板中「后台」状态行的单行文案与前景色。"""
        bg_count, active_jobs, last_finished = self._snapshot_bg_state()
        live_done, live_inflight, live_failed = self._get_live_progress()

        live_part = ""
        if live_done > 0 and live_inflight > 0:
            live_part = f"实时已解{live_done}片(解析中)"
        elif live_done > 0:
            live_part = f"实时已解{live_done}片"
        elif live_inflight > 0:
            live_part = "实时解析中..."
        elif live_failed > 0:
            live_part = f"实时异常({live_failed}片待补)"

        bg_part = ""
        if bg_count == 1 and active_jobs:
            job = active_jobs[0]
            stage_map = {
                "queued": "排队中...",
                "encoding": "压码中...",
                "transcribing": "转写中...",
                "generating_minutes": "写纪要中...",
                "triggering": "推送中...",
            }
            stage_text = stage_map.get(job.stage, "处理中...")
            bg_part = f"{_truncate_text(job.label, 14)} {stage_text}"
        elif bg_count >= 2:
            short_stage = {
                "queued": "排队",
                "encoding": "压码",
                "transcribing": "转写",
                "generating_minutes": "纪要",
                "triggering": "推送",
            }
            items = [
                f"{_truncate_text(j.label, 8)}({short_stage.get(j.stage, '处理')})"
                for j in active_jobs[:2]
            ]
            if len(active_jobs) > 2:
                items.append("…")
            bg_part = f"并发({bg_count})：" + ", ".join(items)

        if live_part and bg_part:
            return (f"{live_part} | {bg_part}", "#93C5FD")
        if bg_part:
            return (bg_part, "#93C5FD")
        if live_part:
            color = "#FCA5A5" if (live_done == 0 and live_inflight == 0 and live_failed > 0) else "#93C5FD"
            return (live_part, color)

        if last_finished is not None:
            short_name = _truncate_text(last_finished.label, 14)
            if last_finished.stage == "done":
                if last_finished.delivery == "orca":
                    return (f"✓ {short_name} 已推送纪要助手", "#34D399")
                if last_finished.delivery == "none":
                    return (f"✓ {short_name} 转写已完成", "#34D399")
                return (f"✓ {short_name} 已生成纪要", "#34D399")
            if last_finished.stage == "failed":
                return (f"✕ {short_name} 转写失败", "#FCA5A5")

        return ("空闲", "#71717A")

    def _render_bg_status_label(self) -> None:
        if self._bg_status_label is None:
            return
        bg_text, bg_color = self._format_bg_status_row()
        self._bg_status_label.configure(text=bg_text, fg=bg_color)

    def _render_panel_controls(self) -> None:
        self._update_capture_button_styles()

        if self._btn_audio_mode is not None:
            audio_text = "🎧 双轨耳机" if self._audio_mode == "dual_track" else "🔊 仅远端"
            audio_state = tk.DISABLED if self._state in ("recording", "paused") else tk.NORMAL
            self._btn_audio_mode.configure(text=audio_text, state=audio_state)

        if self._stats_label is not None:
            frames = self._session.frame_count if self._session is not None else 0
            marks = self._session.mark_count if self._session is not None else 0
            self._stats_label.configure(text=f"帧: {frames}  标: {marks}")

        self._render_bg_status_label()
        self._update_quit_button_state()

    def _render_overlay(self) -> None:
        if (
            self._root is None
            or self._dot_label is None
            or self._text_label is None
            or self._btn_start is None
            or self._btn_mark is None
            or self._btn_pause is None
            or self._btn_stop is None
            or self._btn_expand is None
            or self._btn_hide is None
        ):
            return

        if self._overlay_hidden:
            self._root.withdraw()
            self._exclude_from_capture_applied = False
            self._render_bg_status_label()
            self._update_quit_button_state()
            return

        now = time.monotonic()
        bg_count, _, _ = self._snapshot_bg_state()
        live_done, live_inflight, _ = self._get_live_progress()

        rec_tags: list[str] = []
        if live_done > 0:
            rec_tags.append(f"已解{live_done}" if bg_count > 0 else f"已解{live_done}片")
        elif live_inflight > 0:
            rec_tags.append("解析中")
        if bg_count == 1:
            rec_tags.append("后台1")
        elif bg_count >= 2:
            rec_tags.append(f"并发{bg_count}")
        rec_suffix = (" · " + " · ".join(rec_tags)) if rec_tags else ""

        marks = self._session.mark_count if self._session is not None else 0
        mark_btn_text = f"⭐ 打标({marks})" if marks > 0 else "⭐ 打标"
        self._btn_mark.configure(text=mark_btn_text)
        self._btn_expand.configure(text="▴" if self._expanded else "▾")

        confirming_stop = (
            self._state in ("recording", "paused")
            and self._stop_confirm_until > 0.0
            and now < self._stop_confirm_until
        )
        if confirming_stop:
            self._btn_stop.configure(
                text="确认结束?",
                bg="#EA580C",
                fg="#FFFFFF",
                activebackground="#C2410C",
                activeforeground="#FFFFFF",
            )
        else:
            self._btn_stop.configure(
                text="■ 结束",
                bg="#7F1D1D",
                fg="#FEE2E2",
                activebackground="#991B1B",
                activeforeground="#FFFFFF",
            )

        desired_buttons: tuple[tk.Widget, ...]
        allow_panel = True

        if self._state == "idle":
            banner_active = self._banner_until > 0.0 and now < self._banner_until
            if bg_count > 0:
                self._dot_label.configure(text="●", fg="#60A5FA")
                idle_bg_text = f"待机 · 后台{bg_count}" if bg_count == 1 else f"待机 · 并发{bg_count}"
                self._text_label.configure(text=idle_bg_text, fg="#BFDBFE")
            elif banner_active and self._banner_kind == "done":
                self._dot_label.configure(text="✓", fg="#34D399")
                self._text_label.configure(text=self._banner_text or "已生成纪要", fg="#D1FAE5")
            elif banner_active and self._banner_kind == "error":
                self._dot_label.configure(text="✕", fg="#F87171")
                err_short = (self._banner_text or "后台转写失败")[:36]
                self._text_label.configure(text=err_short, fg="#FECACA")
            else:
                self._dot_label.configure(text="●", fg="#34D399")
                self._text_label.configure(text=self._status_message or "待机", fg="#E4E4E7")
            desired_buttons = (self._btn_start, self._btn_expand, self._btn_hide)
        elif self._state == "recording":
            elapsed = self._session.elapsed_sec if self._session is not None else 0.0
            dot_color = "#EF4444" if self._blink_on else "#991B1B"
            self._dot_label.configure(text="●", fg=dot_color)
            if now < self._mark_flash_until:
                self._text_label.configure(
                    text=f"✓ 已打标 {format_mmss(elapsed)}{rec_suffix}", fg="#34D399"
                )
            else:
                self._text_label.configure(text=f"REC {format_mmss(elapsed)}{rec_suffix}", fg="#F4F4F5")
            self._btn_pause.configure(
                text="❚❚ 暂停",
                bg="#27272A",
                fg="#E4E4E7",
                activebackground="#3F3F46",
                activeforeground="#FFFFFF",
            )
            desired_buttons = (self._btn_mark, self._btn_pause, self._btn_stop, self._btn_expand)
        elif self._state == "paused":
            elapsed = self._session.elapsed_sec if self._session is not None else 0.0
            self._dot_label.configure(text="❚❚", fg="#F59E0B")
            if now < self._mark_flash_until:
                self._text_label.configure(
                    text=f"✓ 已打标 {format_mmss(elapsed)}{rec_suffix}", fg="#34D399"
                )
            else:
                self._text_label.configure(text=f"{format_mmss(elapsed)}{rec_suffix}", fg="#FDE68A")
            self._btn_pause.configure(
                text="▶ 继续",
                bg="#065F46",
                fg="#D1FAE5",
                activebackground="#047857",
                activeforeground="#FFFFFF",
            )
            desired_buttons = (self._btn_mark, self._btn_pause, self._btn_stop, self._btn_expand)
        else:  # self_test
            self._dot_label.configure(text="●", fg="#60A5FA")
            self._text_label.configure(text="SELF-TEST OK", fg="#E0F2FE")
            desired_buttons = (self._btn_start, self._btn_expand, self._btn_hide)

        self._sync_action_buttons(desired_buttons)
        self._render_bg_status_label()
        self._update_quit_button_state()

        show_panel = bool(self._expanded and allow_panel)
        if show_panel:
            self._render_panel_controls()
            if not self._panel_mapped and self._panel_sep is not None and self._panel_frame is not None:
                self._panel_sep.pack(fill=tk.X, pady=(6, 4))
                self._panel_frame.pack(fill=tk.X)
                self._panel_mapped = True
        else:
            if self._panel_mapped and self._panel_sep is not None and self._panel_frame is not None:
                self._panel_sep.pack_forget()
                self._panel_frame.pack_forget()
                self._panel_mapped = False

        self._root.deiconify()
        self._root.attributes("-topmost", True)
        self._sync_geometry()
        self._ensure_exclude_from_capture()

    def _ensure_bg_executor(self) -> ThreadPoolExecutor:
        with self._bg_jobs_lock:
            if self._bg_executor is None:
                max_workers = max(1, int(self.config.transcribe.max_concurrent_meetings))
                self._bg_executor = ThreadPoolExecutor(
                    max_workers=max_workers,
                    thread_name_prefix="meeting-bg-pool",
                )
            return self._bg_executor

    def _on_bg_future_done(self, fut: Future[Any]) -> None:
        with self._bg_jobs_lock:
            self._bg_futures.discard(fut)

    def _wait_bg_jobs(self, timeout: float = 10.0) -> bool:
        """等待当前所有已提交后台并发任务完成（供测试与诊断使用）。"""
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            with self._bg_jobs_lock:
                pending_futs = list(self._bg_futures)
                active_cnt = len(self._bg_active_jobs)
            if not pending_futs and active_cnt == 0:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            for fut in pending_futs:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                try:
                    fut.result(timeout=min(0.1, rem))
                except Exception:
                    pass

    def _run_bg_job(self, job: BackgroundJob, pending: PendingFinalization) -> None:
        """在后台有界并发池中执行单场会议的压码、等待在途实时预解析、补转尾片与触发 Orca。"""
        try:
            def _on_stage(stage: str, current_job: BackgroundJob = job) -> None:
                with self._bg_jobs_lock:
                    if current_job.job_id in self._bg_active_jobs:
                        current_job.stage = stage  # type: ignore[assignment]
                self._enqueue("bg_job_update", (current_job.job_id, stage, ""))

            process_pending_recording(
                pending,
                auto_transcribe=True,
                auto_trigger=True,
                on_stage=_on_stage,
            )
            share_url = ""
            try:
                cur_status = MeetingBundle(job.bundle_dir).read_status()
                raw_url = (cur_status.stats or {}).get("share_url", "") if cur_status else ""
                if isinstance(raw_url, str) and raw_url.strip():
                    share_url = raw_url.strip()
            except Exception:
                pass
            if share_url:
                print(f"[tray] 在线纪要分享链接（#{job.job_id}）：{share_url}")
            with self._bg_jobs_lock:
                job.stage = "done"
                job.error = ""
                self._bg_active_jobs.pop(job.job_id, None)
                self._bg_last_finished = job
            self._enqueue("bg_job_update", (job.job_id, "done", str(job.bundle_dir)))
        except Exception as exc:
            safe_err = redact_secret(str(exc))
            with self._bg_jobs_lock:
                job.stage = "failed"
                job.error = safe_err
                self._bg_active_jobs.pop(job.job_id, None)
                self._bg_last_finished = job
            self._enqueue("bg_job_update", (job.job_id, "failed", safe_err))

    def _show_quit_blocked_notice(self, reason: str) -> None:
        """在禁止退出期间弹出纯提示警告框（无强退选项）。"""
        if os.name != "nt":
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.MessageBoxW.argtypes = [
            wintypes.HWND,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.UINT,
        ]
        user32.MessageBoxW.restype = ctypes.c_int
        user32.MessageBoxW(
            0,
            reason,
            "Meeting Assistant",
            MB_OK | MB_ICONWARNING,
        )

    def _start_recording_now(self, title: str = "") -> None:
        if self._state in ("recording", "paused"):
            return
        self._session_seq += 1
        tok = self._session_seq
        self._active_session_token = tok
        self._live_progress = (0, 0, 0)
        try:
            session = LiveRecordingSession(
                self.config,
                audio_mode=self._audio_mode,
                capture_target=self._capture_target,
                on_live_progress=lambda c, i, f, _tok=tok: self._enqueue(
                    "live_progress", (_tok, c, i, f)
                ),
            )
            bundle = session.start(title=title)
            self._session = session
            self._audio_mode = session.audio_mode
            self._mark_flash_until = 0.0
            self._stop_confirm_until = 0.0
            self._active_title = title
            self._reset_title_on_idle = True
            self._lock_title_entry(title)
            print(f"[tray] 开始录制：{bundle.root}（模式={session.audio_mode}）")
            self._set_state("recording")
        except Exception as exc:
            self._active_session_token = 0
            self._live_progress = (0, 0, 0)
            err = redact_secret(str(exc))
            print(f"[tray] 启动录制失败：{err}", file=sys.stderr)
            self._set_state("error", message=f"启动失败：{err}", transient_sec=5.0)

    def _stop_recording_async(self) -> None:
        if self._session is None or self._state not in ("recording", "paused"):
            return
        session = self._session
        self._session = None
        self._active_session_token = 0
        self._live_progress = (0, 0, 0)
        active_title = self._active_title
        self._stop_confirm_until = 0.0

        try:
            pending = session.stop_capture()
        except Exception as exc:
            safe_err = redact_secret(str(exc))
            print(f"[tray] 停止录制失败：{safe_err}", file=sys.stderr)
            self._set_state("error", message=f"停录失败：{safe_err}", transient_sec=5.0)
            return

        label = _build_job_label(pending.meta.meeting_id, pending.meta.title or active_title)
        delivery = resolve_minutes_delivery(self.config)
        with self._bg_jobs_lock:
            job_id = self._bg_next_job_id
            self._bg_next_job_id += 1
            job = BackgroundJob(
                job_id=job_id,
                meeting_id=pending.meta.meeting_id,
                label=label,
                bundle_dir=pending.bundle.root,
                stage="queued",
                delivery=delivery,
            )
            self._bg_active_jobs[job_id] = job
            bg_total = len(self._bg_active_jobs)

        executor = self._ensure_bg_executor()
        fut = executor.submit(self._run_bg_job, job, pending)
        with self._bg_jobs_lock:
            self._bg_futures.add(fut)
        fut.add_done_callback(self._on_bg_future_done)
        print(
            f"[tray] 已释放采集硬件并提交后台并发池（#{job_id} {label}，进行中 {bg_total} 场）："
            f"{pending.bundle.root}"
        )
        self._set_state("idle")

    def _handle_stop_confirm_click(self) -> None:
        if self._state not in ("recording", "paused"):
            self._stop_confirm_until = 0.0
            return
        now = time.monotonic()
        if self._stop_confirm_until > 0.0 and now < self._stop_confirm_until:
            self._stop_confirm_until = 0.0
            self._stop_recording_async()
        else:
            self._stop_confirm_until = now + STOP_CONFIRM_TIMEOUT_SEC
            self._render_overlay()

    def _handle_event(self, event_name: str, payload: Any) -> None:
        if event_name == "start_recording":
            if self._state == "idle":
                title = self.get_effective_title()
                self._start_recording_now(title)
        elif event_name == "toggle_record":
            self._stop_confirm_until = 0.0
            if self._state in ("recording", "paused"):
                self._stop_recording_async()
            elif self._state == "idle":
                title = self.get_effective_title()
                self._start_recording_now(title)
        elif event_name == "request_stop_confirm":
            self._handle_stop_confirm_click()
        elif event_name == "stop_recording":
            self._stop_confirm_until = 0.0
            if self._state in ("recording", "paused"):
                self._stop_recording_async()
        elif event_name == "mark":
            if self._session is not None and self._state in ("recording", "paused"):
                self._stop_confirm_until = 0.0
                try:
                    entry = self._session.mark()
                    if entry is not None:
                        self._mark_flash_until = time.monotonic() + 1.5
                        print(f"[tray] 已重点打标 @ {format_mmss(entry.offset_sec)} -> {entry.file}")
                    self._render_overlay()
                except Exception as exc:
                    print(f"[tray] 打标失败：{exc}", file=sys.stderr)
                    self._render_overlay()
        elif event_name == "toggle_pause":
            if self._session is not None and self._state in ("recording", "paused"):
                self._stop_confirm_until = 0.0
                if self._state == "recording":
                    self._session.pause()
                    self._set_state("paused")
                elif self._state == "paused":
                    self._session.resume()
                    self._set_state("recording")
        elif event_name == "toggle_expand":
            self._expanded = not self._expanded
            self._render_overlay()
        elif event_name == "hide_overlay":
            self._overlay_hidden = True
            self._refresh_tray_visual()
            self._render_overlay()
        elif event_name == "show_overlay":
            self._overlay_hidden = False
            self._refresh_tray_visual()
            self._render_overlay()
            if self._root is not None:
                try:
                    self._root.lift()
                    self._root.attributes("-topmost", True)
                except Exception:
                    pass
        elif event_name == "toggle_overlay":
            self._overlay_hidden = not self._overlay_hidden
            self._refresh_tray_visual()
            self._render_overlay()
            if not self._overlay_hidden and self._root is not None:
                try:
                    self._root.lift()
                    self._root.attributes("-topmost", True)
                except Exception:
                    pass
        elif event_name == "select_capture_target":
            raw_t = str(payload or "").strip()
            new_target = "auto" if not raw_t or raw_t.lower() == "auto" else raw_t
            self._capture_target = new_target
            if self._session is not None and self._state in ("recording", "paused"):
                try:
                    self._session.set_capture_target(new_target)
                except Exception as exc:
                    print(f"[tray] 热切换截屏目标失败：{exc}", file=sys.stderr)
            if not self.self_test:
                save_ui_state(resolve_ui_state_path(self.config), capture_target=new_target)
            self._update_capture_button_styles()
            self._flash_monitor_border(new_target)
            print(f"[tray] 已选择截屏目标：{new_target}")
        elif event_name == "refresh_monitors":
            self._refresh_monitors()
            self._rebuild_capture_buttons()
            self._sync_geometry()
            print(f"[tray] 已刷新显示器列表：{[m.short_label for m in self._monitors]}")
        elif event_name == "toggle_audio_mode":
            if self._state not in ("recording", "paused"):
                self._audio_mode = (
                    "remote_only" if self._audio_mode == "dual_track" else "dual_track"
                )
                print(f"[tray] 已切换音频模式：{self._audio_mode}")
                self._refresh_tray_visual()
                self._render_overlay()
        elif event_name == "open_records":
            target = self.config.paths.records_root
            target.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(str(target))
        elif event_name == "open_voice_studio":
            try:
                if self._voice_studio is None or not self._voice_studio.is_running:
                    from meeting_assistant.voice_studio import VoiceStudioServer

                    self._voice_studio = VoiceStudioServer(self.config, port=0)
                    url = self._voice_studio.start()
                    print(f"[tray] 已启动团队声纹标注工作台：{url}")
                self._voice_studio.open_browser()
            except Exception as exc:
                safe_err = redact_secret(str(exc))
                print(f"[tray] 启动声纹标注工作台失败：{safe_err}", file=sys.stderr)
                self._set_banner("error", "声纹工作台启动失败", duration_sec=4.0)
                self._refresh_tray_visual()
                self._render_overlay()
        elif event_name == "live_progress":
            if self._state not in ("recording", "paused") or not isinstance(payload, tuple):
                return
            if len(payload) == 4:
                tok, c, i, f = payload
                if int(tok) != self._active_session_token:
                    return
                self._live_progress = (int(c), int(i), int(f))
            elif len(payload) == 3:
                c, i, f = payload
                self._live_progress = (int(c), int(i), int(f))
            else:
                return
            self._refresh_tray_visual()
            self._render_overlay()
        elif event_name == "bg_job_update":
            job_id, stage, detail = payload
            bg_count, _, last_finished = self._snapshot_bg_state()
            if stage == "done":
                print(f"[tray] 后台处理完成（#{job_id}）：{detail}")
                if bg_count == 0 and self._state == "idle":
                    delivery = (
                        last_finished.delivery
                        if last_finished is not None
                        else resolve_minutes_delivery(self.config)
                    )
                    if delivery == "orca":
                        done_banner = "已推送纪要"
                    elif delivery == "none":
                        done_banner = "转写已完成"
                    else:
                        done_banner = "已生成纪要"
                    self._set_banner("done", done_banner, duration_sec=3.0)
            elif stage == "failed":
                print(f"[tray] 后台转写失败（#{job_id}）：{detail}", file=sys.stderr)
                if bg_count == 0 and self._state == "idle":
                    self._set_banner("error", "后台转写失败", duration_sec=5.0)
            self._refresh_tray_visual()
            self._render_overlay()
        elif event_name == "quit":
            if not self.self_test:
                block_reason = self._get_quit_block_reason()
                if block_reason is not None:
                    print(f"[tray] 已阻止退出：{block_reason}")
                    self._show_quit_blocked_notice(block_reason)
                    return
            self._shutdown()

    def _poll_loop(self) -> None:
        if self._shutting_down or self._root is None:
            return
        self._poll_job = None

        while True:
            try:
                event_name, payload = self._events.get_nowait()
            except queue.Empty:
                break
            self._handle_event(event_name, payload)
            if self._shutting_down:
                return

        now = time.monotonic()
        needs_render = False

        if self._banner_until > 0.0 and now >= self._banner_until:
            self._clear_banner()
            self._refresh_tray_visual()
            needs_render = True

        if self._stop_confirm_until > 0.0 and now >= self._stop_confirm_until:
            self._stop_confirm_until = 0.0
            needs_render = True

        if self._state == "recording":
            self._blink_on = int(now * 2) % 2 == 0
            needs_render = True
        elif self._state == "paused" and self._mark_flash_until > 0.0 and now >= self._mark_flash_until:
            self._mark_flash_until = 0.0
            needs_render = True

        if needs_render:
            self._render_overlay()

        if not self._shutting_down and self._root is not None:
            self._poll_job = self._root.after(150, self._poll_loop)

    def _shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True

        if self._voice_studio is not None:
            try:
                self._voice_studio.stop()
            except Exception:
                pass
            self._voice_studio = None

        if self._highlight_overlay is not None:
            self._highlight_overlay.clear()
            self._highlight_overlay = None

        if self._root is not None and self._poll_job is not None:
            try:
                self._root.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None

        # 若正在录制，先安全停录并封装本地数据包，避免丢失录音
        self._active_session_token = 0
        self._live_progress = (0, 0, 0)
        if self._session is not None and self._state in ("recording", "paused"):
            try:
                saved = self._session.stop(auto_transcribe=False, auto_trigger=False)
                print(f"[tray] 退出前已安全保存当前录制数据包：{saved}")
            except Exception as exc:
                print(f"[tray] 退出前安全停录出错：{exc}", file=sys.stderr)
            finally:
                self._session = None

        # 关闭后台并发池（未启动的队列项取消，已运行线程交由守护线程自然退出）
        with self._bg_jobs_lock:
            bg_executor = self._bg_executor
            self._bg_executor = None
        if bg_executor is not None:
            try:
                bg_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

        self._stop_show_event_listener()

        if self._hotkey_mgr is not None:
            self._hotkey_mgr.stop()
            self._hotkey_mgr = None

        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
            self._tray_icon = None

        if self._tray_thread is not None and self._tray_thread.is_alive():
            self._tray_thread.join(timeout=2.0)
            self._tray_thread = None

        if self._root is not None:
            try:
                self._root.quit()
                self._root.destroy()
            except Exception:
                pass
            self._root = None

        self._release_single_instance_mutex()

    def run(self) -> int:
        if not self._acquire_single_instance_mutex():
            return 0

        prev_sigint = None
        try:
            self._build_overlay_ui()
            self._start_show_event_listener()
            hotkey_statuses = self._start_hotkeys()
            self._start_tray_icon()

            if self.self_test:
                self._set_state("self_test")
                assert self._root is not None
                self._root.update()
                self._ensure_exclude_from_capture()
                overlay_w = self._root.winfo_width()
                overlay_h = self._root.winfo_height()
                ok_names = [s.name for s in hotkey_statuses.values() if s.registered]
                fail_names = [f"{s.name}({s.error})" for s in hotkey_statuses.values() if not s.registered]
                monitor_labels = [m.short_label for m in self._monitors]
                print(
                    f"[tray --self-test] 托盘已启动 | 浮窗渲染成功 ({overlay_w}x{overlay_h}) | "
                    f"已注册热键={ok_names} | 占用/失败={fail_names} | "
                    f"exclude_from_capture={self._exclude_from_capture_applied} | "
                    f"monitors={monitor_labels} | capture_target={self._capture_target}"
                )
                self._root.after(int(self.self_test_sec * 1000), lambda: self._enqueue("quit"))
            else:
                hk_toggle = format_hotkey_label(self.config.capture.hotkey_toggle)
                self._set_state("idle")
                print(
                    "[tray] 会议托盘助手已启动（常驻悬浮操作条）："
                    f"录/停={hk_toggle} | "
                    f"打标={format_hotkey_label(self.config.capture.hotkey_mark)} | "
                    f"暂停={format_hotkey_label(self.config.capture.hotkey_pause)} | "
                    f"exclude_from_capture={self._exclude_from_capture_applied}"
                )

            # 允许控制台模式下 Ctrl+C 优雅退出
            if threading.current_thread() is threading.main_thread():
                try:
                    prev_sigint = signal.getsignal(signal.SIGINT)
                    signal.signal(signal.SIGINT, lambda _s, _f: self._enqueue("quit"))
                except Exception:
                    prev_sigint = None

            assert self._root is not None
            self._poll_job = self._root.after(100, self._poll_loop)
            self._root.mainloop()
        finally:
            self._shutdown()
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except Exception:
                    pass

        if self.self_test:
            print("[tray --self-test] 自检干净退出完成。")
        return 0


def run_cli(args: argparse.Namespace, config: AppConfig) -> int:
    """`meeting-assistant tray` 命令入口。"""
    app = MeetingTrayApp(
        config,
        self_test=bool(getattr(args, "self_test", False)),
        self_test_sec=float(getattr(args, "self_test_sec", 1.0)),
    )
    return app.run()
