"""腾讯会议窗口优先后台捕获 + 多屏物理显示器选择与真实主屏回退模块。"""

from __future__ import annotations

import ctypes
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import mss
import numpy as np
from PIL import Image

PW_RENDERFULLCONTENT = 2
DEFAULT_TARGET_KEYWORDS: tuple[str, ...] = ("腾讯会议", "wemeet", "voov")
DEFAULT_EXCLUDE_KEYWORDS: tuple[str, ...] = ("meeting assistant", "meeting-assistant")
MIN_WINDOW_WIDTH = 400
MIN_WINDOW_HEIGHT = 300
BLACK_FRAME_LUMA_THRESHOLD = 4.0

_MONITOR_BRAND_RE = re.compile(r"DISPLAY#([A-Za-z0-9_-]+)#", re.IGNORECASE)
_COMPACT_BRAND_RE = re.compile(r"^([A-Za-z]{2,8})")

_dpi_initialized = False


def ensure_dpi_awareness() -> None:
    """在 Windows 上启用高 DPI 感知，避免高缩放屏下 PrintWindow / GetWindowRect 裁切。"""
    global _dpi_initialized
    if _dpi_initialized or os.name != "nt":
        return
    _dpi_initialized = True
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


@dataclass(frozen=True)
class WindowCandidate:
    hwnd: int
    title: str
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    unique_id: str
    brand: str
    left: int
    top: int
    width: int
    height: int
    is_primary: bool
    position_hint: str
    short_label: str


@dataclass(frozen=True)
class CaptureResult:
    image: Image.Image
    source: Literal["window", "monitor"]
    window_title: str = ""
    monitor_label: str = ""


def _image_gray_mean(image: Image.Image) -> float:
    small = image.convert("L").resize((160, 90), Image.Resampling.BILINEAR)
    return float(np.asarray(small, dtype=np.float32).mean())


def find_target_meeting_window(
    *,
    keywords: Sequence[str] = DEFAULT_TARGET_KEYWORDS,
    exclude_keywords: Sequence[str] = DEFAULT_EXCLUDE_KEYWORDS,
    min_width: int = MIN_WINDOW_WIDTH,
    min_height: int = MIN_WINDOW_HEIGHT,
) -> WindowCandidate | None:
    """枚举当前可见且未最小化的顶层窗口，返回匹配会议关键词且面积最大的窗口。"""
    if os.name != "nt":
        return None

    import win32gui
    import win32process

    ensure_dpi_awareness()
    current_pid = os.getpid()
    lowered_targets = tuple(k.lower() for k in keywords if k.strip())
    lowered_excludes = tuple(k.lower() for k in exclude_keywords if k.strip())
    candidates: list[WindowCandidate] = []

    def _enum_callback(hwnd: int, _extra: object) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return True
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return True

            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid == current_pid:
                return True

            lower_title = title.lower()
            if any(ex in lower_title for ex in lowered_excludes):
                return True
            if not any(kw in lower_title for kw in lowered_targets):
                return True

            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            width = right - left
            height = bottom - top
            if width < min_width or height < min_height:
                return True

            candidates.append(
                WindowCandidate(hwnd=hwnd, title=title, width=width, height=height)
            )
        except Exception:
            pass
        return True

    win32gui.EnumWindows(_enum_callback, None)
    if not candidates:
        return None
    candidates.sort(key=lambda c: c.area, reverse=True)
    return candidates[0]


def capture_window_printwindow(hwnd: int) -> Image.Image | None:
    """使用 Win32 PrintWindow(PW_RENDERFULLCONTENT=2) 后台捕获指定窗口为 RGB 图像。"""
    if os.name != "nt":
        return None

    import win32gui
    import win32ui

    ensure_dpi_awareness()
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None

    hwnd_dc = 0
    mfc_dc = None
    save_dc = None
    save_bitmap = None
    try:
        hwnd_dc = win32gui.GetWindowDC(hwnd)
        if not hwnd_dc:
            return None
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        save_bitmap = win32ui.CreateBitmap()
        save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
        save_dc.SelectObject(save_bitmap)

        ok = ctypes.windll.user32.PrintWindow(
            hwnd,
            save_dc.GetSafeHdc(),
            PW_RENDERFULLCONTENT,
        )
        if not ok:
            return None

        bmp_info = save_bitmap.GetInfo()
        bmp_bytes = save_bitmap.GetBitmapBits(True)
        img = Image.frombuffer(
            "RGB",
            (int(bmp_info["bmWidth"]), int(bmp_info["bmHeight"])),
            bmp_bytes,
            "raw",
            "BGRX",
            0,
            1,
        ).copy()
        return img
    except Exception:
        return None
    finally:
        if save_bitmap is not None:
            try:
                win32gui.DeleteObject(save_bitmap.GetHandle())
            except Exception:
                pass
        if save_dc is not None:
            try:
                save_dc.DeleteDC()
            except Exception:
                pass
        if mfc_dc is not None:
            try:
                mfc_dc.DeleteDC()
            except Exception:
                pass
        if hwnd_dc:
            try:
                win32gui.ReleaseDC(hwnd, hwnd_dc)
            except Exception:
                pass


def _extract_monitor_brand(unique_id: str) -> str:
    """从 Windows 显示器 unique_id（如 DISPLAY#HKC2473#...）中提取硬件型号。"""
    if not unique_id:
        return ""
    match = _MONITOR_BRAND_RE.search(unique_id)
    if not match:
        return ""
    return match.group(1).strip()[:16]


def _compact_brand_name(brand: str) -> str:
    """将完整型号（如 HKC2473 / AOC2702）压缩为按钮紧凑品牌名（如 HKC / AOC）。"""
    cleaned = (brand or "").strip()
    if not cleaned:
        return ""
    match = _COMPACT_BRAND_RE.match(cleaned)
    if match:
        return match.group(1).upper()
    return cleaned[:6]


def _compute_position_hints(raw_monitors: Sequence[dict[str, Any]]) -> list[str]:
    """根据多屏中心相对位置生成紧凑方位提示（左/右/上/下/中），单屏返回空字符串。"""
    count = len(raw_monitors)
    if count <= 1:
        return [""] * count

    centers: list[tuple[float, float, float, float]] = []
    for item in raw_monitors:
        left = float(item.get("left", 0))
        top = float(item.get("top", 0))
        width = max(1.0, float(item.get("width", 1)))
        height = max(1.0, float(item.get("height", 1)))
        centers.append((left + width / 2.0, top + height / 2.0, width, height))

    mean_cx = sum(c[0] for c in centers) / count
    mean_cy = sum(c[1] for c in centers) / count

    hints: list[str] = []
    for cx, cy, width, height in centers:
        dx = cx - mean_cx
        dy = cy - mean_cy
        if abs(dx) >= abs(dy):
            if count >= 3 and abs(dx) < width * 0.25:
                if abs(dy) >= height * 0.25:
                    hints.append("上" if dy < 0 else "下")
                else:
                    hints.append("中")
            else:
                hints.append("左" if dx < 0 else "右")
        else:
            hints.append("上" if dy < 0 else "下")
    return hints


def _build_monitor_short_label(
    index: int,
    position_hint: str,
    is_primary: bool,
    brand: str,
) -> str:
    """构造按钮展示用紧凑标签，例如：屏1·左(AOC)、屏2·右主(HKC)、屏1·主(HKC)。"""
    primary_mark = "主" if is_primary else ""
    suffix = f"{position_hint}{primary_mark}"
    base = f"屏{index}·{suffix}" if suffix else f"屏{index}"
    compact = _compact_brand_name(brand)
    return f"{base}({compact})" if compact else base


def list_monitors() -> list[MonitorInfo]:
    """枚举当前系统全部物理显示器，按 mss 1-based 索引顺序返回 MonitorInfo 列表。"""
    ensure_dpi_awareness()
    with mss.MSS() as sct:
        raw_all = list(sct.monitors)

    if len(raw_all) > 1:
        raw_physical = raw_all[1:]
        start_index = 1
    elif len(raw_all) == 1:
        raw_physical = raw_all[:1]
        start_index = 1
    else:
        return []

    hints = _compute_position_hints(raw_physical)
    result: list[MonitorInfo] = []
    for offset, item in enumerate(raw_physical):
        index = start_index + offset
        left = int(item.get("left", 0))
        top = int(item.get("top", 0))
        width = int(item.get("width", 0))
        height = int(item.get("height", 0))
        raw_uid = str(item.get("unique_id") or "").strip()
        unique_id = raw_uid if raw_uid else f"mon:{left},{top},{width}x{height}"
        brand = _extract_monitor_brand(unique_id)
        raw_primary = item.get("is_primary")
        if raw_primary is None:
            is_primary = (left == 0 and top == 0)
        else:
            is_primary = bool(raw_primary)
        pos_hint = hints[offset]
        short_label = _build_monitor_short_label(index, pos_hint, is_primary, brand)
        result.append(
            MonitorInfo(
                index=index,
                unique_id=unique_id,
                brand=brand,
                left=left,
                top=top,
                width=width,
                height=height,
                is_primary=is_primary,
                position_hint=pos_hint,
                short_label=short_label,
            )
        )
    return result


def find_primary_monitor(monitors: Sequence[MonitorInfo] | None = None) -> MonitorInfo | None:
    """定位真实主显示器：优先 is_primary==True，其次 (left==0 and top==0)，最后兜底 monitors[0]。"""
    mon_list = list(monitors) if monitors is not None else list_monitors()
    if not mon_list:
        return None
    for mon in mon_list:
        if mon.is_primary:
            return mon
    for mon in mon_list:
        if mon.left == 0 and mon.top == 0:
            return mon
    return mon_list[0]


def resolve_target_monitor(target: str, monitors: Sequence[MonitorInfo]) -> MonitorInfo | None:
    """按目标标识解析物理显示器：支持 auto、unique_id、index:N 或纯数字 N，缺失时安全回退主屏。"""
    mon_list = list(monitors)
    if not mon_list:
        return None

    norm = (target or "").strip()
    if not norm or norm.lower() == "auto":
        return find_primary_monitor(mon_list)

    for mon in mon_list:
        if mon.unique_id == norm:
            return mon

    idx_str = norm[6:].strip() if norm.lower().startswith("index:") else norm
    if idx_str.isdigit():
        idx_val = int(idx_str)
        for mon in mon_list:
            if mon.index == idx_val:
                return mon

    return find_primary_monitor(mon_list)


def capture_monitor(monitor: MonitorInfo) -> Image.Image:
    """使用 mss.MSS() 抓取指定物理显示器区域并转为 RGB PIL.Image。"""
    ensure_dpi_awareness()
    region = {
        "left": int(monitor.left),
        "top": int(monitor.top),
        "width": int(monitor.width),
        "height": int(monitor.height),
    }
    with mss.MSS() as sct:
        raw = sct.grab(region)
        return Image.frombytes("RGB", raw.size, raw.rgb)


def capture_primary_monitor(monitor_index: int | None = None) -> Image.Image:
    """使用 mss.MSS() 抓取主显示器画面（monitor_index=None 时自动定位真实主屏）并转为 RGB PIL.Image。"""
    ensure_dpi_awareness()
    if monitor_index is None:
        primary = find_primary_monitor()
        if primary is not None:
            return capture_monitor(primary)

    with mss.MSS() as sct:
        monitors = sct.monitors
        if monitor_index is not None and 0 <= monitor_index < len(monitors):
            target = monitors[monitor_index]
        elif len(monitors) > 1:
            target = monitors[1]
        else:
            target = monitors[0]
        raw = sct.grab(target)
        return Image.frombytes("RGB", raw.size, raw.rgb)


class ScreenWindowCapturer:
    """支持自动模式（腾讯会议窗口优先 + 真实主屏回退）与指定物理屏幕锁定的截屏器。"""

    def __init__(
        self,
        *,
        window_keywords: Sequence[str] = DEFAULT_TARGET_KEYWORDS,
        exclude_keywords: Sequence[str] = DEFAULT_EXCLUDE_KEYWORDS,
        min_width: int = MIN_WINDOW_WIDTH,
        min_height: int = MIN_WINDOW_HEIGHT,
        black_luma_threshold: float = BLACK_FRAME_LUMA_THRESHOLD,
        capture_target: str = "auto",
        monitor_index: int | None = None,
    ) -> None:
        self.window_keywords = tuple(window_keywords)
        self.exclude_keywords = tuple(exclude_keywords)
        self.min_width = int(min_width)
        self.min_height = int(min_height)
        self.black_luma_threshold = float(black_luma_threshold)
        self.monitor_index: int | None = int(monitor_index) if monitor_index is not None else None
        self._target_lock = threading.RLock()
        self._capture_target = self._normalize_target(capture_target)

    @staticmethod
    def _normalize_target(target: str) -> str:
        norm = (target or "").strip()
        if not norm or norm.lower() == "auto":
            return "auto"
        return norm

    @property
    def capture_target(self) -> str:
        with self._target_lock:
            return self._capture_target

    def set_target(self, target: str) -> str:
        """线程安全地更新截屏目标（'auto' 或物理屏 unique_id / index）。"""
        normalized = self._normalize_target(target)
        with self._target_lock:
            self._capture_target = normalized
            return self._capture_target

    def capture_with_meta(self) -> CaptureResult:
        """抓取一帧并返回来源信息（window 或 monitor）及屏幕标签。"""
        target = self.capture_target

        if target != "auto":
            monitors = list_monitors()
            mon = resolve_target_monitor(target, monitors)
            if mon is not None:
                img = capture_monitor(mon)
                return CaptureResult(
                    image=img,
                    source="monitor",
                    window_title="",
                    monitor_label=mon.short_label,
                )
            fallback_img = capture_primary_monitor(self.monitor_index)
            return CaptureResult(
                image=fallback_img,
                source="monitor",
                window_title="",
                monitor_label="",
            )

        candidate = find_target_meeting_window(
            keywords=self.window_keywords,
            exclude_keywords=self.exclude_keywords,
            min_width=self.min_width,
            min_height=self.min_height,
        )
        if candidate is not None:
            img = capture_window_printwindow(candidate.hwnd)
            if img is not None and _image_gray_mean(img) >= self.black_luma_threshold:
                return CaptureResult(
                    image=img,
                    source="window",
                    window_title=candidate.title,
                    monitor_label="",
                )

        monitors = list_monitors()
        if self.monitor_index is not None:
            matched = next((m for m in monitors if m.index == self.monitor_index), None)
            fallback_img = capture_primary_monitor(self.monitor_index)
            label = matched.short_label if matched is not None else ""
        else:
            primary = find_primary_monitor(monitors)
            fallback_img = capture_primary_monitor(primary.index if primary is not None else None)
            label = primary.short_label if primary is not None else ""

        return CaptureResult(
            image=fallback_img,
            source="monitor",
            window_title="",
            monitor_label=label,
        )

    def capture(self) -> Image.Image:
        """抓取一帧 RGB 图像。"""
        return self.capture_with_meta().image
