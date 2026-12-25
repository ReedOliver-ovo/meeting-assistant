"""Granola 风格会议纪要单页自包含 HTML 渲染引擎。"""

from __future__ import annotations

import base64
import html
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import markdown
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from PIL import Image

from meeting_assistant.bundle import MeetingBundle, MeetingMeta, _atomic_write_text
from meeting_assistant.config import AppConfig
from meeting_assistant.timeline_merger import format_mmss

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_FRAME_TS_RE = re.compile(r"_(\d+)m(\d+)s(?:_MARK)?\.webp$", re.IGNORECASE)
_CN_SECTION_PREFIX_RE = re.compile(r"^[一二三四五六七八九十百]+、\s*")
_PRIO_LEVELS = frozenset({"P0", "P1", "P2"})
_SAFE_LINK_PREFIXES = ("http://", "https://", "mailto:", "#", "/", "./", "../")
_SAFE_IMG_PREFIXES = ("http://", "https://", "/", "./", "../")
_CTRL_AND_WS_RE = re.compile(r"[\x00-\x20\x7f]+")


@dataclass
class RenderHtmlResult:
    """单页 HTML 渲染结果。"""

    html_path: Path
    title: str
    bytes_size: int
    mark_frames_embedded: int


def _is_safe_url(raw_url: str, *, allow_mailto_and_anchor: bool) -> bool:
    """过滤 javascript:/data:/vbscript: 等危险协议，仅放行安全链接或相对路径。"""
    if not raw_url:
        return False
    unescaped = html.unescape(raw_url).strip()
    compact = _CTRL_AND_WS_RE.sub("", unescaped).lower()
    if not compact:
        return False
    prefixes = _SAFE_LINK_PREFIXES if allow_mailto_and_anchor else _SAFE_IMG_PREFIXES
    if any(compact.startswith(p) for p in prefixes):
        return True
    # 协议相对 URL //example.com 可能跨协议，这里禁止；不含冒号且不以 // 开头视为安全相对路径
    if compact.startswith("//"):
        return False
    return ":" not in compact.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]


def _append_class(elem: ET.Element, cls: str) -> None:
    existing = (elem.get("class") or "").split()
    if cls not in existing:
        existing.append(cls)
        elem.set("class", " ".join(existing))


def _element_plain_text(elem: ET.Element) -> str:
    return "".join(elem.itertext()).strip()


def _strip_comments_outside_fences(md_text: str) -> str:
    """移除围栏代码块之外的 HTML 注释，避免模板注释渲染为可见文本。"""
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    buf: list[str] = []

    def _flush_buf() -> None:
        if not buf:
            return
        chunk = "\n".join(buf)
        chunk = _HTML_COMMENT_RE.sub("", chunk)
        out_lines.append(chunk)
        buf.clear()

    for line in md_text.splitlines():
        m = _FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                _flush_buf()
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append(line)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
                out_lines.append(line)
                continue
        if in_fence:
            out_lines.append(line)
        else:
            buf.append(line)
    _flush_buf()
    return "\n".join(out_lines)


def _normalize_nested_list_indent(md_text: str) -> str:
    """在围栏代码块之外，将 4 空格嵌套列表缩进平滑折算为 2 空格以兼容 tab_length=2。"""
    lines = md_text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_list = False
    list_item_re = re.compile(r"^( +)((?:[-*+]|\d+\.)\s+.*)$")
    top_list_re = re.compile(r"^(?:[-*+]|\d+\.)\s+")

    for line in lines:
        m_fence = _FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                in_list = False
                out.append(line)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
                out.append(line)
                continue

        if in_fence:
            out.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            in_list = False
            out.append(line)
            continue

        if top_list_re.match(line):
            in_list = True
            out.append(line)
            continue

        m_sub = list_item_re.match(line)
        if in_list and m_sub:
            indent_len = len(m_sub.group(1))
            if indent_len >= 4 and indent_len % 4 == 0:
                new_indent = " " * (indent_len // 2)
                out.append(new_indent + m_sub.group(2))
                continue

        if not line.startswith(" "):
            in_list = False
        out.append(line)

    return "\n".join(out)


class _GranolaTreeprocessor(Treeprocessor):
    """在 Python-Markdown AST 阶段执行安全 URL 校验与 Granola 视觉样式增强。"""

    def __init__(self, md: markdown.Markdown, *, h2_title: str) -> None:
        super().__init__(md)
        self.h2_title = h2_title

    def run(self, root: ET.Element) -> ET.Element:
        is_theme = "会议主题" in self.h2_title
        is_confirm = "待确认" in self.h2_title
        first_theme_p_done = False

        # 1) 全树链接/图片协议安全过滤
        self._sanitize_links_and_images(root)

        # 2) 遍历并增强块级元素
        children = list(root)
        for idx, elem in enumerate(children):
            tag = elem.tag.lower()
            if tag == "p":
                if is_theme and not first_theme_p_done:
                    _append_class(elem, "theme-lead")
                    first_theme_p_done = True
                else:
                    _append_class(elem, "body-para")
            elif tag == "h3":
                _append_class(elem, "topic-title")
            elif tag == "blockquote":
                self._transform_blockquote(elem)
            elif tag == "table":
                wrapper = self._wrap_and_enhance_table(elem)
                root[idx] = wrapper
            elif tag == "ul":
                self._enhance_ul(elem, is_confirm=is_confirm)
            elif tag == "ol":
                self._enhance_ol(elem)

        return root

    def _sanitize_links_and_images(self, root: ET.Element) -> None:
        for elem in root.iter():
            tag = elem.tag.lower()
            # 清理任何潜在的事件处理器属性
            for attr_name in list(elem.attrib.keys()):
                if attr_name.lower().startswith("on"):
                    del elem.attrib[attr_name]

            if tag == "a":
                href = elem.get("href") or ""
                if not _is_safe_url(href, allow_mailto_and_anchor=True):
                    elem.attrib.pop("href", None)
                    elem.tag = "span"
                    _append_class(elem, "unsafe-link-stripped")
                else:
                    compact = _CTRL_AND_WS_RE.sub("", html.unescape(href)).lower()
                    if compact.startswith(("http://", "https://")):
                        elem.set("target", "_blank")
                        elem.set("rel", "noopener noreferrer")
            elif tag == "img":
                src = elem.get("src") or ""
                if not _is_safe_url(src, allow_mailto_and_anchor=False):
                    alt = elem.get("alt") or ""
                    elem.attrib.clear()
                    elem.tag = "span"
                    elem.text = alt

    def _transform_blockquote(self, elem: ET.Element) -> None:
        elem.tag = "div"
        _append_class(elem, "note-banner")
        # 若内部仅由多个 <p> 组成，展开成行内文本 + <br />，与视觉稿一致
        direct_children = list(elem)
        if direct_children and all(ch.tag.lower() == "p" for ch in direct_children):
            elem.clear()
            elem.set("class", "note-banner")
            for p_idx, p_el in enumerate(direct_children):
                if p_idx > 0:
                    br = ET.SubElement(elem, "br")
                    br.tail = p_el.text or ""
                else:
                    if p_el.text:
                        elem.text = (elem.text or "") + p_el.text
                for sub in list(p_el):
                    elem.append(sub)

    def _wrap_and_enhance_table(self, table: ET.Element) -> ET.Element:
        _append_class(table, "todo-table")

        headers: list[str] = []
        thead = table.find("thead")
        if thead is not None:
            first_tr = thead.find("tr")
            if first_tr is not None:
                headers = [_element_plain_text(th) for th in first_tr.findall("th")]

        owner_col = 2 if (len(headers) >= 3 and ("责任" in headers[2] or "负责" in headers[2] or len(headers) == 5)) else -1
        ref_col = 4 if (len(headers) >= 5 and ("依据" in headers[4] or "参考" in headers[4] or len(headers) == 5)) else -1

        tbody = table.find("tbody")
        if tbody is not None:
            for tr in tbody.findall("tr"):
                tds = tr.findall("td")
                for col_idx, td in enumerate(tds):
                    if col_idx == 0:
                        raw_lvl = _element_plain_text(td).upper()
                        if raw_lvl in _PRIO_LEVELS:
                            _append_class(td, "col-prio")
                            td.text = None
                            for ch in list(td):
                                td.remove(ch)
                            badge = ET.SubElement(td, "span")
                            badge.set("class", f"prio-badge prio-{raw_lvl.lower()}")
                            badge.text = raw_lvl
                            continue
                    if col_idx == owner_col:
                        _append_class(td, "col-owner")
                    elif col_idx == ref_col:
                        _append_class(td, "col-ref")

        wrap = ET.Element("div", {"class": "table-wrap"})
        wrap.append(table)
        return wrap

    def _enhance_ul(self, ul: ET.Element, *, is_confirm: bool) -> None:
        if is_confirm:
            _append_class(ul, "confirm-list")
            return

        _append_class(ul, "granola-tree")
        for li in list(ul):
            if li.tag.lower() != "li":
                continue
            nested_lists: list[ET.Element] = []
            inline_nodes: list[ET.Element] = []
            for ch in list(li):
                if ch.tag.lower() in ("ul", "ol"):
                    if ch.tag.lower() == "ul":
                        _append_class(ch, "tree-sub")
                    nested_lists.append(ch)
                else:
                    inline_nodes.append(ch)

            main_div = ET.Element("div", {"class": "tree-main"})
            if li.text:
                main_div.text = li.text.strip() if not inline_nodes else li.text
            for node in inline_nodes:
                if node.tag.lower() == "p":
                    # 展开松散列表中的单层 <p>
                    if node.text:
                        if len(main_div) == 0:
                            main_div.text = (main_div.text or "") + node.text
                        else:
                            main_div[-1].tail = (main_div[-1].tail or "") + node.text
                    for sub in list(node):
                        main_div.append(sub)
                else:
                    main_div.append(node)

            li.text = None
            for ch in list(li):
                li.remove(ch)
            li.append(main_div)
            for sub_list in nested_lists:
                li.append(sub_list)

    def _enhance_ol(self, ol: ET.Element) -> None:
        _append_class(ol, "step-list")
        start_val = 1
        raw_start = ol.get("start")
        if raw_start and raw_start.isdigit():
            start_val = int(raw_start)

        step_num = start_val
        for li in list(ol):
            if li.tag.lower() != "li":
                continue
            badge = ET.Element("span", {"class": "step-num"})
            badge.text = str(step_num)
            step_num += 1

            body_div = ET.Element("div", {"class": "step-body"})
            body_div.text = li.text
            existing_children = list(li)
            li.text = None
            for ch in existing_children:
                li.remove(ch)
                if ch.tag.lower() == "p" and len(existing_children) == 1:
                    if ch.text:
                        body_div.text = (body_div.text or "") + ch.text
                    for sub in list(ch):
                        body_div.append(sub)
                else:
                    body_div.append(ch)

            li.append(badge)
            li.append(body_div)


class _GranolaMarkdownExtension(Extension):
    """禁用原始 HTML 直出并接入 Granola 视觉与安全树处理器。"""

    def __init__(self, *, h2_title: str) -> None:
        super().__init__()
        self.h2_title = h2_title

    def extendMarkdown(self, md: markdown.Markdown) -> None:
        if "html_block" in md.preprocessors:
            md.preprocessors.deregister("html_block")
        if "html" in md.inlinePatterns:
            md.inlinePatterns.deregister("html")
        md.treeprocessors.register(
            _GranolaTreeprocessor(md, h2_title=self.h2_title),
            "granola_enhance",
            15,
        )


def _render_markdown_fragment(md_fragment: str, *, h2_title: str = "") -> str:
    cleaned = _strip_comments_outside_fences(md_fragment)
    normalized = _normalize_nested_list_indent(cleaned)
    if not normalized.strip():
        return ""
    md = markdown.Markdown(
        extensions=[
            "tables",
            "fenced_code",
            "sane_lists",
            _GranolaMarkdownExtension(h2_title=h2_title),
        ],
        tab_length=2,
    )
    return md.convert(normalized)


def _extract_fallback_meta_chips(meta: MeetingMeta | None) -> list[str]:
    if meta is None:
        return []
    chips: list[str] = []
    date_match = _DATE_RE.search(meta.created_at or "") or _DATE_RE.search(meta.meeting_id or "")
    if date_match:
        chips.append(date_match.group(1))
    if meta.duration_sec and meta.duration_sec > 0:
        chips.append(f"时长 {format_mmss(float(meta.duration_sec))}")
    return chips


def _parse_document_structure(
    markdown_text: str,
    meta: MeetingMeta | None = None,
) -> tuple[str, list[str], str, list[tuple[str, str]]]:
    """拆分标题、元信息胶囊、前置正文与 `## ` 章节列表（忽略围栏代码块内的 `## `）。"""
    lines = markdown_text.splitlines()
    title = "会议纪要"
    meta_items: list[str] = []

    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue
        if stripped.startswith("# ") and title == "会议纪要":
            candidate = stripped[2:].strip()
            if candidate:
                title = candidate
            idx += 1
            continue
        if stripped.startswith("> ") and not meta_items and idx <= 5:
            meta_raw = stripped[2:].strip()
            meta_items = [p.strip() for p in meta_raw.split("·") if p.strip()]
            idx += 1
            continue
        break

    if not meta_items:
        meta_items = _extract_fallback_meta_chips(meta)

    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    cur_h2: str | None = None
    cur_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines[idx:]:
        m_fence = _FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False

        if not in_fence and line.startswith("## "):
            if cur_h2 is not None:
                sections.append((cur_h2, cur_lines))
            cur_h2 = line[3:].strip()
            cur_lines = []
        else:
            if cur_h2 is None:
                preamble_lines.append(line)
            else:
                cur_lines.append(line)

    if cur_h2 is not None:
        sections.append((cur_h2, cur_lines))

    preamble_md = "\n".join(preamble_lines).strip()
    section_pairs = [(h2, "\n".join(body).strip()) for h2, body in sections]
    return title, meta_items, preamble_md, section_pairs


@lru_cache(maxsize=1)
def _load_favicon_data_uri() -> str:
    """读取内嵌网页图标并编码为 PNG Data URI（文件缺失时返回空串）。"""
    icon_path = Path(__file__).resolve().parent / "assets" / "favicon-64.png"
    if not icon_path.is_file():
        return ""
    b64 = base64.b64encode(icon_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_mark_frame_data_uri(
    frame_path: Path,
    *,
    max_width: int = 1280,
    quality: int = 80,
) -> str | None:
    """将单张打标帧等比缩放并压缩为 WebP Data URI。"""
    if not frame_path.is_file():
        return None
    try:
        with Image.open(frame_path) as raw_img:
            im = raw_img.convert("RGB")
            if max_width > 0 and im.width > max_width:
                ratio = max_width / float(im.width)
                new_h = max(1, int(round(im.height * ratio)))
                im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="WEBP", quality=int(quality), method=4)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/webp;base64,{b64}"
    except Exception as exc:
        print(f"[html] 警告：跳过无法编码的打标帧 {frame_path.name}（{exc}）", file=sys.stderr)
        return None


def _parse_offset_from_frame_name(filename: str) -> float:
    m = _FRAME_TS_RE.search(filename)
    if not m:
        return 0.0
    return float(int(m.group(1)) * 60 + int(m.group(2)))


def _collect_bundle_mark_frames(
    bundle: MeetingBundle,
    meta: MeetingMeta | None,
    *,
    max_mark_frames: int,
) -> list[tuple[Path, float, str]]:
    """从 meta.frames 与 frames/*_MARK.webp 收集人工重点打标帧，匹配备注并按时间升序返回。"""
    if max_mark_frames <= 0:
        return []

    marks = meta.marks if meta is not None else []

    def _find_caption(frame_name: str, offset_sec: float) -> str:
        for mk in marks:
            if mk.frame_file and Path(mk.frame_file).name == frame_name and mk.note.strip():
                return mk.note.strip()
        best_note = ""
        best_diff = 2.01
        for mk in marks:
            if not mk.note.strip():
                continue
            diff = abs(float(mk.offset_sec) - float(offset_sec))
            if diff < best_diff:
                best_diff = diff
                best_note = mk.note.strip()
        return best_note or "重点标记画面"

    collected: list[tuple[Path, float, str]] = []
    seen_paths: set[Path] = set()

    if meta is not None and meta.frames:
        for frame in meta.frames:
            is_mark = bool(frame.is_mark) or "_MARK" in Path(frame.file).name.upper()
            if not is_mark:
                continue
            fpath = bundle.resolve_frame_path(frame.file)
            if not fpath.is_file():
                continue
            resolved = fpath.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            caption = _find_caption(fpath.name, float(frame.offset_sec))
            collected.append((fpath, float(frame.offset_sec), caption))

    # 兜底扫描 frames/ 目录下未写入 meta.frames 的 *_MARK.webp
    if bundle.frames_dir.is_dir():
        for fpath in sorted(bundle.frames_dir.iterdir(), key=lambda p: p.name):
            if not fpath.is_file():
                continue
            if not fpath.name.upper().endswith("_MARK.WEBP"):
                continue
            resolved = fpath.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            offset_sec = _parse_offset_from_frame_name(fpath.name)
            caption = _find_caption(fpath.name, offset_sec)
            collected.append((fpath, offset_sec, caption))

    collected.sort(key=lambda item: (item[1], item[0].name))
    return collected[:max_mark_frames]


STANDALONE_CSS = """
:root {
  --bg: #F7F6F2;
  --sheet: #FFFFFF;
  --sheet-subtle: #FAF9F6;
  --ink: #1C1917;
  --ink-2: #44403C;
  --ink-muted: #78716C;
  --border: rgba(28, 25, 23, 0.09);
  --border-strong: rgba(28, 25, 23, 0.16);
  --accent: #15803D;
  --accent-soft: #ECFDF5;
  --code-bg: #F3F1EC;
  --code-ink: #292524;
  --tree-line: #E6E3DC;
  --note-bg: #FFFBEB;
  --note-border: #FDE68A;
  --note-ink: #92400E;
  --confirm-bg: #FFFDF7;
  --confirm-border: #F3E5B8;
  --shadow: 0 1px 2px rgba(28,25,23,0.04), 0 10px 30px rgba(28,25,23,0.045);
  --p0-bg: #FEF2F2; --p0-ink: #B91C1C; --p0-bd: #FECACA;
  --p1-bg: #FFFBEB; --p1-ink: #B45309; --p1-bd: #FDE68A;
  --p2-bg: #EFF6FF; --p2-ink: #1D4ED8; --p2-bd: #BFDBFE;
  --topbar-bg: rgba(247, 246, 242, 0.88);
}
[data-theme="dark"] {
  --bg: #0F1115;
  --sheet: #161920;
  --sheet-subtle: #1B1F28;
  --ink: #ECEEF2;
  --ink-2: #B6BCC8;
  --ink-muted: #7E8797;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);
  --accent: #34D399;
  --accent-soft: rgba(52, 211, 153, 0.12);
  --code-bg: #222733;
  --code-ink: #E2E8F0;
  --tree-line: #2A303E;
  --note-bg: rgba(245, 158, 11, 0.10);
  --note-border: rgba(245, 158, 11, 0.28);
  --note-ink: #FCD34D;
  --confirm-bg: rgba(245, 158, 11, 0.06);
  --confirm-border: rgba(245, 158, 11, 0.22);
  --shadow: 0 1px 3px rgba(0,0,0,0.28), 0 14px 36px rgba(0,0,0,0.34);
  --p0-bg: rgba(239,68,68,0.16); --p0-ink: #FCA5A5; --p0-bd: rgba(239,68,68,0.34);
  --p1-bg: rgba(245,158,11,0.16); --p1-ink: #FCD34D; --p1-bd: rgba(245,158,11,0.34);
  --p2-bg: rgba(59,130,246,0.16); --p2-ink: #93C5FD; --p2-bd: rgba(59,130,246,0.34);
  --topbar-bg: rgba(15, 17, 21, 0.88);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-size: 15px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
hr { border: none; border-top: 1px solid var(--border); margin: 22px 0; }
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  backdrop-filter: blur(12px);
  background: var(--topbar-bg);
  border-bottom: 1px solid var(--border);
}
.topbar-inner {
  max-width: 860px;
  margin: 0 auto;
  padding: 10px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink-2);
  letter-spacing: -0.01em;
}
.brand-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}
.brand-icon {
  width: 22px;
  height: 22px;
  display: block;
  flex-shrink: 0;
  object-fit: contain;
}
.nav-pills {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
}
.nav-pill {
  text-decoration: none;
  font-size: 12.5px;
  color: var(--ink-muted);
  padding: 4px 9px;
  border-radius: 6px;
  transition: background 0.15s, color 0.15s;
}
.nav-pill:hover { background: var(--code-bg); color: var(--ink); text-decoration: none; }
.actions { display: flex; align-items: center; gap: 6px; }
.btn {
  appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--sheet);
  color: var(--ink-2);
  font: inherit;
  font-size: 12.5px;
  font-weight: 500;
  padding: 5px 10px;
  border-radius: 7px;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s, color 0.15s;
}
.btn:hover { border-color: var(--accent); color: var(--ink); }
.btn.copied { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
.page-wrap { max-width: 860px; margin: 28px auto 56px; padding: 0 20px; }
.sheet {
  background: var(--sheet);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 44px 52px 48px;
}
.doc-header { padding-bottom: 24px; border-bottom: 1px solid var(--border); margin-bottom: 28px; }
.doc-title { margin: 0 0 14px; font-size: 27px; line-height: 1.3; font-weight: 700; letter-spacing: -0.02em; color: var(--ink); }
.meta-row { display: flex; flex-wrap: wrap; gap: 8px; }
.meta-chip {
  display: inline-flex; align-items: center;
  font-size: 13px; color: var(--ink-muted);
  background: var(--sheet-subtle); border: 1px solid var(--border);
  padding: 3px 10px; border-radius: 999px;
}
.doc-section { scroll-margin-top: 68px; margin-bottom: 34px; }
.doc-section:last-child { margin-bottom: 0; }
.sec-title-row { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }
.sec-title-row .sec-title { margin-bottom: 0; }
.sec-title { margin: 0 0 14px; font-size: 17px; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
.sec-badge { font-size: 12px; font-weight: 500; color: var(--ink-muted); background: var(--code-bg); padding: 2px 8px; border-radius: 999px; }
.theme-lead {
  margin: 0 0 12px; padding: 15px 18px;
  background: var(--sheet-subtle);
  border-left: 3px solid var(--accent);
  border-radius: 0 10px 10px 0;
  color: var(--ink-2); font-size: 14.5px;
}
.theme-lead:last-child { margin-bottom: 0; }
.body-para { margin: 0 0 12px; color: var(--ink-2); }
.body-para:last-child { margin-bottom: 0; }
.topic-title {
  margin: 22px 0 8px; font-size: 15px; font-weight: 650; color: var(--ink);
  display: flex; align-items: center; gap: 8px;
}
.topic-title::before { content: ""; width: 6px; height: 6px; border-radius: 2px; background: var(--accent); flex-shrink: 0; }
.granola-tree { list-style: none; margin: 0 0 6px; padding: 0; }
.granola-tree > li { position: relative; padding-left: 18px; margin: 8px 0; }
.granola-tree > li::before {
  content: ""; position: absolute; left: 4px; top: 10px;
  width: 5px; height: 5px; border-radius: 50%; background: var(--ink-muted);
}
.tree-main { font-weight: 500; color: var(--ink); }
.tree-sub { list-style: none; margin: 4px 0 8px 2px; padding: 2px 0 2px 14px; border-left: 1.5px solid var(--tree-line); }
.tree-sub > li { font-size: 14px; color: var(--ink-2); margin: 4px 0; line-height: 1.66; }
.tree-sub ul { list-style: disc; padding-left: 18px; margin: 4px 0; }
code {
  font-family: ui-monospace, SFMono-Regular, "Cascadia Code", Consolas, monospace;
  font-size: 0.87em; background: var(--code-bg); color: var(--code-ink);
  padding: 1.5px 5.5px; border-radius: 5px; border: 1px solid var(--border); word-break: break-word;
}
pre {
  margin: 12px 0; padding: 13px 16px;
  background: var(--code-bg); border: 1px solid var(--border);
  border-radius: 10px; overflow-x: auto; line-height: 1.55;
}
pre code {
  background: transparent; border: none; padding: 0;
  font-size: 13px; word-break: normal;
}
.note-banner {
  font-size: 13px; color: var(--note-ink);
  background: var(--note-bg); border: 1px solid var(--note-border);
  border-radius: 8px; padding: 8px 13px; margin-bottom: 12px;
}
.table-wrap { width: 100%; overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; margin-bottom: 12px; }
.table-wrap:last-child { margin-bottom: 0; }
.todo-table { width: 100%; border-collapse: collapse; font-size: 13.5px; line-height: 1.6; }
.todo-table th {
  text-align: left; font-weight: 600; font-size: 12.5px; color: var(--ink-muted);
  background: var(--sheet-subtle); padding: 10px 12px;
  border-bottom: 1px solid var(--border); white-space: nowrap;
}
.todo-table td { padding: 11px 12px; vertical-align: top; color: var(--ink-2); border-bottom: 1px solid var(--border); }
.todo-table tbody tr:last-child td { border-bottom: none; }
.todo-table tbody tr:hover { background: var(--sheet-subtle); }
.col-prio { width: 58px; white-space: nowrap; }
.col-owner { width: 92px; white-space: nowrap; font-weight: 500; color: var(--ink) !important; }
.col-ref { width: 140px; }
.col-ref code { white-space: nowrap; display: inline-block; margin: 1px 0; font-size: 12px; }
.prio-badge { display: inline-block; font-size: 11.5px; font-weight: 700; padding: 1px 7px; border-radius: 999px; border: 1px solid transparent; }
.prio-p0 { background: var(--p0-bg); color: var(--p0-ink); border-color: var(--p0-bd); }
.prio-p1 { background: var(--p1-bg); color: var(--p1-ink); border-color: var(--p1-bd); }
.prio-p2 { background: var(--p2-bg); color: var(--p2-ink); border-color: var(--p2-bd); }
.step-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.step-list > li {
  display: flex; align-items: flex-start; gap: 12px;
  padding: 11px 14px; background: var(--sheet-subtle);
  border: 1px solid var(--border); border-radius: 10px;
}
.step-num {
  width: 22px; height: 22px; border-radius: 50%;
  background: var(--accent-soft); color: var(--accent);
  font-size: 12px; font-weight: 700;
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 2px;
}
.step-body { color: var(--ink-2); font-size: 14.5px; min-width: 0; flex: 1; }
.step-body strong { color: var(--ink); }
.section-confirm { background: var(--confirm-bg); border: 1px solid var(--confirm-border); border-radius: 12px; padding: 18px 20px; }
.confirm-list { list-style: none; margin: 0; padding: 0; }
.confirm-list > li { position: relative; padding-left: 18px; margin: 8px 0; font-size: 14px; color: var(--ink-2); }
.confirm-list > li::before {
  content: "?"; position: absolute; left: 0; top: 2px;
  width: 14px; height: 14px; border-radius: 50%;
  background: var(--p1-bg); color: var(--p1-ink);
  font-size: 10px; font-weight: 700; display: inline-flex; align-items: center; justify-content: center;
}
.frames-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }
.frame-card {
  margin: 0; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  background: var(--sheet-subtle); cursor: zoom-in;
  transition: transform 0.15s, border-color 0.15s;
}
.frame-card:hover { transform: translateY(-2px); border-color: var(--accent); }
.frame-thumb-wrap { position: relative; aspect-ratio: 16 / 9; overflow: hidden; background: #111827; }
.frame-thumb-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
.frame-zoom-hint {
  position: absolute; right: 8px; bottom: 8px;
  font-size: 11px; color: #fff; background: rgba(15, 23, 42, 0.72);
  padding: 2px 8px; border-radius: 999px; opacity: 0; transition: opacity 0.15s;
}
.frame-card:hover .frame-zoom-hint { opacity: 1; }
.frame-card figcaption { padding: 9px 12px; display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--ink-2); }
.frame-ts {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 11.5px; color: var(--accent); background: var(--accent-soft);
  padding: 1px 6px; border-radius: 4px; flex-shrink: 0;
}
.frame-cap { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lightbox {
  position: fixed; inset: 0; z-index: 100;
  background: rgba(9, 11, 16, 0.88); backdrop-filter: blur(6px);
  display: none; flex-direction: column; align-items: center; justify-content: center;
  padding: 24px; cursor: zoom-out;
}
.lightbox.open { display: flex; }
.lightbox img { max-width: min(96vw, 1360px); max-height: 82vh; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.55); }
.lightbox-cap { margin-top: 12px; color: #E5E7EB; font-size: 13.5px; }
.doc-footer { text-align: center; margin-top: 22px; font-size: 12px; color: var(--ink-muted); }
@media (max-width: 680px) {
  .sheet { padding: 24px 18px 28px; border-radius: 12px; }
  .doc-title { font-size: 22px; }
  .nav-pills { display: none; }
}
@media print {
  .topbar, .frame-zoom-hint, .lightbox { display: none !important; }
  body { background: #fff; color: #000; }
  .page-wrap { margin: 0; padding: 0; max-width: none; }
  .sheet { box-shadow: none; border: none; padding: 0; }
}
"""


def render_minutes_markdown_to_html(
    markdown_text: str,
    *,
    meta: MeetingMeta | None = None,
    mark_frames: list[tuple[Path, float, str]] | None = None,
    mark_image_max_width: int = 1280,
    mark_image_quality: int = 80,
) -> tuple[str, int]:
    """将会议纪要 Markdown 与可选人工打标帧渲染为 Granola 风格自包含单页 HTML。

    返回 ``(html_text, embedded_mark_count)``。
    """
    raw_md = (markdown_text or "").strip()
    title, meta_items, preamble_md, section_pairs = _parse_document_structure(raw_md, meta=meta)

    nav_pills: list[str] = []
    sections_html: list[str] = []

    if preamble_md:
        pre_body = _render_markdown_fragment(preamble_md, h2_title="")
        if pre_body:
            sections_html.append(f'<section class="doc-section">{pre_body}</section>')

    for s_idx, (h2_title, body_md) in enumerate(section_pairs, start=1):
        sec_id = f"sec-{s_idx}"
        short_label = _CN_SECTION_PREFIX_RE.sub("", h2_title).strip() or h2_title
        nav_pills.append(f'<a class="nav-pill" href="#{sec_id}">{html.escape(short_label)}</a>')
        extra_cls = " section-confirm" if "待确认" in h2_title else ""
        body_html = _render_markdown_fragment(body_md, h2_title=h2_title)
        sections_html.append(
            f'<section id="{sec_id}" class="doc-section{extra_cls}">'
            f'<h2 class="sec-title">{html.escape(h2_title)}</h2>'
            f"{body_html}"
            "</section>"
        )

    # 底部重点画面快照（仅在存在有效打标帧时渲染）
    frame_cards: list[str] = []
    if mark_frames:
        for frame_path, offset_sec, caption in mark_frames:
            data_uri = _encode_mark_frame_data_uri(
                frame_path,
                max_width=mark_image_max_width,
                quality=mark_image_quality,
            )
            if not data_uri:
                continue
            ts = format_mmss(float(offset_sec))
            safe_cap = html.escape(caption.strip() or "重点标记画面", quote=True)
            safe_ts = html.escape(ts, quote=True)
            frame_cards.append(
                f'<figure class="frame-card" data-src="{data_uri}" data-cap="[{safe_ts}] {safe_cap}">'
                f'<div class="frame-thumb-wrap"><img src="{data_uri}" alt="{safe_cap}" loading="lazy" />'
                '<span class="frame-zoom-hint">点击放大</span></div>'
                f'<figcaption><span class="frame-ts">{safe_ts}</span>'
                f'<span class="frame-cap">{safe_cap}</span></figcaption>'
                "</figure>"
            )

    embedded_count = len(frame_cards)
    frames_section_html = ""
    if embedded_count > 0:
        nav_pills.append('<a class="nav-pill" href="#sec-frames">重点画面</a>')
        frames_section_html = (
            '<section id="sec-frames" class="doc-section">'
            '<div class="sec-title-row"><h2 class="sec-title">重点画面快照</h2>'
            f'<span class="sec-badge">{embedded_count} 张重点打标帧</span></div>'
            f'<div class="frames-grid">{"".join(frame_cards)}</div>'
            "</section>"
        )

    meta_row_html = ""
    if meta_items:
        chips = "".join(f'<span class="meta-chip">{html.escape(item)}</span>' for item in meta_items)
        meta_row_html = f'<div class="meta-row">{chips}</div>'

    raw_md_json = (
        json.dumps(raw_md, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    safe_title = html.escape(title)
    favicon_uri = _load_favicon_data_uri()
    favicon_link = (
        f'\n<link rel="icon" type="image/png" href="{favicon_uri}" />'
        if favicon_uri
        else ""
    )
    brand_mark = (
        f'<img class="brand-icon" src="{favicon_uri}" alt="" width="22" height="22" aria-hidden="true" />'
        if favicon_uri
        else '<span class="brand-dot" aria-hidden="true"></span>'
    )

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="robots" content="noindex, nofollow, noarchive" />
<title>{safe_title} · Meeting Notes</title>{favicon_link}
<style>{STANDALONE_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">{brand_mark}Meeting Notes</div>
      <nav class="nav-pills">{"".join(nav_pills)}</nav>
      <div class="actions">
        <button class="btn" id="btn-copy" type="button">复制 Markdown</button>
        <button class="btn" id="btn-print" type="button">打印 / PDF</button>
        <button class="btn" id="btn-theme" type="button">深色</button>
      </div>
    </div>
  </header>
  <main class="page-wrap">
    <article class="sheet">
      <div class="doc-header">
        <h1 class="doc-title">{safe_title}</h1>
        {meta_row_html}
      </div>
      {"".join(sections_html)}
      {frames_section_html}
    </article>
    <footer class="doc-footer">Generated by Meeting Assistant · 仅限持链接访问 · 禁止搜索引擎收录</footer>
  </main>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <img id="lightbox-img" alt="" />
    <div class="lightbox-cap" id="lightbox-cap"></div>
  </div>

  <script type="application/json" id="raw-markdown">{raw_md_json}</script>
  <script>
  (function() {{
    const root = document.documentElement;
    const btnTheme = document.getElementById("btn-theme");
    const saved = localStorage.getItem("ma_notes_theme");
    if (saved === "dark" || (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches)) {{
      root.setAttribute("data-theme", "dark");
      btnTheme.textContent = "浅色";
    }}
    btnTheme.addEventListener("click", () => {{
      const isDark = root.getAttribute("data-theme") === "dark";
      root.setAttribute("data-theme", isDark ? "light" : "dark");
      localStorage.setItem("ma_notes_theme", isDark ? "light" : "dark");
      btnTheme.textContent = isDark ? "深色" : "浅色";
    }});

    const btnCopy = document.getElementById("btn-copy");
    const rawMd = JSON.parse(document.getElementById("raw-markdown").textContent);
    btnCopy.addEventListener("click", async () => {{
      try {{
        await navigator.clipboard.writeText(rawMd);
      }} catch (_) {{
        const ta = document.createElement("textarea");
        ta.value = rawMd;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }}
      btnCopy.classList.add("copied");
      btnCopy.textContent = "✓ 已复制";
      setTimeout(() => {{
        btnCopy.classList.remove("copied");
        btnCopy.textContent = "复制 Markdown";
      }}, 1800);
    }});

    document.getElementById("btn-print").addEventListener("click", () => window.print());

    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightbox-img");
    const lbCap = document.getElementById("lightbox-cap");
    document.querySelectorAll(".frame-card").forEach(card => {{
      card.addEventListener("click", () => {{
        lbImg.src = card.dataset.src;
        lbCap.textContent = card.dataset.cap;
        lb.classList.add("open");
      }});
    }});
    lb.addEventListener("click", () => lb.classList.remove("open"));
    document.addEventListener("keydown", e => {{ if (e.key === "Escape") lb.classList.remove("open"); }});
  }})();
  </script>
</body>
</html>
"""
    return page_html, embedded_count


def render_bundle_html(
    bundle_dir: Path | str,
    config: AppConfig,
    *,
    include_mark_frames: bool | None = None,
) -> RenderHtmlResult:
    """读取会议数据包中的 minutes.md 与 meta.json，原子写出自包含 minutes.html。"""
    bundle = MeetingBundle(bundle_dir)
    minutes_path = bundle.root / "minutes.md"
    if not minutes_path.is_file():
        raise FileNotFoundError(
            f"未找到会议纪要文件 minutes.md，请先生成纪要后再渲染 HTML：{minutes_path}"
        )

    md_text = minutes_path.read_text(encoding="utf-8")
    try:
        meta: MeetingMeta | None = bundle.read_meta()
    except FileNotFoundError:
        meta = None

    effective_include_marks = (
        config.publish.include_mark_frames
        if include_mark_frames is None
        else bool(include_mark_frames)
    )
    mark_frames: list[tuple[Path, float, str]] = []
    if effective_include_marks and config.publish.max_mark_frames > 0:
        mark_frames = _collect_bundle_mark_frames(
            bundle,
            meta,
            max_mark_frames=config.publish.max_mark_frames,
        )

    title, _, _, _ = _parse_document_structure(md_text.strip(), meta=meta)
    html_text, embedded_count = render_minutes_markdown_to_html(
        md_text,
        meta=meta,
        mark_frames=mark_frames,
        mark_image_max_width=config.publish.mark_image_max_width,
        mark_image_quality=config.publish.mark_image_quality,
    )

    html_path = bundle.root / "minutes.html"
    _atomic_write_text(html_path, html_text)
    bytes_size = len(html_text.encode("utf-8"))

    return RenderHtmlResult(
        html_path=html_path,
        title=title,
        bytes_size=bytes_size,
        mark_frames_embedded=embedded_count,
    )
