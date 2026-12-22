"""会议数据包目录契约与状态管理（meta.json / status.json）。"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Literal

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover
    import fcntl

from pydantic import BaseModel, Field

SourceType = Literal["live", "imported_video"]
AudioMode = Literal["dual_track", "single_mixed", "remote_only"]
BundleStage = Literal[
    "recording",
    "imported",
    "transcribing",
    "ready_for_minutes",
    "generating_minutes",
    "done",
    "failed",
]

_INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RUN = re.compile(r"\s+")


def now_iso() -> str:
    """返回带本地时区的 ISO8601 时间字符串。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sanitize_title_suffix(title: str, max_len: int = 60) -> str:
    """清洗会议标题作为 Windows 目录名后缀。"""
    cleaned = _INVALID_FS_CHARS.sub("_", title.strip())
    cleaned = _WHITESPACE_RUN.sub("_", cleaned).strip("._ ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._ ")
    return cleaned


def _atomic_write_text(target: Path, content: str) -> None:
    """同目录临时文件 + os.replace 原子写入 UTF-8 文本。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class AudioFiles(BaseModel):
    remote: str | None = None
    mic: str | None = None
    mix: str | None = None


class MarkEntry(BaseModel):
    offset_sec: float
    note: str = ""
    frame_file: str = ""


class FrameEntry(BaseModel):
    offset_sec: float
    file: str
    is_mark: bool = False
    diff_score: float = 0.0


class MeetingMeta(BaseModel):
    meeting_id: str
    title: str = ""
    created_at: str = Field(default_factory=now_iso)
    duration_sec: float = 0.0
    source_type: SourceType = "imported_video"
    source_path: str = ""
    audio_mode: AudioMode = "single_mixed"
    audio_files: AudioFiles = Field(default_factory=AudioFiles)
    chunk_duration_sec: float | None = None
    chunk_overlap_sec: float | None = None
    marks: list[MarkEntry] = Field(default_factory=list)
    frames: list[FrameEntry] = Field(default_factory=list)


class BundleStatus(BaseModel):
    stage: BundleStage
    updated_at: str = Field(default_factory=now_iso)
    error: str | None = None
    stats: dict[str, Any] = Field(default_factory=dict)


class MeetingBundle:
    """管理单场会议的数据包目录结构与元数据/状态读写。"""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def chunks_dir(self) -> Path:
        return self.root / "chunks"

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    @property
    def status_path(self) -> Path:
        return self.root / "status.json"

    @property
    def timeline_path(self) -> Path:
        return self.root / "timeline.md"

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    def resolve_frame_path(self, file_ref: str) -> Path:
        """同时兼容纯文件名（f_0001.webp）和带 frames/ 前缀的相对路径。"""
        rel = Path(file_ref)
        if rel.is_absolute():
            return rel
        if len(rel.parts) > 1 and rel.parts[0] == "frames":
            return self.root / rel
        return self.frames_dir / rel.name

    def resolve_audio_path(self, file_ref: str | None) -> Path | None:
        if not file_ref:
            return None
        rel = Path(file_ref)
        return rel if rel.is_absolute() else (self.root / rel)

    def write_meta(self, meta: MeetingMeta) -> Path:
        self.ensure_dirs()
        _atomic_write_text(
            self.meta_path,
            meta.model_dump_json(indent=2),
        )
        return self.meta_path

    def read_meta(self) -> MeetingMeta:
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"未找到会议元数据文件：{self.meta_path}")
        return MeetingMeta.model_validate_json(self.meta_path.read_text(encoding="utf-8"))

    def write_status(
        self,
        stage: BundleStage,
        error: str | None = None,
        stats: dict[str, Any] | None = None,
    ) -> BundleStatus:
        self.ensure_dirs()
        existing = self.read_status()
        merged_stats: dict[str, Any] = {}
        if existing is not None and existing.stats:
            merged_stats.update(existing.stats)
        if stats:
            merged_stats.update(stats)

        status = BundleStatus(
            stage=stage,
            updated_at=now_iso(),
            error=error,
            stats=merged_stats,
        )
        _atomic_write_text(
            self.status_path,
            status.model_dump_json(indent=2),
        )
        return status

    def read_status(self) -> BundleStatus | None:
        if not self.status_path.is_file():
            return None
        return BundleStatus.model_validate_json(self.status_path.read_text(encoding="utf-8"))

    def write_timeline(self, markdown: str) -> Path:
        self.ensure_dirs()
        _atomic_write_text(self.timeline_path, markdown)
        return self.timeline_path


def scan_pending_bundles(records_root: Path | str) -> list[MeetingBundle]:
    """扫描 records_root 下所有 stage == 'ready_for_minutes' 的会议数据包。"""
    root = Path(records_root)
    if not root.is_dir():
        return []

    pending: list[MeetingBundle] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            continue
        bundle = MeetingBundle(child)
        try:
            status = bundle.read_status()
        except Exception:
            continue
        if status is not None and status.stage == "ready_for_minutes":
            pending.append(bundle)
    return pending


_CLAIM_THREAD_LOCK = threading.Lock()


@contextmanager
def _acquire_claim_file_lock(lock_path: Path, timeout_sec: float = 5.0) -> Iterator[None]:
    """跨线程且跨进程互斥的文件锁（Windows 使用 msvcrt.locking + 短重试）。"""
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    acquired_thread = _CLAIM_THREAD_LOCK.acquire(timeout=max(0.1, float(timeout_sec)))
    if not acquired_thread:
        raise TimeoutError(f"获取原子认领线程锁超时（>{timeout_sec:.1f}s）：{lock_path}")

    fd: int | None = None
    locked = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\x00")
        while True:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"获取原子认领文件锁超时（>{timeout_sec:.1f}s）：{lock_path}")
                time.sleep(0.02)
        yield
    finally:
        if fd is not None:
            if locked:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:  # pragma: no cover
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        _CLAIM_THREAD_LOCK.release()


def claim_next_pending_bundle(
    records_root: Path | str,
    *,
    timeout_sec: float = 5.0,
) -> MeetingBundle | None:
    """持文件锁原子认领最早一个 ready_for_minutes 数据包并置为 generating_minutes。"""
    root = Path(records_root)
    if not root.is_dir():
        return None

    lock_path = root / ".claim.lock"
    with _acquire_claim_file_lock(lock_path, timeout_sec=timeout_sec):
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
                continue
            bundle = MeetingBundle(child)
            try:
                status = bundle.read_status()
            except Exception:
                continue
            if status is not None and status.stage == "ready_for_minutes":
                bundle.write_status("generating_minutes", error=None)
                return bundle
    return None
