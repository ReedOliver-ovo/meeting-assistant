"""meeting-assistant 命令行入口。"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from meeting_assistant.bundle import claim_next_pending_bundle, scan_pending_bundles
from meeting_assistant.config import AppConfig, load_config
from meeting_assistant.html_renderer import render_bundle_html
from meeting_assistant.minutes_generator import generate_minutes
from meeting_assistant.publisher import publish_bundle, unpublish_bundle
from meeting_assistant.timeline_merger import format_mmss
from meeting_assistant.transcriber import transcribe_bundle
from meeting_assistant.video_importer import import_video


def _configure_stdio() -> None:
    """在 Windows 控制台下尽量启用 UTF-8 输出，避免中文打印异常。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def trigger_orca_bot(config: AppConfig) -> int:
    """触发已配置的 Orca Automation；若未配置 automation_id 则安全跳过并返回 0。"""
    automation_id = config.orca.automation_id.strip()
    if not automation_id:
        print("[trigger-bot] 未配置 orca.automation_id，跳过触发 Orca Automation。")
        return 0

    orca_cli = config.paths.orca_cli_path
    if not orca_cli.is_file():
        print(f"[trigger-bot] 未找到 Orca CLI：{orca_cli}", file=sys.stderr)
        return 1

    cmd = [str(orca_cli), "automations", "run", automation_id]
    print(f"[trigger-bot] 正在触发 Orca Automation：{automation_id} ...")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.returncode != 0:
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        return proc.returncode
    return 0


def _cmd_import_video(args: argparse.Namespace, config: AppConfig) -> int:
    bundle = import_video(
        args.video_path,
        config,
        title=args.title or "",
        force=bool(args.force),
    )
    if args.transcribe:
        transcribe_bundle(bundle.root, config, force=bool(args.force))
    if args.minutes:
        out_path = generate_minutes(bundle.root, config, force=bool(args.force))
        print(f"[minutes] 已输出会议纪要：{out_path}")
    if args.trigger_bot:
        return trigger_orca_bot(config)
    return 0


def _cmd_transcribe(args: argparse.Namespace, config: AppConfig) -> int:
    transcribe_bundle(args.bundle_dir, config, force=bool(args.force))
    if args.minutes:
        out_path = generate_minutes(args.bundle_dir, config, force=bool(args.force))
        print(f"[minutes] 已输出会议纪要：{out_path}")
    if args.trigger_bot:
        return trigger_orca_bot(config)
    return 0


def _cmd_minutes(args: argparse.Namespace, config: AppConfig) -> int:
    explicit_publish = bool(getattr(args, "publish", False))
    out_path = generate_minutes(
        args.bundle_dir,
        config,
        force=bool(args.force),
        auto_publish=False if explicit_publish else None,
    )
    print(f"[minutes] 已输出会议纪要：{out_path}")
    if explicit_publish:
        res = publish_bundle(args.bundle_dir, config)
        if res.share_url:
            print(f"[publish] 在线分享链接：{res.share_url}")
        else:
            print(f"[publish] 已生成本地单页 HTML：{res.html_path}")
    return 0


def _cmd_render_html(args: argparse.Namespace, config: AppConfig) -> int:
    include_marks = False if bool(args.no_images) else None
    res = render_bundle_html(args.bundle_dir, config, include_mark_frames=include_marks)
    print(
        f"[render-html] 已生成单页 HTML（{res.bytes_size} 字节，"
        f"内联打标帧 {res.mark_frames_embedded} 张）：{res.html_path}"
    )
    return 0


def _cmd_publish(args: argparse.Namespace, config: AppConfig) -> int:
    include_marks = False if bool(args.no_images) else None
    res = publish_bundle(
        args.bundle_dir,
        config,
        include_mark_frames=include_marks,
        new_id=bool(args.new_id),
    )
    if args.json:
        payload = {
            "bundle_dir": str(res.bundle_dir),
            "html_path": str(res.html_path),
            "share_id": res.share_id,
            "share_url": res.share_url,
            "reused_id": res.reused_id,
            "mark_frames_embedded": res.mark_frames_embedded,
            "provider": res.provider,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    print(f"[publish] 本地单页 HTML：{res.html_path}")
    if res.share_url:
        reuse_note = "（已复用原链接并原地刷新）" if res.reused_id else "（新生成链接）"
        print(f"[publish] 在线分享链接：{res.share_url} {reuse_note}")
    else:
        print("[publish] 当前发布模式为 local_only，仅完成本地 HTML 渲染。")
    return 0


def _cmd_unpublish(args: argparse.Namespace, config: AppConfig) -> int:
    removed_id = unpublish_bundle(args.bundle_dir, config)
    if removed_id is None:
        print("[unpublish] 该会议数据包尚无已发布的在线分享链接，无需撤回。")
        return 0
    print(f"[unpublish] 已撤回远端分享页面（share_id={removed_id}）。")
    return 0


def _cmd_precheck(args: argparse.Namespace, config: AppConfig) -> int:
    pending = scan_pending_bundles(config.paths.records_root)
    if not pending:
        return 1
    for bundle in pending:
        print(str(bundle.root))
    return 0


def _cmd_claim_next(args: argparse.Namespace, config: AppConfig) -> int:
    bundle = claim_next_pending_bundle(config.paths.records_root)
    if args.json:
        if bundle is None:
            print("null")
            return 0
        meeting_id = bundle.root.name
        try:
            meeting_id = bundle.read_meta().meeting_id
        except Exception:
            pass
        payload = {
            "bundle_dir": str(bundle.root),
            "meeting_id": meeting_id,
            "stage": "generating_minutes",
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    if bundle is None:
        return 1
    print(str(bundle.root))
    return 0


def _cmd_list_pending(args: argparse.Namespace, config: AppConfig) -> int:
    pending = scan_pending_bundles(config.paths.records_root)
    rows: list[dict[str, Any]] = []
    for bundle in pending:
        status = bundle.read_status()
        meta_dict: dict[str, Any] = {}
        try:
            meta = bundle.read_meta()
            meta_dict = {
                "meeting_id": meta.meeting_id,
                "title": meta.title,
                "duration_sec": meta.duration_sec,
                "source_type": meta.source_type,
                "audio_mode": meta.audio_mode,
                "frame_count": len(meta.frames),
                "created_at": meta.created_at,
            }
        except Exception:
            meta_dict = {"meeting_id": bundle.root.name}

        rows.append(
            {
                "bundle_dir": str(bundle.root),
                "stage": status.stage if status else "",
                "updated_at": status.updated_at if status else "",
                "stats": status.stats if status else {},
                "meta": meta_dict,
            }
        )

    output_format = "json" if args.json else args.format
    if output_format == "json":
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    if not rows:
        print("当前没有处于 ready_for_minutes 状态的待生成纪要数据包。")
        return 0

    print(f"{'会议目录':<32} {'时长':<8} {'帧数':<6} {'更新时间':<26} {'路径'}")
    print("-" * 110)
    for row in rows:
        meta_info = row["meta"]
        dur_str = format_mmss(float(meta_info.get("duration_sec", 0.0)))
        frame_cnt = str(meta_info.get("frame_count", "-"))
        print(
            f"{meta_info.get('meeting_id', '-'):<32} "
            f"{dur_str:<8} "
            f"{frame_cnt:<6} "
            f"{row.get('updated_at', '-'):<26} "
            f"{row['bundle_dir']}"
        )
    return 0


def _cmd_trigger_bot(args: argparse.Namespace, config: AppConfig) -> int:
    return trigger_orca_bot(config)


def _cmd_deferred_module(
    module_name: str,
    entry_func: str,
    label: str,
    args: argparse.Namespace,
    config: AppConfig,
) -> int:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        print(
            f"[{label}] 模块 `{module_name}` 尚未接入，将在实时采集与托盘阶段提供。",
            file=sys.stderr,
        )
        return 2

    func = getattr(mod, entry_func, None)
    if not callable(func):
        print(
            f"[{label}] 模块 `{module_name}` 缺少入口函数 `{entry_func}`。",
            file=sys.stderr,
        )
        return 2
    return int(func(args, config) or 0)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=None,
        help="指定 config.toml 配置文件路径（默认自动查找项目根目录下的 config.toml）",
    )

    parser = argparse.ArgumentParser(
        prog="meeting-assistant",
        description="会议纪要系统 CLI：历史视频导入、Gemini 多模态切片转写与 Orca Automation 联动",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # import-video
    p_imp = subparsers.add_parser(
        "import-video",
        parents=[common],
        help="导入历史 MP4 会议视频，提取压缩音轨并分块去重抽帧",
    )
    p_imp.add_argument("video_path", type=Path, help="源 MP4 视频路径")
    p_imp.add_argument("--title", default="", help="可选会议标题（附加到目录名后）")
    p_imp.add_argument("--transcribe", action="store_true", help="导入后立即执行多模态切片转写")
    p_imp.add_argument("--minutes", action="store_true", help="转写完成后立即在本地生成 minutes.md 会议纪要")
    p_imp.add_argument("--trigger-bot", action="store_true", help="完成后触发 Orca Automation")
    p_imp.add_argument("--force", action="store_true", help="强制重新抽帧/重跑转写/重生成纪要，忽略已有缓存")
    p_imp.set_defaults(handler=_cmd_import_video)

    # transcribe
    p_tr = subparsers.add_parser(
        "transcribe",
        parents=[common],
        help="对已有会议数据包执行多模态切片转写与时间轴归并",
    )
    p_tr.add_argument("bundle_dir", type=Path, help="会议数据包目录路径")
    p_tr.add_argument("--force", action="store_true", help="忽略已有切片缓存，强制重跑转写")
    p_tr.add_argument("--minutes", action="store_true", help="转写完成后立即在本地生成 minutes.md 会议纪要")
    p_tr.add_argument("--trigger-bot", action="store_true", help="转写完成后触发 Orca Automation")
    p_tr.set_defaults(handler=_cmd_transcribe)

    # minutes
    p_min = subparsers.add_parser(
        "minutes",
        parents=[common],
        help="读取会议数据包中的 timeline.md 与关键帧，在本地直接生成 minutes.md 会议纪要",
    )
    p_min.add_argument("bundle_dir", type=Path, help="会议数据包目录路径")
    p_min.add_argument("--force", action="store_true", help="忽略已有 minutes.md，强制重新生成")
    p_min.add_argument("--publish", action="store_true", help="生成纪要后立即渲染并发布单页 HTML")
    p_min.set_defaults(handler=_cmd_minutes)

    # render-html
    p_html = subparsers.add_parser(
        "render-html",
        parents=[common],
        help="将会议数据包中的 minutes.md 渲染为 Granola 风格自包含单页 minutes.html",
    )
    p_html.add_argument("bundle_dir", type=Path, help="会议数据包目录路径")
    p_html.add_argument("--no-images", action="store_true", help="不内联人工打标帧截图，仅输出纯文本排版")
    p_html.set_defaults(handler=_cmd_render_html)

    # publish
    p_pub = subparsers.add_parser(
        "publish",
        parents=[common],
        help="渲染 minutes.html 并按 [publish] 配置发布（支持 SSH/SCP 原子上线或 local_only）",
    )
    p_pub.add_argument("bundle_dir", type=Path, help="会议数据包目录路径")
    p_pub.add_argument("--no-images", action="store_true", help="不内联人工打标帧截图")
    p_pub.add_argument("--new-id", action="store_true", help="忽略已有 share_id，强制生成新的随机分享链接")
    p_pub.add_argument("--json", action="store_true", help="以 JSON 格式输出发布结果")
    p_pub.set_defaults(handler=_cmd_publish)

    # unpublish
    p_unpub = subparsers.add_parser(
        "unpublish",
        parents=[common],
        help="从远端服务器撤回已发布的会议纪要 HTML 并清理本地分享状态",
    )
    p_unpub.add_argument("bundle_dir", type=Path, help="会议数据包目录路径")
    p_unpub.set_defaults(handler=_cmd_unpublish)

    # precheck
    p_pre = subparsers.add_parser(
        "precheck",
        parents=[common],
        help="检查是否存在 ready_for_minutes 数据包（有则输出路径并退出 0，无则静默退出 1）",
    )
    p_pre.set_defaults(handler=_cmd_precheck)

    # claim-next
    p_claim = subparsers.add_parser(
        "claim-next",
        parents=[common],
        help="原子认领最早一个 ready_for_minutes 数据包并置为 generating_minutes",
    )
    p_claim.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出认领结果（无待处理时输出 null 并退出 0）",
    )
    p_claim.set_defaults(handler=_cmd_claim_next)

    # list-pending
    p_lp = subparsers.add_parser(
        "list-pending",
        parents=[common],
        help="列出所有处于 ready_for_minutes 状态的待处理会议数据包",
    )
    p_lp.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="输出格式（默认 table）",
    )
    p_lp.add_argument("--json", action="store_true", help="等同于 --format json")
    p_lp.set_defaults(handler=_cmd_list_pending)

    # trigger-bot
    p_tb = subparsers.add_parser(
        "trigger-bot",
        parents=[common],
        help="调用 Orca CLI 触发已配置的纪要生成 Automation",
    )
    p_tb.set_defaults(handler=_cmd_trigger_bot)

    # record
    p_rec = subparsers.add_parser(
        "record",
        parents=[common],
        help="实时 WASAPI 双轨录音与窗口关键帧录制",
    )
    p_rec.add_argument("--title", default="", help="可选会议标题（附加到数据包目录名后）")
    p_rec.add_argument(
        "--duration",
        type=float,
        default=None,
        help="可选定时录制秒数（到达后自动停录；不指定则进入控制台交互模式）",
    )
    p_rec.add_argument(
        "--audio-mode",
        choices=("dual_track", "remote_only"),
        default=None,
        help="覆盖配置中的音频录制模式（dual_track 或 remote_only）",
    )
    p_rec.add_argument(
        "--no-transcribe",
        action="store_true",
        help="停录后跳过多模态转写，仅保存原始数据包",
    )
    p_rec.add_argument(
        "--no-minutes",
        action="store_true",
        help="停录转写后跳过本地会议纪要生成",
    )
    p_rec.add_argument(
        "--no-trigger",
        action="store_true",
        help="停录转写后跳过 Orca Automation 触发",
    )
    p_rec.set_defaults(
        handler=lambda a, c: _cmd_deferred_module(
            "meeting_assistant.recorder", "run_cli", "record", a, c
        )
    )

    # tray
    p_tray = subparsers.add_parser(
        "tray",
        parents=[common],
        help="启动 Windows 系统托盘常驻助手与全局热键",
    )
    p_tray.add_argument(
        "--self-test",
        action="store_true",
        help="自检模式：启动托盘、注册热键并渲染浮窗短暂展示后干净退出返回 0",
    )
    p_tray.add_argument(
        "--self-test-sec",
        type=float,
        default=1.0,
        help="自检模式停留秒数（默认 1.0 秒）",
    )
    p_tray.set_defaults(
        handler=lambda a, c: _cmd_deferred_module(
            "meeting_assistant.tray", "run_cli", "tray", a, c
        )
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    return int(args.handler(args, config))


if __name__ == "__main__":
    raise SystemExit(main())
