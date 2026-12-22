"""无 Orca 本地会议纪要生成模块（基于 timeline.md + 关键帧直出 minutes.md）。"""

from __future__ import annotations

from pathlib import Path
import sys

from meeting_assistant.bundle import MeetingBundle, MeetingMeta, _atomic_write_text
from meeting_assistant.config import (
    AppConfig,
    get_llm_api_key,
    redact_secret,
    resolve_minutes_base_url,
    resolve_minutes_model,
    resolve_minutes_protocol,
    resolve_minutes_thinking_level,
)
from meeting_assistant.llm_client import call_llm_markdown
from meeting_assistant.publisher import publish_bundle
from meeting_assistant.timeline_merger import format_mmss
from meeting_assistant.transcriber import select_frames_for_chunk

DEFAULT_MINUTES_TEMPLATE = """# {{直观短标题，直接概括会议核心，不加“会议纪要”冗余后缀}}

> {{YYYY-MM-DD}} · {{时长}} · 参会：{{姓名列表}}

## 一、会议主题
{{1~2 句背景定调，说明本次会议的核心目标与背景，不与下方关键结论重复}}

## 二、关键结论

### {{议题一}}
- {{主干结论短句（正文不挂时间戳）}}
  - {{关键技术细节 / 方案取舍依据}}
  - {{边界条件 / 影响范围}}

### {{议题二}}
- {{主干结论短句（正文不挂时间戳）}}
  - {{关键技术细节 / 方案取舍依据}}

## 三、待办任务清单
<!-- 若存在统一截止日期，可在表头上方补充一行：统一截止日期：{{YYYY-MM-DD}} -->

| 优先级 | 待办 | 责任人 | 产出物/验收方式 | 会议依据 |
| --- | --- | --- | --- | --- |
| P0 | {{具体任务描述}} | {{责任人 / 待确认}} | {{可验收产出物或验证方式}} | {{对应会议讨论依据}} |

## 四、建议实施顺序
1. {{步骤一：先决准备或基础改造}}
2. {{步骤二：核心功能或接口落地}}
3. {{步骤三：联调测试与验收交付}}

## 五、待确认
<!-- 仅列 1~3 项真实未决疑点，每项附 1 个定位时间点（如 [12:30]）；若无真实疑点则省略整节 -->
- {{待确认事项描述}}（定位 `[MM:SS]`）
"""

MINUTES_SYSTEM_PROMPT = (
    "你是一位严谨、克制的技术会议纪要撰写专家。请根据提供的会议完整时间轴（timeline.md）、"
    "可选术语表及关键帧截图，严格按照指定模板输出结构清晰、信息高密度的中文 Markdown 会议纪要。\n\n"
    "【写作约束】\n"
    "1. 去套话与去空泛铺垫：删除“本次会议围绕……进行了深入讨论”“大家一致认为”“总体来看”等套话，直奔事实、结论与决策。\n"
    "2. 关键结论采用极简树状短句（Granola 风格）：一级条目写定性结论或决策，二级缩进条目列出具体技术细节、取舍依据或边界条件。\n"
    "3. 保留精确事实：完整准确地保留会议中出现的类名、方法名、接口路径、表名、字段名、配置项、分支名、版本号、具体数字与时间节点，不得模糊改写。\n"
    "4. 零编造原则：未在会议中明确的负责人、截止时间、数据指标或方案选项，一律标注“待确认”并汇总至“五、待确认”，严禁凭空猜测或补全。\n"
    "5. 音画互校：若随附关键帧截图，优先以画面上的精确代码标识符、架构图文字或表格数据校准转写文本中的同音偏差。\n"
    "6. 纯净输出：直接输出完整 Markdown 正文，不要附加开场白、结束语或外层 ```markdown 代码块围栏。"
)


def _read_optional_text(path: Path) -> str:
    if path and path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return ""


def _build_minutes_user_prompt(
    *,
    meta: MeetingMeta,
    timeline_md: str,
    glossary_text: str,
    template_text: str,
    frame_captions: list[str],
) -> str:
    glossary_block = glossary_text if glossary_text else "（无额外术语表）"
    frames_block = "\n".join(f"- {cap}" for cap in frame_captions) if frame_captions else "（未附带关键帧截图）"
    return (
        "【会议基础信息】\n"
        f"- 会议目录 ID：{meta.meeting_id}\n"
        f"- 会议标题：{meta.title or '未命名会议'}\n"
        f"- 创建时间：{meta.created_at}\n"
        f"- 会议时长：{format_mmss(meta.duration_sec)}（{meta.duration_sec:.1f}s）\n\n"
        f"【参考术语表】\n{glossary_block}\n\n"
        f"【输出模板（请严格沿用该五节骨架）】\n{template_text}\n\n"
        f"【随附关键帧清单】\n{frames_block}\n\n"
        f"【完整会议时间轴（timeline.md）】\n{timeline_md}"
    )


def generate_minutes(
    bundle_dir: Path | str,
    config: AppConfig,
    *,
    force: bool = False,
    auto_publish: bool | None = None,
) -> Path:
    """在本地直接调用配置好的大模型读取 timeline.md 与关键帧生成 minutes.md。"""
    bundle = MeetingBundle(bundle_dir)
    minutes_path = bundle.root / "minutes.md"

    if not bundle.timeline_path.is_file():
        raise FileNotFoundError(
            f"未找到会议时间轴文件 timeline.md，请先执行转写后再生成纪要：{bundle.timeline_path}"
        )

    if not force and minutes_path.is_file() and minutes_path.read_text(encoding="utf-8").strip():
        print(f"[minutes] 会议纪要已存在，直接复用：{minutes_path}")
        existing_status = bundle.read_status()
        if existing_status is None or existing_status.stage != "done":
            bundle.write_status("done", error=None)
        return minutes_path

    bundle.write_status("generating_minutes", error=None)

    api_key = ""
    try:
        try:
            meta = bundle.read_meta()
        except FileNotFoundError:
            meta = MeetingMeta(meeting_id=bundle.root.name)

        timeline_md = bundle.timeline_path.read_text(encoding="utf-8").strip()
        glossary_text = _read_optional_text(config.paths.glossary_path)
        template_text = _read_optional_text(config.paths.template_path) or DEFAULT_MINUTES_TEMPLATE

        frame_items: list[tuple[str, Path]] = []
        frame_captions: list[str] = []
        if config.minutes.include_keyframes and config.minutes.max_keyframes > 0 and meta.frames:
            selected = select_frames_for_chunk(
                meta.frames,
                0.0,
                max(float(meta.duration_sec), 1e9),
                max_frames=config.minutes.max_keyframes,
            )
            for idx, frame in enumerate(selected, start=1):
                fpath = bundle.resolve_frame_path(frame.file)
                if not fpath.is_file():
                    continue
                mark_tag = " [人工重点标记]" if frame.is_mark else ""
                caption = (
                    f"[关键帧 #{idx} | 文件名: {Path(frame.file).name} "
                    f"| 时间: {format_mmss(frame.offset_sec)}{mark_tag}]"
                )
                frame_items.append((caption, fpath))
                frame_captions.append(caption)

        protocol = resolve_minutes_protocol(config)
        base_url = resolve_minutes_base_url(config)
        model = resolve_minutes_model(config)
        thinking_level = resolve_minutes_thinking_level(config)
        api_key = get_llm_api_key(purpose="minutes")

        user_prompt = _build_minutes_user_prompt(
            meta=meta,
            timeline_md=timeline_md,
            glossary_text=glossary_text,
            template_text=template_text,
            frame_captions=frame_captions,
        )

        print(
            f"[minutes] 开始本地生成会议纪要（协议={protocol}，模型={model}，"
            f"关键帧={len(frame_items)} 张）：{bundle.root.name}..."
        )
        markdown = call_llm_markdown(
            protocol=protocol,
            api_key=api_key,
            base_url=base_url,
            model_name=model,
            thinking_level=thinking_level,
            system_prompt=MINUTES_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            frame_items=frame_items,
            global_api_concurrency=config.transcribe.global_max_api_concurrency,
        )

        final_content = markdown.rstrip() + "\n"
        _atomic_write_text(minutes_path, final_content)
        minutes_bytes = len(final_content.encode("utf-8"))

        bundle.write_status(
            "done",
            error=None,
            stats={
                "minutes_file": "minutes.md",
                "minutes_bytes": minutes_bytes,
                "minutes_model": model,
                "minutes_protocol": protocol,
                "minutes_source": "local_llm",
            },
        )
        print(f"[minutes] 会议纪要生成完成（{minutes_bytes} 字节）：{minutes_path}")
    except Exception as exc:
        safe_err = redact_secret(str(exc), api_key or None)
        bundle.write_status("failed", error=safe_err)
        raise

    should_publish = config.publish.auto_publish if auto_publish is None else bool(auto_publish)
    if should_publish:
        try:
            pub_res = publish_bundle(bundle.root, config)
            if pub_res.share_url:
                print(f"[publish] 已自动发布在线纪要：{pub_res.share_url}")
            else:
                print(f"[publish] 已自动生成本地单页 HTML：{pub_res.html_path}")
        except Exception as pub_exc:
            safe_pub_err = redact_secret(str(pub_exc))
            print(
                f"[publish] 警告：自动发布会议纪要 HTML 失败（本地 minutes.md 与 done 状态不受影响）：{safe_pub_err}",
                file=sys.stderr,
            )

    return minutes_path
