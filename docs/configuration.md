[← 返回 README](../README.md)

# 配置详解与多厂商模型混搭

本文档说明 `.env` 环境变量、`config.toml` 各节配置项、生效优先级、跨厂商模型混搭示例及共享术语表与纪要模板文件。

## 配置初始化与生效优先级

在项目根目录复制模板文件：

```powershell
copy config.example.toml config.toml
copy .env.example .env
```

- `config.toml` 与 `.env` 均已在 `.gitignore` 中，不会提交到版本库。
- 配置生效优先级为：**系统环境变量 / `.env` > `config.toml` > 内置默认值**。
- 默认 `[minutes].mode = "auto"` 且 `[orca].automation_id = ""`，只需填好 `.env` 里的 API 密钥即可在本地直接生成 `minutes.md`。

## `.env` 变量完整说明

完整注释模板见 [`.env.example`](../.env.example)。

| 变量名 | 是否必填 | 默认值 / 回退逻辑 | 说明 |
| --- | --- | --- | --- |
| `LLM_API_PROTOCOL` | 选填 | `gemini` | 底层调用协议，支持 `gemini`（原生 SDK）或 `openai`（OpenAI 兼容 `/chat/completions` 接口） |
| `LLM_BASE_URL` | 选填 | 协议默认地址 | 自定义大模型请求地址、反代或聚合网关端点（留空走协议默认地址） |
| `LLM_API_KEY` | 必填 | 兼容旧变量 `GEMINI_API_KEY` | 大模型 API 密钥 |
| `TRANSCRIBE_MODEL` | 选填 | `gemini-3.8-flash` | 音视频多模态转写模型名称 |
| `TRANSCRIBE_THINKING_LEVEL` | 选填 | 留空（沿用模型默认） | 转写思考程度：支持 `minimal`、`low`、`medium`、`high`、`xhigh`、`off`/`none`、`default`/`auto`，或非负整数 token 预算（如 `0`、`2048`）；OpenAI 协议下自动映射为 `reasoning_effort` |
| `MINUTES_MODEL` | 选填 | 复用 `TRANSCRIBE_MODEL` | 本地生成 `minutes.md` 的模型名称 |
| `MINUTES_THINKING_LEVEL` | 选填 | 复用 `TRANSCRIBE_THINKING_LEVEL` | 写纪要时的思考程度（取值规则同 `TRANSCRIBE_THINKING_LEVEL`） |
| `MINUTES_API_PROTOCOL` | 选填 | 复用 `LLM_API_PROTOCOL` | 单独覆写写纪要所用协议（`gemini` 或 `openai`），用于跨厂商混搭 |
| `MINUTES_BASE_URL` | 选填 | 复用 `LLM_BASE_URL` | 单独覆写写纪要所用网关地址 |
| `MINUTES_API_KEY` | 选填 | 复用 `LLM_API_KEY` | 单独覆写写纪要所用 API 密钥 |
| `MAX_CONCURRENT_MEETINGS` | 选填 | `3` | 后台并发池允许同时收尾处理的会议数（正整数；设为 `1` 则逐场串行） |
| `PUBLISH_AUTO` | 选填 | `false` | 本地生成 `minutes.md` 后是否自动渲染并发布单页 HTML（支持 `true/1/yes/on` 与 `false/0/no/off`） |
| `PUBLISH_PROVIDER` | 选填 | `ssh` | 发布方式：`ssh`（SSH/SCP 原子上传到自建服务器）或 `local_only`（仅本地渲染 `minutes.html`） |
| `PUBLISH_SSH_TARGET` | 选填 | 留空 | SSH 目标主机别名或 `user@host`（如 `my-vps`） |
| `PUBLISH_REMOTE_DIR` | 选填 | 留空 | 远端静态站点目录（如 `/var/www/meeting-notes/m`） |
| `PUBLISH_PUBLIC_BASE_URL` | 选填 | 留空 | 公网访问根地址（如 `https://notes.example.com/m`） |
| `PUBLISH_INCLUDE_MARK_FRAMES` | 选填 | `true` | 渲染 HTML 时是否压缩内联人工重点打标帧 |
| `LOCAL_SPEECH_ENABLED` | 选填 | `false` | 是否启用基于 `sherpa-onnx` 的本地语音增强模块（更多 `LOCAL_SPEECH_*` 覆写项见 [`.env.example`](../.env.example) 与 [本地语音增强](local-speech.md)） |

## `.env` 配置示例

### 示例一：纯 Gemini 官方接口或反代网关（转写与写纪要共用）

```dotenv
LLM_API_PROTOCOL=gemini
# 使用官方直连时留空；使用反代网关时填网关根地址
LLM_BASE_URL=
LLM_API_KEY=your-gemini-api-key

TRANSCRIBE_MODEL=gemini-3.8-flash
TRANSCRIBE_THINKING_LEVEL=low
# 留空则写纪要自动复用上方模型；也可单独指定更强的模型
MINUTES_MODEL=
MINUTES_THINKING_LEVEL=medium
```

### 示例二：Gemini 多模态转写 + OpenAI 兼容模型写纪要（跨厂商混搭）

```dotenv
# 1) 音画多模态转写使用 Gemini 协议
LLM_API_PROTOCOL=gemini
LLM_BASE_URL=
LLM_API_KEY=your-gemini-api-key
TRANSCRIBE_MODEL=gemini-3.8-flash
TRANSCRIBE_THINKING_LEVEL=

# 2) 本地写纪要单独切换为 OpenAI 兼容接口（如 DeepSeek、GPT 或通义千问等）
MINUTES_API_PROTOCOL=openai
MINUTES_BASE_URL=https://api.openai.com/v1
MINUTES_API_KEY=your-openai-compatible-api-key
MINUTES_MODEL=gpt-4o
MINUTES_THINKING_LEVEL=medium

MAX_CONCURRENT_MEETINGS=3
```

## `config.toml` 各节摘要

完整参数与详细注释请直接参考 [`config.example.toml`](../config.example.toml) 与 [`.env.example`](../.env.example)：

| 配置节 | 用途说明 |
| --- | --- |
| `[paths]` | 管理记录根目录（`records_root`）、术语表路径、自定义模板路径以及 `ffmpeg` / `ffprobe` / `orca` 可执行文件路径 |
| `[capture]` | 管理收音模式、截屏目标、关键帧抽帧频率与差异阈值、全局热键及 `overlay_exclude_from_capture` 截屏隐身开关 |
| `[llm]` | 默认底层调用协议（`gemini` 或 `openai`）与自定义网关 `base_url` |
| `[transcribe]` | 转写模型、思考程度、切片时长（默认 480 秒）与重叠、边录边解开关、并发池与全局 API 并发上限、麦克风 VAD 静音检测参数 |
| `[minutes]` | 纪要交付模式（`auto` / `local` / `orca` / `none`）、写纪要独立模型/协议覆写、附带关键帧开关与上限（`max_keyframes`） |
| `[orca]` | 可选 Orca Automation ID 与自动触发开关（留空时 `minutes.mode = "auto"` 自动走本地直出） |
| `[publish]` | 单页 HTML 自动发布开关、发布方式（`ssh` / `local_only`）、远端目录、公网根地址及打标帧压缩参数（详见 [在线 HTML 分享与发布](html-publish.md)） |
| `[local_speech]` | 可选 `sherpa-onnx` 本地语音引擎开关、VAD / 说话人分离 / 本地 ASR 融合模式、模型档位、CPU 线程、空闲卸载与声纹匹配阈值（详见 [本地语音增强](local-speech.md)） |

## 共享配置文件与可选 Orca 模板套件

无论采用本地直出还是 Orca 联动，均支持在记录目录维护两份共享配置：

- `.\records\_config\glossary.md`：参会人员姓名、称呼与项目类名/术语，转写与写纪要两步都会读取。示例文件见 [`templates/orca/glossary.example.md`](../templates/orca/glossary.example.md)。
- `.\records\_config\templates\default.md`：自定义纪要章节骨架；留空或文件不存在时使用内置五节模板。标准模板见 [`templates/orca/minutes-template.default.md`](../templates/orca/minutes-template.default.md)。

如果只需“散会后在本地自动产出 `minutes.md`”，直接查看 `.\records\<会议目录>\minutes.md` 即可，无需安装 Orca。如果本机装有 Orca，并希望获得**长上下文视觉精加工、聊天窗主动推送以及会后自然语言对话修订 `minutes.md`**（例如回复“把 Speaker 2 改成李明”“补充一条 P1 待办”并同步落盘），可参考以下可选模板套件：

- 完整 4 步接入说明：[`templates/orca/README.md`](../templates/orca/README.md)
- 标准五节纪要模板（本地直出与 Orca 通用）：[`templates/orca/minutes-template.default.md`](../templates/orca/minutes-template.default.md)
- 花名册与专有术语表示例：[`templates/orca/glossary.example.md`](../templates/orca/glossary.example.md)
- Orca 专属 Bot 角色设定：[`templates/orca/bot-soul.md`](../templates/orca/bot-soul.md)
- Orca Automation 执行提示词：[`templates/orca/automation-prompt.md`](../templates/orca/automation-prompt.md)
