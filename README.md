# Meeting Assistant

[![Release](https://img.shields.io/github/v/release/ReedOliver-ovo/meeting-assistant)](https://github.com/ReedOliver-ovo/meeting-assistant/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB)
![Windows](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D6)

Windows 会议录制、多模态转写与纪要生成工具。开会时同步采集 WASAPI 双轨音频（远端会议声 + 本地麦克风）与画面变化关键帧，录制期间每满 8 分钟在后台自动预解析切片，散会后归并 `timeline.md` 并由本地配置的大模型直接输出结构化 `minutes.md`。无需安装 Orca 即可开箱完成全部流程，也支持按需接入 Orca Bot 主动推送修订，或导入过往 MP4 录屏补生成纪要。

## 核心特性

- **双轨采集与隐身浮窗**：WASAPI 双轨独立录音（耳机双轨 / 外放仅远端一键切换）叠加窗口与物理屏关键帧抽帧；常驻悬浮操作条默认开启截屏隐身（不进入录屏与共享画面），支持录制中无感切屏与热键打标。
- **边录边解与并发池**：每满 8 分钟后台自动预转写切片并缓存至 `chunks/`，停录 1 秒内释放音频硬件；有界后台并发池（默认 3 场并发 + 全局 API 限流）避免短会被长会阻塞。
- **厂商无关双协议 LLM 与本地直出**：原生支持 `gemini` 与 `openai` 兼容双协议及自定义网关，允许转写与写纪要分模型/跨厂商混搭，本地直接生成 `minutes.md`。
- **可选本地语音增强与声纹认人**：按需集成 `sherpa-onnx`（Silero VAD + Pyannote/CAM++ 声纹分离与花名册认人 + 四档本地中文 ASR），支持 `hybrid` / `local_asr_llm_vision` / `local_only` / `cloud_only` 融合模式与断网降级，未安装时零依赖回退。
- **可视化 Web 声纹工作台**：内置本地声纹标注工作台，支持从历史会议联动关键帧或直接导入音视频批量标注同事独白、即时试测 Top-5 匹配与样本维护。
- **类 Granola 单页 HTML 分享与静态发布**：一键将 `minutes.md` 与压缩打标帧渲染为自包含单页 `minutes.html`，支持防收录高熵链接 SSH 原子发布与原址覆写更新。

## 界面预览

| 悬浮操作条核心状态 | 一键展开迷你面板 |
| --- | --- |
| ![悬浮操作条核心状态](docs/images/overlay-states.png) | ![一键展开迷你面板](docs/images/panel-expanded.png) |

<details>
<summary>展开查看更多截图（切屏确认边框 / 团队声纹标注工作台）</summary>

#### 切屏 1 秒亮蓝边框确认

![切屏确认边框](docs/images/screen-highlight.png)

#### 团队声纹标注工作台

![团队声纹标注工作台](docs/images/voice-studio.png)

</details>

## 快速开始

### 1. 环境要求

- Windows 10/11、Python 3.12+、`ffmpeg` / `ffprobe`（加入系统 `PATH` 或在 `config.toml` 中指定路径）。
- Orca 为可选增强项，纯本地使用不需要安装。

### 2. 创建虚拟环境并安装

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
```

在 Windows 下执行 `.venv\Scripts\pip install -e .` 时会自动在项目根目录编译生成带应用图标、无黑框的启动器 `MeetingAssistant.exe`。

### 3. 初始化配置

```powershell
copy config.example.toml config.toml
copy .env.example .env
```

默认 `[minutes].mode = "auto"` 且无需 Orca，只需在 `.env` 中填写 `LLM_API_KEY` 即可开箱本地直出 `minutes.md`（支持 Gemini 与 OpenAI 兼容双协议）。完整环境变量表与跨厂商混搭示例见 [配置详解](docs/configuration.md) 与 [`.env.example`](.env.example)。

### 4. 启动使用

- 直接双击根目录下的 `MeetingAssistant.exe` 无黑框后台启动悬浮操作条与系统托盘（可右键固定到 Win11 任务栏或开始菜单，或运行 `powershell -ExecutionPolicy Bypass -File scripts/setup-launcher.ps1` 一键创建桌面快捷方式）。
- 排查问题时改用 `start-tray.bat` 带控制台启动，直接查看日志输出。

## 核心工作流

```mermaid
flowchart TD
    A["本地采集：WASAPI 双轨音频 + 窗口/指定屏关键帧"] --> B["边录边解析：每满 8 分钟后台预转写并缓存至 chunks/"]
    B --> C["停录即释放硬件：1 秒内关闭音频流，进入有界后台并发池（默认最多 3 场）"]
    C --> D["后台收尾：压码整场音轨 + 补转尾片 + 归并 timeline.md"]
    D --> E{"纪要交付模式<br/>（minutes.mode = auto）"}
    E -- "未配置 Orca（默认开箱）" --> F["本地直出：调用配置的 LLM 结合 timeline.md 与关键帧生成 minutes.md"]
    E -- "已配置 Orca Automation（可选）" --> G["触发 Orca Bot：经 claim-next --json 跨进程原子认领"]
    G --> H["视觉精加工落盘 minutes.md → 推送聊天窗 → 会后对话式修订"]
```

## 全局快捷键

即使操作条收起到托盘，三组 Win32 全局热键仍可触发：

| 快捷键 | 操作 | 说明 |
| --- | --- | --- |
| `Alt+Shift+R` | 开始 / 结束录制 | 待机时直接读取面板主题并开录；录制或暂停时停录并进入后台转写与纪要流程 |
| `Ctrl+Shift+M` | 重点打标截帧 | 立即抓取当前画面保存为 `*_MARK.webp`，转写与写纪要时优先保留 |
| `Ctrl+Shift+P` | 暂停 / 继续录制 | 暂停计时、音轨写入与抽帧，离席时避免录进无效静音段 |

## 专题文档

| 文档 | 内容说明 |
| --- | --- |
| [托盘浮窗与日常开会指南](docs/tray-guide.md) | 悬浮操作条状态、迷你面板 5 行控件、多屏切屏反馈、隐身窗口与收音模式 |
| [配置详解与多厂商模型混搭](docs/configuration.md) | 配置优先级、`.env` 全部变量表、跨厂商混搭示例、`config.toml` 各节与共享词表模板 |
| [本地语音增强与声纹标注工作台](docs/local-speech.md) | `sherpa-onnx` 可选依赖与模型下载、Web 声纹标注工作台、四档融合模式与 ASR 模型对比 |
| [在线 HTML 分享与自建静态发布](docs/html-publish.md) | 单页排版特性、本地渲染 / 发布 / 撤回命令、`[publish]` 配置与 Nginx 托管示例 |
| [历史 MP4 导入、全部 CLI 速查与 FAQ](docs/cli-reference.md) | 过往录屏一步直出、全部子命令速查、断点续传、模式切换与热键冲突排查 |
| [Orca Bot 联动接入指南（可选）](templates/orca/README.md) | 4 步接入 Orca 专属 Bot 与 Automation，实现聊天窗主动推送与对话式修订 |

## 单元测试与开源协议

运行单元测试：`.venv\Scripts\python.exe -m pytest`

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
