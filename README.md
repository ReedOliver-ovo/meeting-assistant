# Meeting Assistant

Windows 会议录制、多模态转写与纪要生成工具。

开会时同步录制双轨音频（远端会议声 + 本地麦克风）与画面变化关键帧；录制期间每满 8 分钟在后台自动预解析切片，散会后只需压码留档并补转最后几分钟尾片，归并时间轴 `timeline.md`，再由本地配置的大模型直接输出结构化 `minutes.md`。无需安装 Orca 即可完成从录音到纪要的全部流程；如需聊天窗主动推送与会后对话式修订，也可选接 Orca Bot。同样支持导入过往 MP4 录屏补生成纪要。

## 界面预览

### 悬浮操作条核心状态

![悬浮操作条核心状态](docs/images/overlay-states.png)

### 一键展开迷你面板

![一键展开迷你面板](docs/images/panel-expanded.png)

### 切屏 1 秒亮蓝边框确认

![切屏确认边框](docs/images/screen-highlight.png)

### 团队声纹标注工作台

![团队声纹标注工作台](docs/images/voice-studio.png)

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

## 快速开始（无需 Orca，填 `.env` 即用）

### 1. 环境准备与安装

- 环境要求：Windows 10/11、Python 3.12+、`ffmpeg` / `ffprobe`（加入系统 `PATH` 或在 `config.toml` 中指定路径）。Orca 为可选增强项，纯本地使用不需要安装。
- 创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
```

### 2. 初始化配置文件与环境变量

```powershell
copy config.example.toml config.toml
copy .env.example .env
```

- `config.toml` 与 `.env` 均已在 `.gitignore` 中，不会提交到版本库。
- 配置生效优先级为：系统环境变量 / `.env` > `config.toml` > 内置默认值。
- 默认 `[minutes].mode = "auto"` 且 `[orca].automation_id = ""`，只需填好 `.env` 里的 API 密钥即可在本地直接生成 `minutes.md`。

### 3. `.env` 变量说明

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

### 4. `.env` 配置示例

**示例一：纯 Gemini 官方接口或反代网关（转写与写纪要共用）**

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

**示例二：Gemini 多模态转写 + OpenAI 兼容模型写纪要（跨厂商混搭）**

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

## 日常开会（系统托盘与悬浮操作条）

### 启动方式

- 双击根目录下的 `start-tray.vbs` 无黑框后台启动（可右键发送到桌面快捷方式）。启动后屏幕右上角会显示常驻悬浮操作条，右下角系统托盘也会保留状态图标（Win11 可能折叠在 `^` 箭头内）。
- 点击操作条上的 `[—]` 可收起到托盘；左键单击托盘图标，或再次双击 `start-tray.vbs`，都会唤出已有实例的操作条，不会多开进程。
- 排查问题时可用 `start-tray.bat` 带控制台启动，直接查看日志输出。

### 悬浮操作条与状态反馈

- **待机态**：显示 `● 待机` 与 `[▶ 开始]` `[▾]` `[—]`。后台有未完成的整理任务时，紧凑条附带角标（单场为 `待机 · 后台1`，两场及以上为 `待机 · 并发N`），右侧 `[▶ 开始]` 随时可点，直接开录下一场。全部后台任务结束后短时提示结果：
  - 本地直出模式：`✓ 已生成纪要`（3 秒）
  - Orca 联动模式：`✓ 已推送纪要`（3 秒）
  - 仅转写模式（`minutes.mode = "none"`）：`✓ 转写已完成`（3 秒）
  - 后台出错：`✕ 后台转写失败`（5 秒）
  若此前已把操作条收起到托盘，提示不会强行弹窗打扰。
- **录制与暂停态**：显示红点秒表 `REC MM:SS`（暂停时为琥珀黄 `❚❚ MM:SS`）。进入实时预解析后按需附带 `· 解析中` 或 `· 已解N片`；同时存在其他后台任务时精简为 `· 已解N · 并发M`（或 `· 后台1`）。右侧提供 `[⭐ 打标]`（打标后显示累计次数）、`[❚❚ 暂停]` / `[▶ 继续]`、`[■ 结束]` 和 `[▾]`。点击 `[■ 结束]` 后按钮原地变为橙红高亮的 `确认结束?` 保持 3 秒，3 秒内再次点击才停录；超时或期间点击打标、暂停会自动复原，防止误触。
- **边录边解析**：开启 `live_transcribe_enabled = true`（默认开启）后，录制每满 8 分钟（5 秒重叠，延迟 3 秒等待音频刷盘与关键帧落盘）就会在后台自动截取该段音画并转写，缓存写入 `chunks/`。停录时 1 秒内关闭音频流、释放麦克风与耳机硬件，未返回的在途请求转交后台收尾线程等待落盘，不阻塞前台也不丢进度；散会后只需压码整场留档音轨并补转最后几分钟尾片。若未填密钥或单次实时请求失败，会自动跳过且不中断录音，停录收尾时统一补全。
- **多会议并发与全局限流**：后台使用有界并发池（默认 `max_concurrent_meetings = 3`，支持 `.env` 中 `MAX_CONCURRENT_MEETINGS` 覆写），最多 3 场会议同时执行压码、补转尾片、归并 `timeline.md` 和生成/推送纪要，短会不会被前一场长会堵住。所有并发会议共享进程级 API 并发信号量（`global_max_api_concurrency = 6`），避免密集请求触发限流。

### 一键展开迷你面板

点击 `[▾]` 在操作条下方展开 5 行控件：

1. **主题**：留空按时间戳命名；点击 `[▶ 开始]` 或按 `Alt+Shift+R` 时直接读取此处文本并开录，录制中锁定展示，回到待机后自动清空。
2. **截屏**：平铺列出 `自动`、检测到的各块物理显示器（如 `屏1·左(AOC)`、`屏2·右主(HKC)`）以及右侧 `[↻]` 刷新按钮。选 `自动` 时优先后台捕获腾讯会议窗口，窗口收起或黑屏时回退到系统主屏；选中物理屏时跳过窗口探测，固定截取该屏。录制中途切屏立即生效且不中断录音，切换时会在目标屏幕四周闪现 1 秒亮蓝边框与顶部确认徽标（闪框同样开启截屏隐身，不会进入关键帧）。
3. **收音模式与计数**：待机态（含后台收尾期间）可点击 `🎧 双轨耳机` / `🔊 仅远端` 切换供下一场使用，与托盘菜单同步，录制或暂停时禁用；右侧实时显示本场抽帧数与打标数（`帧: X  标: Y`）。
4. **后台状态**：单行展示本场实时预解析进度与后台并发池摘要（例如 `实时已解2片 | 并发(2)：10-00(转写), 11-30(纪要)`）；单场任务按阶段显示 `排队中...`、`压码中...`、`转写中...`、`写纪要中...`（本地直出）或 `推送中...`（Orca 联动）；全部完成后显示最近一场的结果（`✓ ... 已生成纪要`、`✓ ... 已推送纪要助手` 或 `✕ ... 转写失败`），空闲时显示 `空闲`。
5. **快捷入口**：`[📂 会议记录]` 打开记录目录，`[🎙 声纹库]` 按需启动本地声纹标注工作台，`[✕ 退出]` 安全退出。若后台仍有未完成任务，退出前会弹出二次确认框；即使确认退出，已落盘的原始音轨、关键帧和切片缓存仍保留在本地，可用 `transcribe` 断点续跑。

按住操作条状态区或空白处可拖动位置，松手后将坐标与选屏硬件 ID 写入项目根目录 `.ui_state.json`（已忽略）。下次启动自动恢复；屏幕布局变化导致越界或目标屏断开时自动回退到主屏右上角和 `自动` 模式。默认开启 `overlay_exclude_from_capture = true`，操作条在系统截屏、会议共享屏幕和本地抽帧中自动隐身；如需在录屏里保留浮条，可在 `config.toml` 的 `[capture]` 中设为 `false`。

### 全局快捷键

即使操作条收起到托盘，三组 Win32 全局热键仍可触发：

| 快捷键 | 操作 | 说明 |
| --- | --- | --- |
| `Alt+Shift+R` | 开始 / 结束录制 | 待机时直接读取面板主题并开录；录制或暂停时停录并进入后台转写与纪要流程 |
| `Ctrl+Shift+M` | 重点打标截帧 | 立即抓取当前画面保存为 `*_MARK.webp`，转写与写纪要时优先保留 |
| `Ctrl+Shift+P` | 暂停 / 继续录制 | 暂停计时、音轨写入与抽帧，离席时避免录进无效静音段 |

### 收音模式与托盘菜单

左键单击托盘图标（或右键首项“显示 / 隐藏操作条”）可切换操作条显隐。托盘右键菜单与展开面板同步：默认勾选“双轨耳机模式”，同时录 WASAPI 默认播放回环与本地麦克风独立音轨；改用电脑外放开会时，开录前切换为“仅远端”模式，避免麦克风收进音箱回声。退出时如果仍在录制，程序会先停录并保存数据包，不丢失已有录音。

## 本地语音增强（可选：VAD + 声纹认人 + 本地中文 ASR）

默认配置下工具仅走云端多模态接口，不强制安装本地推理依赖。如需在转写阶段减少静音切片、解决跨切片说话人编号漂移、按声纹自动识别熟人姓名，或用本地中文 ASR 草稿与云端互校、离线兜底，可按需启用基于 `sherpa-onnx` 的本地语音增强模块。

未开启 `local_speech.enabled`、未安装 `sherpa-onnx` 或本地模型未下载时，程序会自动回退到原有的纯云端转写与 `ffmpeg silencedetect` 流程；托盘常驻进程启动时也不会预加载任何本地模型，只在执行转写时按需加载，并在空闲超时后自动释放内存（默认 `idle_unload_sec = 300`）。

### 1. 安装可选依赖与下载模型

```powershell
# 安装 sherpa-onnx 可选依赖
.venv\Scripts\pip install -e ".[local-speech]"

# 查看依赖安装状态、当前配置与模型就绪情况
.venv\Scripts\meeting-assistant.exe speech status

# 下载默认全套模型（Silero VAD + Pyannote/CAM++ 说话人模型 + FireRedASR2-CTC 中文 ASR）
.venv\Scripts\meeting-assistant.exe speech download

# 按需指定轻量模型或仅下载部分组件（vad / speaker / asr）
.venv\Scripts\meeting-assistant.exe speech download --preset sense-voice
.venv\Scripts\meeting-assistant.exe speech download --only vad,speaker
```

下载后的模型默认存放在 `.\records\_config\models`，并在 `config.toml` 的 `[local_speech]` 中将 `enabled = true`（或在 `.env` 中设置 `LOCAL_SPEECH_ENABLED=true`）即可启用。

### 2. 团队声纹花名册管理

注册 5~15 秒清晰人声后，系统会在说话人分离阶段用 CAM++ 声纹自动匹配真名；同一人可多次追加样本以取均值提升稳定性。未录入花名册的发言人仍会通过跨切片声纹聚类统一编号（`发言人 1`、`发言人 2`……），并在画面出现姓名提示时自动跨片传播。

#### 可视化声纹标注工作台

除了命令行，也可以在浏览器中打开本地声纹标注工作台管理团队声纹（仅监听 `127.0.0.1` 随机端口并附带会话令牌校验，点击时才按需启动）：

- **三种打开方式**：点击悬浮操作条展开面板的 `[🎙 声纹库]`、点击托盘右键菜单「团队声纹标注工作台...」，或在终端运行 `.venv\Scripts\meeting-assistant.exe voices ui`（支持 `--port` 指定端口与 `--no-browser` 仅打印地址）。
- **导入会议与本地音视频**：可从顶栏选择已有会议目录，加载远端音轨并联动对应时间点的会议关键帧，同时根据已有的说话人分段与时间轴自动推荐每位发言人的纯净独白段；也可以通过系统文件框直接导入本地 MP4、MOV、MKV、WAV、MP3 等视频或音频文件（支持波形缩放、快捷键 `[` / `]` 设起止、`Space` 播放暂停、`L` 循环试听选区及自动检测人声）。
- **批量入库与即时试测**：在同一音视频时间轴上连续标记多位同事的独白区间，一次提取 CAM++ 声纹并写入花名册；选中任意片段点击「测测是谁」即可查看花名册 Top-5 相似度匹配结果。
- **花名册样本维护**：右侧花名册支持在线回听每条 `.wav` 样本、删除单条杂音样本并自动重算均值向量，或移除整人声纹档案。

#### 命令行管理

```powershell
# 启动本地可视化声纹标注工作台
.venv\Scripts\meeting-assistant.exe voices ui

# 从已有录音或视频截取片段注册声纹（时间支持秒数或 MM:SS / HH:MM:SS）
.venv\Scripts\meeting-assistant.exe voices enroll "张三" ".\records\<会议目录>\audio_remote.opus" --start 01:12 --end 01:25

# 查看已注册人员、样本数与更新时间
.venv\Scripts\meeting-assistant.exe voices list

# 移除指定人员的声纹与样本文件
.venv\Scripts\meeting-assistant.exe voices remove "张三"
```

声纹索引与样本默认保存在 `.\records\_config\voices`。

### 3. 四档融合模式对比

在 `[local_speech]` 的 `asr_fusion_mode` 中配置默认模式，也可在命令行通过 `transcribe --fusion-mode <模式>` 临时覆写，方便对同一场历史会议做效果对比：

| 模式 | 本地推理内容 | 云端输入内容 | 适用场景 |
| --- | --- | --- | --- |
| `hybrid`（默认） | VAD + 声纹分离 + 本地中文 ASR 草稿 | 原音频 + 关键帧 + 本地中文草稿 + 声纹提示 | 中文准确率、英文技术词与画面互校兼顾，综合质量最高 |
| `local_asr_llm_vision` | VAD + 声纹分离 + 本地中文 ASR 草稿 | 仅文本草稿 + 关键帧（不上传音频） | 节省音频 Token 与带宽，仍保留屏幕代码/PPT 视觉纠错与 `screen_facts` |
| `local_only` | VAD + 声纹分离 + 本地中文 ASR | 无（零云端请求、无需配置 API Key） | 内网断网、隐私敏感或零 API 成本的纯本地转写 |
| `cloud_only` | 跳过本地 ASR（VAD 与声纹仍可按配置生效） | 原音频 + 关键帧 | 沿用原有纯云端转写链路 |

在 `hybrid` 与 `local_asr_llm_vision` 模式下默认开启 `offline_fallback = true`：若某切片云端请求超时或断网失败，会自动降级采用该窗的本地 ASR 结果落盘，不中断整场会议转写。

### 4. 四档本地中文 ASR 模型对比

可通过 `[local_speech].asr_preset` 或 `LOCAL_SPEECH_ASR_PRESET` 切换模型档位（均为 int8 量化，默认 4 线程 CPU 推理）：

| 档位（`asr_preset`） | 特点 | 适用场景 |
| --- | --- | --- |
| `firered-asr2-ctc`（默认） | 中英混合识别准确度高，会议口语与技术词表现均衡 | 推荐作为日常中文技术会议默认档位 |
| `sense-voice` | 体积轻量、推理速度快，支持中英粤日韩多语种与内置逆文本正则（ITN） | 轻量 CPU 机器、追求更快出稿速度 |
| `paraformer-zh` | 经典中文非自回归模型，普通话长句流畅稳定 | 以纯中文为主的常规会议 |
| `qwen3-asr` | 0.6B 参数模型，自动读取 `glossary.md` 注入专有术语热词 | 专有业务词、英文缩写密集且算力充裕的环境 |

## 可选增强：接入 Orca Bot 自动推送与对话修订

如果只需“散会后在本地自动产出 `minutes.md`”，可以跳过本节，直接查看 `.\records\<会议目录>\minutes.md`。

如果本机装有 Orca，并希望获得**长上下文视觉精加工、聊天窗主动推送以及会后自然语言对话修订 `minutes.md`**（例如回复“把 Speaker 2 改成李明”“补充一条 P1 待办”并同步落盘），可直接套用仓库自带的可选模板套件：

- 完整 4 步接入说明：[`templates/orca/README.md`](templates/orca/README.md)
- 标准五节纪要模板（本地直出与 Orca 通用）：[`templates/orca/minutes-template.default.md`](templates/orca/minutes-template.default.md)
- 花名册与专有术语表示例：[`templates/orca/glossary.example.md`](templates/orca/glossary.example.md)
- Orca 专属 Bot 角色设定：[`templates/orca/bot-soul.md`](templates/orca/bot-soul.md)
- Orca Automation 执行提示词：[`templates/orca/automation-prompt.md`](templates/orca/automation-prompt.md)

无论采用本地直出还是 Orca 联动，均支持在记录目录维护两份共享配置：

- `.\records\_config\glossary.md`：参会人员姓名、称呼与项目类名/术语，转写与写纪要两步都会读取。
- `.\records\_config\templates\default.md`：自定义纪要章节骨架；留空或文件不存在时使用内置五节模板。

## 在线 HTML 分享与自建静态发布（类 Granola 公开链接）

工具内置单页 HTML 渲染与高熵静态发布引擎，可把 `minutes.md` 转成单个自包含的 `minutes.html`，发给同事后直接用浏览器打开阅读，无需登录。

### 单页排版与交互特性

- 纸面阅读卡片与深浅主题：默认浅色纸面底色，自动感知系统深色偏好并记住手动切换状态。
- 顶部快捷工具栏：按 `##` 大纲自动生成章节锚点，支持一键复制原始 Markdown 和浏览器打印 / 导出 PDF。
- 纪要语义增强：自动渲染 Granola 两层树状结论列表、待办表格 `P0` / `P1` / `P2` 彩色优先级徽标、实施步骤编号卡片与待确认提示框；原始 HTML 标签与危险链接协议会被转义或过滤。
- 打标帧内联与灯箱：将人工重点打标帧（`*_MARK.webp`）等比压缩为 WebP 内联到单文件中，点击缩略图全屏放大查看，无打标帧或加 `--no-images` 时自动隐藏该区块。
- 防收录与高熵链接：页面内置 `noindex, nofollow, noarchive` 元标签，发布时生成 24 位 URL-safe 随机 ID（144-bit 熵）；重复发布同一会议目录会自动复用原 ID 原地覆盖，不产生失效旧链接。

### 本地渲染、发布与撤回命令

```powershell
# 仅在本地生成 minutes.html（加 --no-images 不内联打标帧截图）
.venv\Scripts\meeting-assistant.exe render-html ".\records\<会议目录>"
.venv\Scripts\meeting-assistant.exe render-html ".\records\<会议目录>" --no-images

# 渲染并按 [publish] 配置发布（SSH 原子上传 .tmp 后 mv 覆盖上线；--json 输出结构化结果）
.venv\Scripts\meeting-assistant.exe publish ".\records\<会议目录>"
.venv\Scripts\meeting-assistant.exe publish ".\records\<会议目录>" --json
# 强制换用新随机链接（不复用原 share_id）
.venv\Scripts\meeting-assistant.exe publish ".\records\<会议目录>" --new-id

# 本地生成纪要后顺手发布
.venv\Scripts\meeting-assistant.exe minutes ".\records\<会议目录>" --publish

# 撤回远端已发布页面并清理本地分享记录
.venv\Scripts\meeting-assistant.exe unpublish ".\records\<会议目录>"
```

### `[publish]` 配置与 Nginx 静态站点示例

在 `config.toml` 中配置 `[publish]`（或在 `.env` 中通过 `PUBLISH_*` 覆写）。开启 `auto_publish = true` 后，本地直出 `minutes.md` 结束会自动尝试发布；若远端网络异常只打印告警，不影响已生成的 `minutes.md` 与 `done` 状态：

```toml
[publish]
auto_publish = false
provider = "ssh"
ssh_target = "my-vps"
remote_dir = "/var/www/meeting-notes/m"
public_base_url = "https://notes.example.com/m"
include_mark_frames = true
mark_image_max_width = 1280
mark_image_quality = 80
max_mark_frames = 12
```

仅需本地单页 HTML、不需要上传服务器时，将 `provider` 设为 `"local_only"` 即可。使用自建 Nginx 托管时，可参考以下 location 配置（关闭目录索引、禁止搜索引擎收录、支持无 `.html` 后缀的干净链接并避免修订后缓存陈旧内容）：

```nginx
location /m/ {
    alias /var/www/meeting-notes/m/;
    autoindex off;
    add_header X-Robots-Tag "noindex, nofollow, noarchive" always;
    add_header Cache-Control "no-cache";
    try_files $uri $uri.html =404;
}
```

> 建议提前为 `ssh_target` 配置 SSH 免密登录（`~/.ssh/config`），发布过程使用 `BatchMode=yes`，不会在后台弹出密码提示。

## 补整理过往 MP4 录屏与常用 CLI

所有命令均可通过 `.venv\Scripts\meeting-assistant.exe` 或 `.venv\Scripts\python.exe -m meeting_assistant.cli` 调用。

### 无 Orca 一步直出与单独重生成纪要

```powershell
# 导入过往 MP4 录屏，自动转写并在本地直接生成 minutes.md（--title 可省略）
.venv\Scripts\meeting-assistant.exe import-video ".\recordings\<文件名>.mp4" --title "技术评审" --transcribe --minutes

# 对已有会议目录执行转写并本地生成纪要（加 --force 忽略缓存；可用 --fusion-mode 临时切换融合模式）
.venv\Scripts\meeting-assistant.exe transcribe ".\records\<会议目录>" --minutes
.venv\Scripts\meeting-assistant.exe transcribe ".\records\<会议目录>" --fusion-mode local_only --force

# 对已完成转写的会议目录单独生成或重生成 minutes.md（加 --force 覆盖，加 --publish 同步发布）
.venv\Scripts\meeting-assistant.exe minutes ".\records\<会议目录>"
.venv\Scripts\meeting-assistant.exe minutes ".\records\<会议目录>" --force --publish
```

### 全部 CLI 命令速查

```powershell
# 启动系统托盘
.venv\Scripts\meeting-assistant.exe tray

# 托盘自检：注册热键、渲染浮窗并检查截屏隐身，1 秒后退出（排查热键冲突用）
.venv\Scripts\meeting-assistant.exe tray --self-test

# 控制台实时录制（支持 m 打标 / p 暂停继续 / s 状态 / q 结束）
.venv\Scripts\meeting-assistant.exe record --title "需求评审"

# 定时录制 10 秒，仅保存原始数据包（跳过转写、本地纪要与 Orca 触发）
.venv\Scripts\meeting-assistant.exe record --duration 10 --no-transcribe --no-minutes --no-trigger

# 导入 MP4 并触发已配置的 Orca Automation（可选 Orca 模式）
.venv\Scripts\meeting-assistant.exe import-video ".\recordings\<文件名>.mp4" --title "技术评审" --transcribe --trigger-bot

# 手动触发 Orca 会议纪要助手
.venv\Scripts\meeting-assistant.exe trigger-bot

# 查看所有待生成纪要（ready_for_minutes）的数据包
.venv\Scripts\meeting-assistant.exe list-pending
.venv\Scripts\meeting-assistant.exe list-pending --json

# 预检是否存在待处理数据包（有则打印路径并退出 0，无则静默退出 1）
.venv\Scripts\meeting-assistant.exe precheck

# 原子认领最早一个待处理数据包并置为 generating_minutes（供 Orca 防撞单）
.venv\Scripts\meeting-assistant.exe claim-next --json

# 渲染单页 HTML、发布到自建静态服务器与撤回远端链接
.venv\Scripts\meeting-assistant.exe render-html ".\records\<会议目录>"
.venv\Scripts\meeting-assistant.exe publish ".\records\<会议目录>" --json
.venv\Scripts\meeting-assistant.exe unpublish ".\records\<会议目录>"

# 本地语音模型状态查看、下载与团队声纹花名册管理
.venv\Scripts\meeting-assistant.exe speech status
.venv\Scripts\meeting-assistant.exe speech download
.venv\Scripts\meeting-assistant.exe voices ui
.venv\Scripts\meeting-assistant.exe voices list
.venv\Scripts\meeting-assistant.exe voices enroll "张三" ".\records\<会议目录>\audio_remote.opus" --start 01:12 --end 01:25
.venv\Scripts\meeting-assistant.exe voices remove "张三"
```

## 常见问题、配置与单测

### 常见问题

- **网络波动导致转写中断**：直接对会议目录重跑 `transcribe`，已完成的切片会复用 `chunks/` 缓存断点续传（加 `--force` 才全量重跑）；重跑时可一并附带 `--minutes`（本地直出）或 `--trigger-bot`（可选 Orca）。
- **如何在本地直出与 Orca 联动之间切换**：在 `config.toml` 的 `[minutes]` 节调整 `mode`：默认 `"auto"`（有 `orca.automation_id` 且 `auto_trigger = true` 走 Orca，否则走本地直出）；也可显式固定为 `"local"`、`"orca"` 或 `"none"`（仅转写不生成纪要）。
- **快捷键与其他软件冲突**：修改 `config.toml` 中 `[capture]` 的 `hotkey_toggle`、`hotkey_mark` 或 `hotkey_pause`，保存后执行 `.venv\Scripts\meeting-assistant.exe tray --self-test`，确认三组热键均注册成功。

### 配置文件与单元测试

- `config.toml`：管理目录路径（`[paths]`）、录音抽帧与热键（`[capture]`）、默认模型协议与网关（`[llm]`）、转写切片与并发参数（`[transcribe]`）、本地纪要交付与关键帧上限（`[minutes]`）、可选 Orca 配置（`[orca]`）、在线 HTML 发布配置（`[publish]`）及可选本地语音引擎配置（`[local_speech]`）。完整注释见 [`config.example.toml`](config.example.toml)。
- `.env`：存放 API 密钥与常用模型覆写项，完整说明见 [`.env.example`](.env.example)。

运行单元测试：

```powershell
.venv\Scripts\python.exe -m pytest
```

## 开源协议

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
