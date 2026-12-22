# Meeting Assistant

用于 Windows 环境的会议录制与纪要工具。开会时手动录制腾讯会议等会议的双轨音频和窗口变化关键帧，录制过程中每满 8 分钟后台自动调用 `gemini-3.8-flash` 预解析切片，散会后只需补转最后几分钟尾片即可归并 `timeline.md`，再唤醒 Orca 中的 `会议纪要助手` 生成 `minutes.md`；也支持直接导入过往 MP4 录屏补生成纪要。

## 快速开始（首次配置）

1. **环境要求**：Windows 10/11、Python 3.12+、`ffmpeg` / `ffprobe`（加入系统 `PATH` 或在配置文件中指定路径），以及可选的 Orca（用于自动生成纪要）。
2. **创建虚拟环境并安装依赖**：

   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -e .
   ```

3. **复制配置文件模板**：

   ```powershell
   copy config.example.toml config.toml
   ```

   按需修改 `config.toml` 中的 `records_root`、`ffmpeg_path`、`ffprobe_path` 及 `[orca].automation_id`（留空则仅本地转写，不自动触发 Orca）。

4. **复制环境变量模板**：

   ```powershell
   copy .env.example .env
   ```

   在 `.env` 中填入 `GEMINI_API_KEY`。`.env` 与 `config.toml` 均已在 `.gitignore` 中，不会提交到版本库。

## 日常开会（系统托盘）

### 启动方式

- 双击项目根目录下的 `start-tray.vbs` 无黑框后台启动，可右键发送到桌面快捷方式。启动后屏幕右上角会常驻悬浮操作条，右下角系统托盘也会保留状态图标（Win11 可能折叠在 `^` 箭头内）。
- 点击操作条上的 `[—]` 可收起到托盘；左键单击托盘图标，或再次双击 `start-tray.vbs`，都能直接唤出已有实例的操作条，不会多开进程。
- 排查问题时可用 `start-tray.bat` 带控制台启动，直接查看运行日志。

### 悬浮操作条与迷你面板

- **待机态**：显示 `● 待机`，右侧提供 `[▶ 开始]`、`[▾]`（展开/收起面板）和 `[—]`（隐藏到托盘）。后台有待处理任务时，紧凑条附带角标（单场为 `待机 · 后台1`，两场及以上为 `待机 · 并发N`），右侧 `[▶ 开始]` 仍可随时点击开录下一场；全部后台任务完成后短时提示 `✓ 已推送纪要`（3 秒）或 `✕ 后台转写失败`（5 秒），不遮挡开始按钮，若此前已主动隐藏到托盘则保持隐藏。
- **录制与暂停态**：显示红点秒表 `REC MM:SS`（暂停时为琥珀黄 `❚❚ MM:SS`）。刚开录未满首片且无其他后台任务时保持简洁；进入实时预解析后按需附带 `· 解析中` 或 `· 已解N片`，同时还有其他后台整理任务时精简为 `· 已解N · 并发M`（或 `· 后台1`）。右侧提供 `[⭐ 打标]`（打标后显示累计次数）、`[❚❚ 暂停]` / `[▶ 继续]`、`[■ 结束]` 和 `[▾]`。点击 `[■ 结束]` 会原地切换为橙红高亮的 `确认结束?` 保持 3 秒，3 秒内再次点击才真正停录；超时或期间点击打标、暂停会自动复原，防止误触。
- **边会议边解析**：开启 `live_transcribe_enabled = true`（默认开启）后，录制每满 8 分钟（带 5 秒重叠，并延迟 3 秒等待音频刷盘和关键帧落盘）就会在后台自动提取该窗口音频与对应关键帧并转写，结果写入数据包 `chunks/` 缓存。停录时 1 秒内关闭音频流、释放麦克风与耳机硬件，尚未返回的实时请求会转交后台收尾线程等待落盘，不会阻塞前台，也不丢失已有进度；散会后只需压码整场留档音频并补转最后几分钟尾片。若未配置 `GEMINI_API_KEY` 或个别实时窗口失败，会自动跳过且不中断前台录音，停录收尾时统一补全。
- **多会议并发与防撞单**：后台采用有界并发池（`max_concurrent_meetings = 3`），支持最多 3 场会议同时执行压码、补转尾片、归并 `timeline.md` 和触发 `会议纪要助手`，短会不会被前一场长会阻塞；同时所有会议共享进程级全局 API 并发上限（`global_max_api_concurrency = 6`），避免密集请求触发限流。多场会议同时收尾触发 Orca 时，Orca 侧通过 `claim-next` 原子认领最早一个 `ready_for_minutes` 数据包，单聊天窗按顺序逐场生成纪要，避免并发撞单。
- **一键展开迷你面板**：点击 `[▾]` 在操作条下方展开五行控件：
  1. **会议主题**：留空按时间戳命名；点击 `[▶ 开始]` 或按 `Alt+Shift+R` 时直接读取此处内容并立即开录，开录后锁定展示，停录回到待机后自动清空。
  2. **截屏目标**：平铺列出 `自动`、检测到的各块物理显示器（如 `屏1·左(AOC)`、`屏2·右主(HKC)`）以及右侧 `[↻]` 刷新按钮。选 `自动` 时优先后台捕获腾讯会议窗口，窗口收起或黑屏时自动回退到系统主屏；选中某块物理屏幕时跳过窗口探测，固定截取该屏。待机、录制和暂停态都可以随时切换，录制中途切屏立即生效，不中断录音。每次切换会在目标屏幕四周闪现 1 秒亮蓝边框与顶部提示标签用于确认，闪框本身同样开启截屏隐身，不会进入关键帧。
  3. **收音模式与计数**：待机态（包含后台转写进行中）可点击 `🎧 双轨耳机` / `🔊 仅远端` 切换供下一场使用，与托盘菜单同步，仅在录制或暂停时禁用；右侧实时显示当前场次的抽帧与打标数量（`帧: X  标: Y`）。
  4. **后台状态**：单行同时展示当前场次的实时预解析进度与后台并发池摘要（如 `实时已解2片 | 并发(2)：10-00(转写), 11-30(压码)`）；仅单场后台任务时显示单场阶段，全部完成后显示最近一场的结果（`✓ ... 已推送纪要助手` / `✕ ... 转写失败`），均无任务时显示 `空闲`。
  5. **快捷入口**：`[📂 会议记录]` 打开记录目录，`[✕ 退出]` 安全退出托盘助手。若后台仍有未完成的压码或转写任务，点击退出会弹出二次确认框防止误中断；确认退出后，已落盘的原始录音、关键帧和已完成切片缓存仍保留在本地，可用 `transcribe` 命令续跑。
- **状态记忆与截屏隐身**：按住操作条状态区或空白处可拖动位置，松手后自动记录到项目根目录的 `.ui_state.json`（已加入 `.gitignore`），上次选中的截屏目标也会按显示器硬件 ID 一并保存。下次启动自动恢复位置与选屏；显示器变化导致浮条越界时回退主屏右上角，已保存的目标显示器断开时自动回退到 `自动`/主屏。默认开启 `overlay_exclude_from_capture = true`，在系统截屏、会议共享屏幕和本地自动抽帧中操作条会自动隐身；如需在录屏中保留浮条，可在 `config.toml` 的 `[capture]` 中设为 `false`。

### 全局快捷键

保留全部原生 Win32 全局快捷键，即使操作条收起到托盘也能正常触发：

| 快捷键 | 操作 | 说明 |
| --- | --- | --- |
| `Alt+Shift+R` | 开始 / 结束录制 | 待机时直接读取面板主题并立即开录（不弹窗）；录制或暂停时直接结束录制，后台切片转写并触发 Orca 生成纪要 |
| `Ctrl+Shift+M` | 重点打标截帧 | 立即截取当前会议画面并保存为 `*_MARK.webp`，转写时优先保留 |
| `Ctrl+Shift+P` | 暂停 / 继续录制 | 暂停计时、音轨写入和抽帧，中途离席时避免录进静音段 |

### 收音模式与托盘菜单

左键单击托盘图标（或选择右键菜单首项“显示 / 隐藏操作条”）可切换悬浮操作条显隐。

托盘右键菜单与展开面板同步显示收音模式，默认勾选“双轨耳机模式”，同时录制 WASAPI 默认播放设备回环和本地麦克风独立音轨。临时改用电脑外放开会时，在开始录制前切换为仅录远端音轨，避免麦克风收进音箱回声。

右键菜单还提供“开始/结束录制”、“重点打标截帧”、“暂停/继续录制”、“打开会议记录目录”和“退出托盘助手”。退出时如果仍在录制，程序会先停录并保存本地数据包，不丢失已有录音；如果后台队列仍有待封装或转写的场次，程序会先弹出二次确认框，避免意外中断整理进度。

## 查看与修订纪要

停录并完成转写后，若已在 `config.toml` 中配置 `[orca].automation_id`，工具会自动触发对应的 Orca Automation。Orca 也可配置定时 `precheck` 预检兜底，没有待处理数据包时直接跳过，不调模型。

生成的纪要保存在：

```text
.\records\<会议目录>\minutes.md
```

同目录保留压缩音轨、`frames/` 关键帧和 `timeline.md`，纪要同时推送到 Orca 左侧 `会议纪要助手` 的聊天窗口。看完文末的复核清单后，如果要替换说话人姓名或补充某段技术细节，直接在 `会议纪要助手` 对话里回复指令，让机器人同步改写 `minutes.md`。

## 补整理过往 MP4 录屏

导入过往 MP4 会议录屏并自动转写、触发纪要生成：

```powershell
.venv\Scripts\meeting-assistant.exe import-video ".\recordings\<文件名>.mp4" --title "会议主题" --transcribe --trigger-bot
```

`--title` 可省略，省略时会议目录按时间戳命名。

## 维护花名册、术语表与纪要模板

- `.\records\_config\glossary.md`：增补参会同事姓名、称呼以及项目模块和类名术语，转写与写纪要两步都会读取。
- `.\records\_config\templates\default.md`：默认纪要章节模板。

## 常用命令行与故障处理

### CLI 速查

以下命令均可通过 `.venv\Scripts\meeting-assistant.exe` 或 `.venv\Scripts\python.exe -m meeting_assistant.cli` 调用：

```powershell
# 启动系统托盘
.venv\Scripts\meeting-assistant.exe tray

# 托盘自检：注册热键、渲染浮窗并检查截屏隐身状态，1 秒后退出，可用于排查热键冲突
.venv\Scripts\meeting-assistant.exe tray --self-test

# 控制台实时录制（支持 m 打标 / p 暂停继续 / s 状态 / q 结束）
.venv\Scripts\meeting-assistant.exe record --title "需求评审"

# 定时录制 10 秒并跳过转写与触发
.venv\Scripts\meeting-assistant.exe record --duration 10 --no-transcribe --no-trigger

# 导入过往 MP4 录屏并转写、触发纪要生成
.venv\Scripts\meeting-assistant.exe import-video ".\recordings\<文件名>.mp4" --title "技术评审" --transcribe --trigger-bot

# 对已有会议目录执行或重跑转写（加 --force 忽略切片缓存全量重跑）
.venv\Scripts\meeting-assistant.exe transcribe ".\records\<会议目录>"

# 手动触发 Orca 会议纪要助手
.venv\Scripts\meeting-assistant.exe trigger-bot

# 查看待生成纪要的数据包（加 --json 输出 JSON）
.venv\Scripts\meeting-assistant.exe list-pending
.venv\Scripts\meeting-assistant.exe list-pending --json

# 预检是否存在待处理数据包（有则输出路径并退出 0，无则静默退出 1）
.venv\Scripts\meeting-assistant.exe precheck

# 原子认领最早一个待生成纪要的数据包并置为 generating_minutes（供 Orca 防撞单）
.venv\Scripts\meeting-assistant.exe claim-next
.venv\Scripts\meeting-assistant.exe claim-next --json
```

### 常见问题

- **网络波动导致转写中断**：直接对会议目录重跑 `transcribe`，已完成的切片会复用 `chunks/` 缓存断点续传（加 `--force` 才全量重跑）；完成后再执行 `trigger-bot`，或在重跑 `transcribe` 时直接加上 `--trigger-bot`。
- **快捷键与其他软件冲突**：修改 `config.toml` 中的 `hotkey_toggle`、`hotkey_mark` 或 `hotkey_pause`，保存后运行 `.venv\Scripts\meeting-assistant.exe tray --self-test`，检查三组热键是否全部注册成功。

### 配置文件与单测

- `config.toml`：配置目录路径（`records_root` 等）、ffmpeg/ffprobe 路径、默认截屏目标（`capture_target`）、抽帧参数、浮条截屏隐身开关（`overlay_exclude_from_capture`）、全局快捷键、Gemini 模型、切片与实时预解析参数（`chunk_duration_sec`、`live_transcribe_enabled`、`max_concurrent_meetings`、`global_max_api_concurrency`）和 Orca Automation ID。
- `.env`：存放 `GEMINI_API_KEY`，不提交到版本库。

```powershell
.venv\Scripts\python.exe -m pytest
```
