[← 返回 README](../README.md)

# 历史 MP4 导入、全部 CLI 速查与 FAQ

所有命令均可通过 `.venv\Scripts\meeting-assistant.exe` 或 `.venv\Scripts\python.exe -m meeting_assistant.cli` 调用。

## 补整理过往 MP4 录屏与本地重生成纪要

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

## 全部 CLI 命令速查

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

## 常见问题

- **网络波动导致转写中断**：直接对会议目录重跑 `transcribe`，已完成的切片会复用 `chunks/` 缓存断点续传（加 `--force` 才全量重跑）；重跑时可一并附带 `--minutes`（本地直出）或 `--trigger-bot`（可选 Orca）。
- **如何在本地直出与 Orca 联动之间切换**：在 `config.toml` 的 `[minutes]` 节调整 `mode`：默认 `"auto"`（有 `orca.automation_id` 且 `auto_trigger = true` 走 Orca，否则走本地直出）；也可显式固定为 `"local"`、`"orca"` 或 `"none"`（仅转写不生成纪要）。
- **快捷键与其他软件冲突**：修改 `config.toml` 中 `[capture]` 的 `hotkey_toggle`、`hotkey_mark` 或 `hotkey_pause`，保存后执行 `.venv\Scripts\meeting-assistant.exe tray --self-test`，确认三组热键均注册成功。

## 配置文件与单元测试

- `config.toml`：管理目录路径（`[paths]`）、录音抽帧与热键（`[capture]`）、默认模型协议与网关（`[llm]`）、转写切片与并发参数（`[transcribe]`）、本地纪要交付与关键帧上限（`[minutes]`）、可选 Orca 配置（`[orca]`）、在线 HTML 发布配置（`[publish]`）及可选本地语音引擎配置（`[local_speech]`）。完整注释见 [`config.example.toml`](../config.example.toml)。
- `.env`：存放 API 密钥与常用模型覆写项，完整说明见 [`.env.example`](../.env.example) 与 [配置详解](configuration.md)。

运行单元测试：

```powershell
.venv\Scripts\python.exe -m pytest
```
