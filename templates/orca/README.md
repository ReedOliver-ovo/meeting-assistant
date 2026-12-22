# Orca Bot 联动接入指南（可选增强）

> **Orca 联动完全可选。** 不安装或不使用 Orca 时，只需在项目根目录 `.env` 中配置大模型密钥，工具就会在录制或转写结束后自动调用本地大模型直接生成 `minutes.md`（默认 `[minutes].mode = "auto"`）。

如果本机已经安装了 Orca，可以按本指南接入专属 Bot 与 Automation，获得三项额外体验：

1. **长上下文视觉精加工**：由 Orca Bot 直接阅读完整 `timeline.md`、人工打标帧和代表性关键帧，结合术语表做交叉核实与去套话润色。
2. **聊天窗主动推送**：散会转写完成后自动把成稿推送到 Bot 聊天窗，省去手动翻找目录。
3. **会后对话式修订**：在聊天窗里直接回复“把 Speaker 2 改成李明”“补充一条 P1 待办”等指令，Bot 会原地改写对应目录下的 `minutes.md` 并同步落盘。

## 套件文件说明

| 文件 | 用途 | 目标位置 / 使用方式 |
| --- | --- | --- |
| [`minutes-template.default.md`](minutes-template.default.md) | 标准五节会议纪要骨架（本地直出与 Orca 通用） | 复制到 `<RECORDS_ROOT>\_config\templates\default.md` |
| [`glossary.example.md`](glossary.example.md) | 参会人员花名册与专有术语表示例 | 复制到 `<RECORDS_ROOT>\_config\glossary.md` |
| [`bot-soul.md`](bot-soul.md) | Orca 专属 Bot 的角色设定模板 | 粘贴到 Orca 新建 Bot 的角色设定（`SOUL.md`） |
| [`automation-prompt.md`](automation-prompt.md) | Orca Automation 执行提示词（已避开英文直双引号，适配 PowerShell 传参） | 创建 Automation 时读取并替换占位符后传入 |

> 下文示例中的 `<PROJECT_DIR>` 表示项目根目录（如 `D:\meeting-assistant`），`<RECORDS_ROOT>` 表示会议记录输出目录（如 `D:\meeting-records`），请按本机实际路径替换。

## 4 步完成接入

### 第 1 步：初始化共享纪要模板与术语表

在 PowerShell 中将默认模板与术语表示例复制到 `<RECORDS_ROOT>\_config\`：

```powershell
$RecordsRoot = "D:\meeting-records"
New-Item -ItemType Directory -Force -Path "$RecordsRoot\_config\templates" | Out-Null
Copy-Item "templates\orca\minutes-template.default.md" "$RecordsRoot\_config\templates\default.md"
Copy-Item "templates\orca\glossary.example.md" "$RecordsRoot\_config\glossary.md"
```

按实际团队成员与项目专有名词编辑 `<RECORDS_ROOT>\_config\glossary.md`。如 `config.toml` 中修改了 `records_root`，请同步确认 `[paths]` 下的 `glossary_path` 和 `template_path` 指向对应路径。

### 第 2 步：在 Orca 中创建专属 Bot

1. 打开 Orca，新建一个 Bot（建议命名为 `会议纪要助手`）。
2. 将 [`bot-soul.md`](bot-soul.md) 的内容填入该 Bot 的角色设定（`SOUL.md`），并将其中的 `<RECORDS_ROOT>` 替换为本机记录目录路径。
3. 为该 Bot 关联工作目录 `<RECORDS_ROOT>`（确保它有权限读取会议数据包并写入 `minutes.md` 与 `status.json`）。

### 第 3 步：创建 Orca Automation（定时预检兜底 + 散会即时触发）

在项目根目录的 PowerShell 中读取 `templates\orca\automation-prompt.md`，替换 `<PROJECT_DIR>` 与 `<RECORDS_ROOT>` 占位符后创建 Automation：

```powershell
$ProjectDir  = "D:\meeting-assistant"
$RecordsRoot = "D:\meeting-records"

$Prompt = (Get-Content "$ProjectDir\templates\orca\automation-prompt.md" -Raw -Encoding UTF8) `
    .Replace("<PROJECT_DIR>", $ProjectDir) `
    .Replace("<RECORDS_ROOT>", $RecordsRoot)

orca automations create `
    --name "会议纪要自动生成" `
    --bot "会议纪要助手" `
    --runs-in chat `
    --results-to chat `
    --trigger "*/15 * * * *" `
    --precheck "$ProjectDir\.venv\Scripts\meeting-assistant.exe precheck" `
    --prompt $Prompt
```

说明：
- `--precheck` 会在每次 15 分钟定时检查前先探测是否存在 `ready_for_minutes` 数据包；无待处理数据时返回退出码 `1`，Orca 直接跳过，不消耗模型调用。
- `automation-prompt.md` 全文使用中文弯引号与反引号，避免 Windows PowerShell 传参给 `orca.exe` 时英文直双引号被剥离。
- 创建成功后记下命令行输出的 Automation ID。

### 第 4 步：回填 `config.toml` 并端到端验收

1. 打开项目根目录的 `config.toml`，保持 `[minutes].mode = "auto"`，在 `[orca]` 节回填第 3 步得到的 Automation ID：

   ```toml
   [minutes]
   mode = "auto"

   [orca]
   automation_id = "<你的 Automation ID>"
   auto_trigger = true
   ```

   当 `mode = "auto"` 且已填写 `automation_id`（同时 `auto_trigger = true`）时，录制转写结束后会自动切换为触发 Orca Bot；如需随时切回纯本地直出模式，将 `mode` 改为 `"local"` 或清空 `automation_id` 即可。

2. 按顺序执行以下命令完成端到端验收：

   ```powershell
   # 1) 检查是否存在待生成纪要的数据包（有则打印路径并退出 0，无则静默退出 1）
   .venv\Scripts\meeting-assistant.exe precheck

   # 2) 验证跨进程原子认领命令输出格式（无待处理时返回 null）
   .venv\Scripts\meeting-assistant.exe claim-next --json

   # 3) 手动触发一次 Orca Automation，检查聊天窗是否收到推送及 minutes.md 是否落盘
   .venv\Scripts\meeting-assistant.exe trigger-bot
   ```

> 提示：测试 `claim-next --json` 时如果正好认领了一个真实待处理数据包，其 `status.json` 的 `stage` 会变为 `generating_minutes`；若只想查看队列而不改变状态，优先使用 `.venv\Scripts\meeting-assistant.exe list-pending --json`。

## 可选：联动在线 HTML 分享链接

如果在 `config.toml` 的 `[publish]`（或 `.env` 的 `PUBLISH_*`）中配置了静态服务器信息，Automation 会在写入 `minutes.md` 并更新 `status.json` 后自动执行 `publish <bundle_dir> --json`，并在聊天窗推送时将在线链接置顶。

会后在聊天窗里回复修订指令时，Bot 原地更新 `minutes.md` 后会再次调用 `publish` 复用同一个 `share_id` 覆盖远端页面，分享链接保持不变。未配置 `[publish]` 时该步骤自动跳过，只输出本地文件链接。
