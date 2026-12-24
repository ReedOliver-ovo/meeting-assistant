[← 返回 README](../README.md)

# 在线 HTML 分享与自建静态发布（类 Granola 公开链接）

工具内置单页 HTML 渲染与高熵静态发布引擎，可把 `minutes.md` 转成单个自包含的 `minutes.html`，发给同事后直接用浏览器打开阅读，无需登录。

## 单页排版与交互特性

- 纸面阅读卡片与深浅主题：默认浅色纸面底色，自动感知系统深色偏好并记住手动切换状态。
- 顶部快捷工具栏：按 `##` 大纲自动生成章节锚点，支持一键复制原始 Markdown 和浏览器打印 / 导出 PDF。
- 纪要语义增强：自动渲染 Granola 两层树状结论列表、待办表格 `P0` / `P1` / `P2` 彩色优先级徽标、实施步骤编号卡片与待确认提示框；原始 HTML 标签与危险链接协议会被转义或过滤。
- 打标帧内联与灯箱：将人工重点打标帧（`*_MARK.webp`）等比压缩为 WebP 内联到单文件中，点击缩略图全屏放大查看，无打标帧或加 `--no-images` 时自动隐藏该区块。
- 防收录与高熵链接：页面内置 `noindex, nofollow, noarchive` 元标签，发布时生成 24 位 URL-safe 随机 ID（144-bit 熵）；重复发布同一会议目录会自动复用原 ID 原地覆盖，不产生失效旧链接。

## 本地渲染、发布与撤回命令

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

## `[publish]` 配置与 Nginx 静态站点示例

在 `config.toml` 中配置 `[publish]`（或在 `.env` 中通过 `PUBLISH_*` 覆写，详见 [配置详解](configuration.md)）。开启 `auto_publish = true` 后，本地直出 `minutes.md` 结束会自动尝试发布；若远端网络异常只打印告警，不影响已生成的 `minutes.md` 与 `done` 状态：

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
