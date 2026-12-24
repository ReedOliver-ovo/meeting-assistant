[← 返回 README](../README.md)

# 本地语音增强与声纹标注工作台（可选）

默认配置下工具仅走云端多模态接口，不强制安装本地推理依赖。如需在转写阶段减少静音切片、解决跨切片说话人编号漂移、按声纹自动识别熟人姓名，或用本地中文 ASR 草稿与云端互校、离线兜底，可按需启用基于 `sherpa-onnx` 的本地语音增强模块（VAD + 声纹认人 + 本地中文 ASR）。

## 零依赖回退与空闲自动卸载

未开启 `local_speech.enabled`、未安装 `sherpa-onnx` 或本地模型未下载时，程序会自动回退到原有的纯云端转写与 `ffmpeg silencedetect` 流程；托盘常驻进程启动时也不会预加载任何本地模型，只在执行转写时按需加载，并在空闲超时后自动释放内存（默认 `idle_unload_sec = 300`）。

## 1. 安装可选依赖与下载模型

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

## 2. 团队声纹花名册管理

注册 5~15 秒清晰人声后，系统会在说话人分离阶段用 CAM++ 声纹自动匹配真名；同一人可多次追加样本以取均值提升稳定性。未录入花名册的发言人仍会通过跨切片声纹聚类统一编号（`发言人 1`、`发言人 2`……），并在画面出现姓名提示时自动跨片传播。

### 可视化声纹标注工作台

除了命令行，也可以在浏览器中打开本地声纹标注工作台管理团队声纹（仅监听 `127.0.0.1` 随机端口并附带会话令牌校验，点击时才按需启动）：

![团队声纹标注工作台](images/voice-studio.png)

- **三种打开方式**：点击悬浮操作条展开面板的 `[🎙 声纹库]`、点击托盘右键菜单「团队声纹标注工作台...」，或在终端运行 `.venv\Scripts\meeting-assistant.exe voices ui`（支持 `--port` 指定端口与 `--no-browser` 仅打印地址）。
- **导入会议与本地音视频**：可从顶栏选择已有会议目录，加载远端音轨并联动对应时间点的会议关键帧，同时根据已有的说话人分段与时间轴自动推荐每位发言人的纯净独白段；也可以通过系统文件框直接导入本地 MP4、MOV、MKV、WAV、MP3 等视频或音频文件（支持波形缩放、快捷键 `[` / `]` 设起止、`Space` 播放暂停、`L` 循环试听选区及自动检测人声）。
- **批量入库与即时试测**：在同一音视频时间轴上连续标记多位同事的独白区间，一次提取 CAM++ 声纹并写入花名册；选中任意片段点击「测测是谁」即可查看花名册 Top-5 相似度匹配结果。
- **花名册样本维护**：右侧花名册支持在线回听每条 `.wav` 样本、删除单条杂音样本并自动重算均值向量，或移除整人声纹档案。

### 命令行管理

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

## 3. 四档融合模式对比

在 `[local_speech]` 的 `asr_fusion_mode` 中配置默认模式，也可在命令行通过 `transcribe --fusion-mode <模式>` 临时覆写，方便对同一场历史会议做效果对比：

| 模式 | 本地推理内容 | 云端输入内容 | 适用场景 |
| --- | --- | --- | --- |
| `hybrid`（默认） | VAD + 声纹分离 + 本地中文 ASR 草稿 | 原音频 + 关键帧 + 本地中文草稿 + 声纹提示 | 中文准确率、英文技术词与画面互校兼顾，综合质量最高 |
| `local_asr_llm_vision` | VAD + 声纹分离 + 本地中文 ASR 草稿 | 仅文本草稿 + 关键帧（不上传音频） | 节省音频 Token 与带宽，仍保留屏幕代码/PPT 视觉纠错与 `screen_facts` |
| `local_only` | VAD + 声纹分离 + 本地中文 ASR | 无（零云端请求、无需配置 API Key） | 内网断网、隐私敏感或零 API 成本的纯本地转写 |
| `cloud_only` | 跳过本地 ASR（VAD 与声纹仍可按配置生效） | 原音频 + 关键帧 | 沿用原有纯云端转写链路 |

在 `hybrid` 与 `local_asr_llm_vision` 模式下默认开启 `offline_fallback = true`：若某切片云端请求超时或断网失败，会自动降级采用该窗的本地 ASR 结果落盘，不中断整场会议转写。

## 4. 四档本地中文 ASR 模型对比

可通过 `[local_speech].asr_preset` 或 `LOCAL_SPEECH_ASR_PRESET` 切换模型档位（均为 int8 量化，默认 4 线程 CPU 推理）：

| 档位（`asr_preset`） | 特点 | 适用场景 |
| --- | --- | --- |
| `firered-asr2-ctc`（默认） | 中英混合识别准确度高，会议口语与技术词表现均衡 | 推荐作为日常中文技术会议默认档位 |
| `sense-voice` | 体积轻量、推理速度快，支持中英粤日韩多语种与内置逆文本正则（ITN） | 轻量 CPU 机器、追求更快出稿速度 |
| `paraformer-zh` | 经典中文非自回归模型，普通话长句流畅稳定 | 以纯中文为主的常规会议 |
| `qwen3-asr` | 0.6B 参数模型，自动读取 `glossary.md` 注入专有术语热词 | 专有业务词、英文缩写密集且算力充裕的环境 |
