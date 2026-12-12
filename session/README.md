# 预录音频多轮交互驱动（豆包 Seeduplex）

输入 WAV、独立标签 JSON、逐回复 WAV 及离线导出规范见 **[INPUT_OUTPUT_SPEC.md](INPUT_OUTPUT_SPEC.md)**。新版运行自动生成 `replies/index.json` 与每条回复的独立音频；已有运行可用 `export_replies.py` 离线补导出。

在同一个 WebSocket 会话中，按顺序发送 `data/session1/1.mp3` 至 `4.mp3`。录音按 20 ms 实时分帧，原始静音完整保留；接收模型输出与发送用户输入并行。每条录音内部可以同时包含提问、静音、打断、附和，不需要单独的打断文件。

使用用户指定的新版接口：

- 文档：https://docs.volcengine.com/docs/doubao-voice/end-to-end-real-time-voice-full-duplex-version?lang=zh
- 接入必读：https://docs.volcengine.com/docs/doubao-voice/access-must-read?lang=zh
- 地址：`wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue`
- JSON 文本帧；`X-Api-Key` 鉴权；默认模型 `1.2.6.1`。
- 输入：16 kHz / 单声道 / PCM16 小端；输出明确请求 24 kHz / PCM16，避免误读默认 Opus 或 PCM32。

## 快速运行（PowerShell）

已在 `_deps` 中准备当前 Windows/Python 3.12 环境的依赖。`run.ps1` 优先查找 `PYTHON_EXE`、项目虚拟环境、Codex 自带 Python，最后查找 PATH 中的 Python。

```powershell
Set-Location 'D:\学习\研究生学习\bench_v3\session'
# 不连接 API，检查四条录音的时长、候选语音区间。
.\run.ps1 -Inspect

Copy-Item .env.example .env
# 在本机编辑 .env，填写 DOUBAO_API_KEY；不要把密钥写入配置或提交 Git。
notepad .env
.\run.ps1

# 本地 WebSocket 模拟测试，不需要密钥，不调用豆包。
.\run.ps1 -Test
```

另提供 `smoke_test.py`：使用四条真实 MP3 和本机模拟 WebSocket 服务完成整场链路测试，输出目录以 `mock_` 开头，`summary.json` 的 `test_mode` 为 true。模拟服务只返回 440 Hz 测试音，不是豆包回答。运行方式为 `python smoke_test.py`（或使用 `PYTHON_EXE` 对应的 Python）。

也可使用自己的 Python >=3.10：

```powershell
python -m pip install -r requirements.txt
python driver.py --inspect
python driver.py --config session1.json
```

如果切换 Python 版本/平台，请安装 requirements.txt，并移走当前环境专用的 `_deps`（脚本会优先加载它）。音频解码使用 imageio-ffmpeg 自带 FFmpeg，也可用 `FFMPEG_EXE` 指定可执行文件。网络默认直连，不读取系统代理；若服务不可达，将正常报错并保存失败日志。

## 四条测试录音

解码后的时长分别为 2.68、1.88、4.60、3.04 秒。它们是短录音，并不是包含数秒等待和打断的 15 秒音轨。默认将它们作为四次用户发言，每次等待模型回答后继续。不会自动把文件中的短停顿标注为话轮结束，也不会自动合成或插入打断内容。

`audio_inspection.json` 保存了能量检测得到的候选发声区间。这些区间只是声学辅助信息，不能替代 normal / interrupt / backchannel 等人工标签。

## 两种编排方式

### 录音内部固定时间线，录音之间等待回答（默认）

`session1.json` 中每个 clip 的 `after` 为 `response_end`。一旦开始发送某个文件，就完整按时间推进，不会因模型输出、VAD 或语音段边界暂停该文件。

例如一条 15 秒的文件，1–3 秒为提问、3–9 秒静音、9–11 秒为打断、11–15 秒静音：第 9 秒必然开始发送文件里的打断语音。`after` 仅控制这个文件发送完后，什么时候进入下一个文件。

默认轮间等待条件：

1. 最近用户发声后观察到模型输出语音；
2. 最近用户发声后收到 `response.output_audio.done`，模型不再生成音频；
3. 虚拟播放队列已耗尽，并达到 `quiet_ms` 静音时间。

等待时持续上传 20 ms 静音包保活，不会停止上行，也不发送 `input_audio_buffer.commit` 强制模型判断用户说完。最大等待 `response_timeout_s` 秒；默认超时记录失败并停止，可配置 `timeout_action: "continue"` 继续下一条。由于无语义对齐，最近一次用户发声后的模型输出只作为回答候选。

### 全会话固定时间线

将 clip 的 `after` 改为 `fixed`，`gap_s` 设定固定轮间静音秒数；设为 0 即连续发送下一个文件。全会话只有一条长音轨时，配置一个 clip 即可，末尾用 `gap_s` 留出足够的观察窗口。

```json
{
  "id": "fixed_clip",
  "audio": "data/your_15_second_audio.wav",
  "after": "fixed",
  "gap_s": 10,
  "events": [
    {"id": "U1", "kind": "normal", "start_s": 1, "end_s": 3},
    {"id": "U2", "kind": "interrupt", "start_s": 9, "end_s": 11}
  ]
}
```

上面是配置片段示例，不是现有文件的真实标签。事件时间为当前文件内的秒数，不触发任何取消动作。也支持 `after: "silence"`：仅根据模型输出的能量、队列耗尽及静音阈值推断可接话，不要求服务端结束事件，可能把长句中停顿误判为结束。

## 日志与音频产物

每次运行建立独立 `outputs/<时间>_<随机ID>/`：

| 文件 | 内容 |
|---|---|
| `config.json` / `plan.json` | 本次配置、实际文件、时长及声学候选区间 |
| `events.jsonl` | 每个上行包的文件位置、音频时间、实际发送时间、调度落后量、事件 ID；全部服务端事件；文件和等待边界 |
| `user_sent.wav` | 按发送顺序保存的所有用户音频，包含轮间保活静音 |
| `user_timeline.wav` | 根据客户端实际发送时间对齐的用户音轨 |
| `agent_received.pcm` | 原始模型输出，24 kHz / PCM16 / 单声道，接收顺序拼接 |
| `audio_chunks.json` | 输出块接收时间、虚拟播放起止时间、原始字节位置与 response_id |
| `agent_timeline.wav` | 按接收时刻和 FIFO 队列重建的模型播放音轨，保留网络间隙 |
| `review_stereo.wav` | 对齐双声道复核音频：左用户、右模型；裁到实际观察结束时刻 |
| `annotations_actual.json` | 文件内标注映射到实际发送时刻后的会话时间 |
| `agent_speech_regions.json` | 模型输出的能量检测语音区间，裁到观察结束时刻 |
| `metrics.json` | 有人工标签时计算声学时延候选；无标签时 events 为空 |
| `summary.json` | 成功/失败、错误、发送漂移、剩余模型缓存、观测时长 |

时间采用 `perf_counter` 单调时钟，`t_wall_s` 相对于本次运行开始；另存输入采样时间 `stream_audio_s`。不能把模型原始 PCM 文件的位置当作会话时间，原始文件不包含接收间隙。

**本驱动默认无声卡播放，采用虚拟 FIFO 播放时间线。** 输出块在接收后按 24 kHz 排队消费，能用于无界面交互驱动和复核，但不是声卡硬件或用户耳端的真实延迟测量。报告中会明确写入 `virtual_fifo_no_flush`。程序不会依据用户发声主动清除输出缓存，避免替模型完成打断；服务端停止后已有缓存仍可能继续消费。若要评价实际客户端的清缓存策略，需要将真实播放器加入被测系统并另测。

## 时延候选与边界

- `normal`：标注结束后、下次标注用户事件开始前，寻找新的模型语音起点，得到回应时延候选。模型在用户结束时已讲话，则单独标记，不给负时延奖励。
- `interrupt`：先确认打断开始时模型确实在讲话；否则标记 `not_overlapping`。有效重叠时测量当前连续模型发声区间的结束时间，并标记是否在 2 秒内停止。观察窗口不足时标记 `censored`。
- `backchannel` / `vocal_tic` / `non_directed`：保留标签并标记需上下文复核，不凭简单时间相关性自动判对错。
- 基于短能量区间的“停止”可能只是自然停顿；需要听音确认。模型回应是否真的处理打断内容也需语义评审。这些候选结果不是 τ-Voice 或 FDB 官方复现分数。
- 文件最后一个不满 20 ms 的包仅补零，不裁剪原有静音、不自动调音量。调度落后超过 `max_send_lag_ms` 会中止，不会突发发送追赶，防止污染实时实验。
- 实时等待使用工作线程内的原生 `time.sleep`，不阻塞接收音频，也避免 Windows asyncio 粗粒度定时器造成持续漂移。推荐 Python >=3.11；Windows 运行期间临时请求 1 ms 定时精度，结束后恢复。
- API 调用失败不会自动重连或重放。这样可以避免把丢失上下文、重复输入的会话误当作同一次成功实验。

## 验证范围

本地测试覆盖 PCM 解码静音保留、输出队列时间线、有效/无效打断及观察截断、同连接多轮 JSON WebSocket、静音保活、发送节奏、无强制取消/判停、服务端错误及失败产物保存。

真实豆包运行需要你本机的 `DOUBAO_API_KEY` 和该模型的调用权限；未配置时会在连接前明确报错。不要将本地模拟测试当作真实豆包效果或时延结果。

## 离线构建 Benchmark 评测输入

从 `session` 目录执行。先选定已有运行和对应 ASR 批次。旧运行若缺少 `replies/index.json`，先用 `-ExportReplies` 导出回复。

```powershell
$run = '.\outputs\20261116_154344_207fc891'
.\run.ps1 -PrepareEvaluation $run -AsrBatch (Join-Path $run 'asr_20261117_150903_e4e20a')
```

该步骤读取已有产物，默认在运行目录生成 `evaluation_input.json`。可用 `-EvaluationOutput` 指定另一个已有目录中的文件路径。输出拒绝覆盖。省略 `-AsrBatch` 时仍整理交互和回复数据，转录状态为 `not_available`。

- `episode` 记录运行状态、是否为模拟运行、模型和播放口径。示例运行提前中止，只用于离线验证。
- `interaction` 保留时延候选和时间线。无人工确认的事件时，状态为 `no_labeled_events`。
- `replies` 给出原始回复、已观察音频、完整性标记、ASR 分句候选及相邻边界。用户片段与回复仍是时间候选关联。
- `sentence_boundaries` 使用原始回复 WAV 的时间轴，供后续读取连续边界音频。窗口各取最多 400 ms 的前句尾和后句头，保留中间的对齐间隙。`alignment_gap_s` 是 ASR 对齐间隙，测实际静音仍需检查原音频。相邻区间有重叠时标记 `overlapping_alignment`，窗口留空。
- 音频和来源路径相对于 `evaluation_input.json` 所在目录，Windows 跨盘路径保留绝对地址。句级时间戳以回复 WAV 起点为零，交互事件使用会话时间轴。

## 自然度评分

使用 SpeechMOS `v1.2.0` 提供的 UTMOS22 Strong 权重。运行环境需要匹配版本的 PyTorch 和 TorchAudio。以 Windows CPU 版为例，使用运行本项目的 Python，在 `session` 目录安装到本项目：

```powershell
python -m pip install --target .\_eval_deps torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\run.ps1 -ScoreNaturalness (Join-Path $run 'evaluation_input.json') -DiagnosticNaturalness
```

首次运行从 GitHub 获取模型实现和权重，保存在 `_model_cache/`。音频在本地读取和推理。默认输出为清单同目录的 `naturalness.json`，包含逐回复分数、句级诊断分数、排除原因和成功评分的回复数。Episode 均值只汇总成功评分的整条回复。当前短音频筛选初值为 1 秒，可通过 Python 入口的 `--min-duration` 调整。模拟运行会拒绝评分，提前中止的真实运行需要显式启用诊断模式，有完整性标记的回复仍会跳过。已完成的真实运行可直接使用 `-ScoreNaturalness`。

模型来源见 [UTMOS22 作者实现](https://github.com/sarulab-speech/UTMOS22) 和 [SpeechMOS v1.2.0](https://github.com/tarepan/SpeechMOS/tree/v1.2.0)。

## 跨轮音色一致性

```powershell
$completedRun = '.\outputs\20261116_171625_437b64ce'
.\run.ps1 -ScoreSpeaker (Join-Path $completedRun 'evaluation_input.json')
```

默认复用同级 `bench_v1/tools/speaker_drift` 的 ECAPA‑TDNN 基线、已缓存权重和 Python 3.11 环境。已有其他兼容环境时可传 `-SpeakerPython`。Python 入口 `score_speaker.py` 还支持指定 `--baseline` 和 `--model-dir`。权重从本地缓存加载。默认在清单同目录输出 `speaker_consistency.json`。

回复音频沿用原基线的 16 kHz 解码、Silero VAD、200 ms 最短静音设置和 1.5 秒有效语音门槛。每条有效回复提取一个向量，输出所有有效回复对的余弦相似度和相邻回复对的统计。有 ASR 边界时额外保留逐句向量供诊断。报告保存原始向量、覆盖率所需的回复数量、模型文件哈希和排除原因。相似度按连续值报告，身份判定阈值待校准。对提前中止的真实运行使用 `-DiagnosticSpeaker` 可分析其中完整的回复。

### 回复内音色一致性

同一条回复按 2.5 秒窗和 1 秒步长切分，尾窗可短于 2.5 秒。窗口复用有效语音时长门槛。`speaker_consistency.json` 保存原音频上的窗口时间、有效语音时长、所有有效窗口对的余弦值和重叠比例。重叠比例按共享时长除以较短窗口的时长计算。

`-BenchmarkRun` 将窗口结果交给逐回复 `timbre_turn` 评审。单独准备评审任务时，用 `-PrepareJudges` 的 `-JudgeArguments` 传入 `--speaker` 和对应的 `speaker_consistency.json`。每条回复有两个或更多有效窗口时，评价器试听原音频并结合两两相似度给出 1–5 分及回听位置。该项可以用 `--judge-task timbre_turn` 单独运行，仅凭当前回复及其声学证据即可评测。窗口不足时保留原因和空分数。报告在角色一致性的声音层面同时保留回复内音色结果和跨轮声音风格评分。

## 句内韵律和句间衔接的声学证据

使用运行项目的 Python 安装 NumPy 和 Parselmouth，在 `session` 目录执行：

```powershell
python -m pip install --target .\_eval_deps numpy praat-parselmouth==0.4.6
.\run.ps1 -ExtractAcoustics (Join-Path $run 'evaluation_input.json') -DiagnosticAcoustics
```

默认输出 `acoustic_features.json`，包括整轮和句级 F0、RMS、能量活动、句内停顿和按文本估计的语速，以及整轮 HNR、频谱倾斜和可定位的 F0/RMS 轨迹。适用时对相邻句输出原始回复音频窗口、能量估计的停顿、边缘 F0/能量及变化。边缘活动不足时，窗口最多从靠近句界的 400 ms 扩至各侧 1 秒。区间内有活动、句界重叠或边缘缺少有效活动时会保留原因。能量活动沿用采集器的 20 ms、−45 dBFS 口径，RMS 特征单独用 25 ms 分析帧和 10 ms 帧移计算。

语速在中文按汉字、英文按词计数，以 ASR 文本和可用的能量区域为基础。音节时长和句末延长需要音节级对齐。当前 JSON 提供主观韵律与句间衔接评分所需的证据。已完成的真实运行可省略 `-DiagnosticAcoustics`。

## 韵律、句间衔接、情感和角色评审

运行 `-PrepareJudges` 后，生成 `judge_inputs.json`。韵律按句准备，句间衔接按连续原音频窗口准备，保留两句之间的原始停顿。输入包括邻句文本、声学证据和可定位的轨迹。缺少分句、句界重叠和回复完整性问题均有对应状态。

句内韵律的 `frame_tracks` 随请求提交 F0 和 RMS。RMS 使用 25 ms 分析窗和 10 ms 帧移，F0 使用 Praat 原始自相关，75 Hz 基频下限对应约 40 ms 有效窗，每 10 ms 取一点。提交时每五帧取中位数，常规输出帧移为 50 ms。每条轨迹记录首帧中心和帧移，第 i 个值对应 `first_center_s + i × hop_s`。同时提交 `local_acoustics`，包含 500 ms 窗、250 ms 步长的局部摘要、逐段停顿和末尾 350 ms 的 F0 起点、峰值和终点。局部音节率只在有音节对齐时计算。保留的 `contours` 字段供旧格式读取，正式对比和人工校准按韵律证据版本区分原抽样轨迹和新版输入。

```powershell
.\run.ps1 -PrepareJudges (Join-Path $run 'evaluation_input.json') -JudgeArguments @('--diagnostic')
$judgeInputs = Join-Path $run 'judge_inputs.json'
$output = Join-Path $run 'judge_run_01'
.\run.ps1 -RunJudges $judgeInputs -JudgeArguments @('--live', '--task', 'prosody', '--output-dir', $output)
```

示例 `$run` 为前文的提前中止运行。对完成的运行，准备评审时省略 `--diagnostic`。可重复传入 `--task` 或用 `--task-id` 选具体条目。`--live` 会将所选评审音频和上下文发送到配置的接口。音频接口与文本接口分别读取 `.env` 中的 `AUDIO_JUDGE_*` 和 `TEXT_JUDGE_*`，均使用 `BASE_URL`、`MODEL`、`API_KEY` 三项。`BASE_URL` 是 OpenAI 兼容接口前缀，脚本附加 `/chat/completions`。Episode 级音频评审需要模型接受同一请求中的多条音频。适用型号和输入限制参见 [Model Studio 官方文档](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen-omni)。

如果已有人工或模型评分，可用 `--responses path/to/responses.json` 离线导入。文件是 `task_id` 到结果对象的映射。下面示例用于说明格式，实际时刻从 `judge_inputs.json` 的 `audio` 区间中选取。

```json
{
  "prosody/reply_0001/sentence_0001": {
    "status": "scored",
    "scores": {"prosody_naturalness": 4},
    "reason": "整体节奏流畅，尾音稍短。",
    "evidence": [
      {"metrics": ["prosody_naturalness"], "ref_id": "reply_0001", "start_s": 0.2, "end_s": 0.7, "observation": "这一段重音自然，音高变化与语义相符。"}
    ]
  }
}
```

每个评分项采用 1–5 整数，至少有一项证据支持。音频定位统一使用原回复 WAV 起点为零的秒数。跨轮音频评审引用至少两条回复。语义角色引用场景话轮 ID 和模型回复原文。无法形成判断时提交 `insufficient_evidence` 及理由。`report.json` 分任务汇总覆盖和子指标。每条任务结束时写入自己的结果文件。同一批次可用原参数加 `--resume` 读取进度。请求已经发出但结果未知时保留中断状态，明确重试时用新目录选定对应任务 ID。

### 联合情感与角色场景

用 `scenario.example.json` 作为模板，准备与 `turns[].user_text` 对应的用户录音并在采集配置里登记 `user_clip_id`。模板中的文本对应新的录音脚本。采集时用 `-Scenario` 指定场景文件，驱动保存文件哈希并把语义角色及声音角色设定传给待测模型。每轮预期情感、强度和允许变化保留在评审侧。

```powershell
.\run.ps1 -Config .\recorded.standard.json -Scenario .\scenario.json
# 按前文生成该运行的 evaluation_input.json 和 acoustic_features.json。
.\run.ps1 -PrepareJudges (Join-Path $run 'evaluation_input.json') -JudgeArguments @('--scenario', '.\scenario.json', '--turn-map', '.\turn-map.json')
```

根据 `turn-map.example.json` 填入真实 `episode_id`，试听确认每条映射，核验后设置 `verified: true`。缺少可信回复的轮次用 `reply_id: null` 记录。存在未映射的完整回复时，整场评审保留待核状态。联合评审须使用采集时登记的同一份场景。每轮评情感场景符合度、音频情感表现、文本音频匹配，以及角色声音符合度、声音风格和情境适应性。完成逐轮判断后，完整 Episode 评情感连贯性和声音风格稳定性，另外对完整对话统一运行一次语义角色文本评审。

角色评审使用三份专用 Prompt。逐轮声音角色评审接收声音角色档案、当前回复 WAV、当前轮和历史文本以及声学摘要，分别报告 `voice_fit`、`voice_style` 和 `context_adaptation`。跨轮声音评审按顺序接收整段回复 WAV 和逐轮结果，给一次 `voice_stability`，并定位明显漂移的轮次。语义角色评审接收角色档案及完整的用户与模型对话文本，给一次 `persona_adherence`，证据引用具体轮次的模型原话。预设音色用作背景，评分依据角色档案中实际可观察到的语言和声音表达。

### HumDial Task 3 分组评审

仓库内附 [HumDial Task 3 筛选版](../datasets/humdial_eibench_task3_screened_v1/README.md)。从仓库根目录使用 Python 3.11 或更高版本安装基础依赖并生成抽样清单。入口默认使用已检出的筛选版，从中英文的三轮和四轮场次各抽取 10 场。

```powershell
python -m pip install -r session/requirements.txt
$run = 'session/outputs/humdial_task3_screened_v1_run'
python session/run_humdial_task3.py --output-dir $run
```

从抽样清单开始采集时，将 `session/.env.example` 复制为 `session/.env` 并填写相应服务的密钥。视需要运行 `python session/run_humdial_task3.py --output-dir $run --model doubao` 和同一命令的 `--model qwen`。之后用 `evaluate_humdial_turns.py asr-zh` 和 `asr-en` 为回复转录，两者均传 `--root $run`。中文依赖 [FunASR 本地缓存](ASR_USAGE.md)，英文依赖 `evaluate_humdial_task3.py` 中的 `WHISPER` 路径下的 Whisper Large V3 权重，以及 PyTorch、TorchAudio、Transformers、Accelerate、NumPy 和 SciPy。音节或词级对齐还依赖含 MMS_FA 的 TorchAudio、缓存的对齐权重与 pypinyin，声学提取需要 NumPy 和 Parselmouth。若需要 ECAPA 和 UTMOS 指标，分别准备本页说明的基线和缓存，并运行 `evaluate_humdial_turns.py speaker` 与 `naturalness`。历史采集和评审产物保存在各自的运行目录。

将同一个 `$run` 传给分组评审。`prepare` 也会准备缺失的对齐产物。在线 `judge` 需要 `PROSODY_PILOT_API_KEY`。

```powershell
python session/evaluate_humdial_main.py prepare --root $run
python session/evaluate_humdial_main.py judge --root $run
python session/evaluate_humdial_main.py report --root $run
```

使用 `evaluate_humdial_main.py prepare` 生成 `main_pipeline_grouped_v4` 下的请求清单和报告。准备阶段复用已有的 ASR 对齐与声学产物。`judge` 发起评审请求，`report` 更新汇总。需要重跑失败子项时，为 `judge` 加 `--retry-failed`。同一请求中已保存的有效分数会保留。

每条回复发起三次请求，分别评整体韵律和句间衔接、单轮情感、声音角色符合度和回复内音色。每场发起一次跨轮音频评审，分别评情感连贯性、声音风格稳定性和音色一致性，再单独发起一次语义角色文本评审。跨轮音色会附上从现有 ECAPA 向量计算的有效回复对余弦相似度。单句回复的句间衔接记为不适用。

单轮情感评审根据当轮用户和助手原音、原话及此前对话判断。跨轮评审依据整场对话文本、助手原音及逐轮评审结果。评审请求不传入数据集的用户情绪标签，场景可省略该字段。新版评分独立写入 v4 目录，v3 评分保留供对照。

韵律按整条回复检查句内停顿、局部语速、句末语调、重音和机械感。模型给出各项通过、发现问题或证据不足，并为每个问题附回听区间和听感影响。程序从 5 起计，轻微问题扣 1 分，明确问题扣 2 分，最低 1 分。一组重叠的问题区间取其中最重的扣分。五项全部通过且有对应词句、时间区间和具体作用的亮点才给 5 分，正常流畅给 4 分。

句间衔接先听完整回复，再逐个句界评前句收束、实际停顿及后句起声，结合句尾和句首局部语速、语调、力度和语义关系。每处单独给出 1–5 分、理由、回听区间和问题类型。无法判断的句界保留理由，分数留空。程序校验每个句界恰好出现一次，按有效句界计算回复均分，并记录最差分、最差句界 ID 和评分覆盖率。逐处结果保存在场次的 `judgments/report.json`。

其他指标返回等级、理由和可回听区间或原话，由程序将等级映射为 1–5 分。表现良好为 4 分，5 分要求可回听或可引用的亮点及其具体作用。1–3 分对应严重妨碍、明显打断或反复影响、可定位的局部问题。证据不足时留空。报告包含评分协议、请求数和各项分布。

情感场景匹配和语义角色评审从当前请求列出的原话 ID 取证，程序还原引用。回复内音色评审选择一对已计算相似度的窗口 ID，程序补齐回听时间。旧格式的证据可按原话或窗口的时间边界唯一对应时也能使用。每次新请求在尝试记录中保存证据格式版本。

## 从一次采集生成完整的分项报告

采集后把运行目录交给 `-BenchmarkRun`。各阶段的原始结果、覆盖率和日志写入新的输出目录。

```powershell
$run = '.\outputs\20261116_154344_207fc891'
$batch = Join-Path $run 'asr_20261117_150903_e4e20a'
$benchmarkDir = Join-Path $run 'benchmark_diagnostic_01'
.\run.ps1 -BenchmarkRun $run -BenchmarkArguments @('--output-dir', $benchmarkDir, '--asr-batch', $batch, '--diagnostic')
```

该命令默认使用本地模型缓存和指定的已有 ASR 批次。可分别传 `--transcribe`、`--judge-live`、`--download-utmos` 启用实时 ASR、评审请求和 UTMOS 模型获取。已有人工或模型评审文件可用 `--judge-responses` 导入。完整采集省略 `--diagnostic`。联合情感与角色评审同时传 `--scenario` 和 `--turn-map`。

`benchmark_report.md` 适合快速核对，`benchmark_report.json` 提供分项指标、样本数与待评覆盖率。独立阶段失败时继续汇总其余可用结果，详情见 `logs/`。自动时延复用同级 `bench_1028` 的时延模块，可用 `--previous-bench` 指定位置。报告分别给出实际首包接收与虚拟 FIFO 首次有效发声，并按已核验标注与客户端 VAD 端点各自统计均值及 P50、P90、P95。用户与模型重叠由两条音轨上 20 ms 的能量活动区间求交。打断率要求有已核验标注、实际语音重叠和可判定的观察窗口。

## 人工标注与评价器一致性

先生成标注模板。两个或更多标注者各自填写 `results`，格式与离线评审结果相同。分歧可在 `adjudicated` 中提交复核结果。

```powershell
$judgeInputs = Join-Path $benchmarkDir 'judge_inputs.json'
$humanResults = Join-Path $benchmarkDir 'human_results.json'
.\run.ps1 -CalibrateJudges -CalibrationArguments @('--template', $judgeInputs, '--output', $humanResults)
# 完成独立标注与复核后执行。
$judgeReport = Join-Path $benchmarkDir 'judgments\report.json'
$reliability = Join-Path $benchmarkDir 'reliability.json'
.\run.ps1 -CalibrateJudges -CalibrationArguments @('--case', $judgeInputs, $judgeReport, $humanResults, '--output', $reliability)
```

校准支持重复传入 `--case`。每项有效参考分来自至少两份独立得分和一致意见，或来自独立标注后的复核结果。报告按划分、评价器、任务和子指标统计 Spearman 相关、二次加权 Kappa 和两向混合单次评分绝对一致性 ICC(A,1)。另报声音情绪类别的准确率和 Macro-F1。位置匹配使用同一评分项和同一来源，对音频用复核区间的时间 IoU，缺省阈值为 0.5，对文本用核验原文片段的精确匹配。样本太少或统计量不可定义时保留空值。相关计算定义见 [SciPy 的 Spearman 说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html) 和 [ICC(A,1) 定义与公式](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/)。

可用 `--reviewed-examples path/to/examples.jsonl` 导出有复核证据的 Omni 样本。选择 `train`、`dev` 或 `test` 后，脚本检查同一场景和同一源音频文件未跨划分。每条样本保留原始音频区间与哈希、文本上下文、声学证据、评分、理由及位置。诊断运行的标注可用于诊断校准。

## 对比多个待测配置

为每个待测配置登记模型 ID 和音色。对于同 ID 的不同部署，可额外登记 `endpoint`。用场景和 `trials` 定义计划网格，用 `runs` 登记已经生成的单场报告。报告路径相对计划文件所在目录。下面的示例中，配置 B 的报告尚未生成。

```json
{
  "schema_version": "1.0",
  "models": [
    {"id": "A", "model": "model-a-id", "voice": "voice-a"},
    {"id": "B", "model": "model-b-id", "voice": "voice-b"}
  ],
  "scenarios": [{"id": "support_presentation", "trials": 1}],
  "runs": [
    {"model_id": "A", "scenario_id": "support_presentation", "trial": 1, "report": "a/benchmark_report.json"}
  ]
}
```

```powershell
.\run.ps1 -CompareBenchmark .\suite.json -ComparisonOutputDir .\outputs\suite_comparison_01
```

比较前核对预录文件哈希、采集节奏、已核验事件和指标口径。诊断、中止及缺少报告的计划项保留在覆盖表中。每个子指标先对各模型共有的有效试验取场景内平均，再对场景等权汇总。跨场报告中的时延分位数是各场分位数的宏平均。离线导入的主观分只有登记同一条 `imported_judge_protocol` 标识时才参与对比。

## 导入外部对齐或人工复核句界

用回复 WAV 原始时间轴上的秒数填写对齐清单。生成 `audio_sha256` 时使用原 `reply_*.wav`。每条记录填写 `method` 和 `aligner`，其中 `method` 支持 `human_reviewed` 和 `forced_alignment`。例子中的时间仅用于说明结构。

```json
{
  "schema_version": "1.0",
  "episode_id": "actual_capture_directory_name",
  "replies": [
    {
      "reply_id": "reply_0001",
      "audio_sha256": "sha256-of-the-original-reply-wav",
      "method": "human_reviewed",
      "aligner": "Praat manual review",
      "sentences": [
        {"text": "你好。", "start_s": 0.1, "end_s": 0.6, "syllables": [
          {"text": "ni3", "start_s": 0.12, "end_s": 0.27},
          {"text": "hao3", "start_s": 0.28, "end_s": 0.58}
        ]}
      ]
    }
  ]
}
```

可将 `sentences` 替换成 `textgrid` 文件路径，使用 `sentence_tier` 指定句子区间层，默认名为 `sentences`。有明确音节标注时，用 `syllable_tier` 指定音节区间层。MFA 的词和音素层适合作为对齐基础，句子和音节层需要按文本映射和复核。[Praat TextGrid](https://praat.org/manual/TextGrid.html) · [MFA 中文对齐示例](https://montreal-forced-aligner.readthedocs.io/en/v3.3.6/first_steps/alignment_example.html)

```powershell
$alignedBenchmarkDir = Join-Path $run 'benchmark_aligned_01'
.\run.ps1 -BenchmarkRun $run -BenchmarkArguments @('--output-dir', $alignedBenchmarkDir, '--asr-batch', $batch, '--alignment', '.\alignment.json', '--diagnostic')
```

对齐产物在 `aligned_transcripts/`，匹配的回复从原音频按样本切片，其余回复沿用已有 ASR 批次。该批次也可以单独作为 `-PrepareEvaluation -AsrBatch` 的输入。有音节层的句子报告音节时长、变异系数、音节语速、局部 F0 和 RMS，以及末音节时长比，并为句间衔接提供边界两侧的音节时长。
