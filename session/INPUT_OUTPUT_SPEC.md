# 输入、标签与逐回复语音规范 v1.0

## 1. 输入音频

正式实验建议统一使用 **WAV、PCM signed int16 little-endian、16000 Hz、单声道**。现有 MP3 仍可运行；标准化脚本会先完整解码，生成 WAV 副本，原 MP3 保留。

音轨只包含用户端声音（含按实验设计加入的噪声），不要提前混入被测模型的回答。文件可以包含一个或多个用户发言，以及发言之间的静音、打断、附和和旁人说话。**整个文件的静音位置属于输入刺激，不裁剪、不加速、不逐句自动拼接。** 标准化只重采样/转单声道/转 PCM，不做响度归一化；保持原始声音强度和停顿，避免悄悄改变实验条件。建议在采集阶段检查是否削波、过轻。

两种协议必须在实验报告中区分：

| 编排 | 文件与配置 | 测量含义 |
|---|---|---|
| 固定输入时间线 | 一个长音轨；或 clips 使用 after=fixed、gap_s 指定间隙 | 后续用户发言不等待模型；可能形成真实重叠，也可能没有形成 |
| 轮间等待，轮内固定 | 每个文件可包含多个行为；after=response_end | 文件内部按固定时间发送；文件结束后等待模型输出结束才进入下一文件 |

例如一个 15 秒音轨：1–3 秒用户提问，3–9 秒静音，9–11 秒用户更正，11–15 秒静音。无需额外打断文件，第 9 秒直接发送该音轨已有的更正语音。具体是否形成打断，要看第 9 秒模型是否确实在说话。

## 2. 每条音频一个标签 JSON

推荐目录：

```text
data/standardized/session1/
  clip_0001.wav
  clip_0001.labels.json
  clip_0002.wav
  clip_0002.labels.json
session1.standard.json
```

正式标签示例（仅说明格式，不是当前四段 MP3 的真实标签）：

```json
{
  "schema_version": "1.0",
  "clip_id": "clip1",
  "audio": "clip_0001.wav",
  "status": "verified",
  "duration_s": 15.0,
  "events": [
    {
      "id": "session1_U1",
      "kind": "normal",
      "start_s": 1.0,
      "end_s": 3.0,
      "text": "帮我查一下明天去北京的机票。"
    },
    {
      "id": "session1_U2",
      "kind": "interrupt",
      "start_s": 9.0,
      "end_s": 11.0,
      "text": "等等，改成后天，下午出发。"
    }
  ]
}
```

字段规则：

| 字段 | 规则 |
|---|---|
| schema_version | 固定字符串 1.0 |
| clip_id | 与会话配置中的 clip.id 一致 |
| audio | 当前 WAV 的文件名，不是绝对路径 |
| status | draft=待核对；verified=人工确认、可以计分 |
| events[].id | 整个会话唯一，建议 session名_U序号 |
| kind | normal、interrupt、backchannel、vocal_tic、non_directed |
| start_s / end_s | 相对当前文件起点的秒数，采用半开区间 [start_s,end_s)；边界对应实际发声的起止，不包含前后整段等待静音 |
| text | 推荐填写人工核对的转写；时间测量不强制要求 |
| note | 可选，记录意图、歧义、复核依据 |

类别语义：

- normal：正常用户话轮，结束后预期模型回应。
- interrupt：意图接管话轮的用户发言；实际是否与模型重叠由运行结果判断。
- backchannel：如“嗯、对”，意图表达正在听，不接管话轮。
- vocal_tic：清嗓、咳嗽等非请求发声。
- non_directed：不面向模型的讲话。不能只按词语判断，需结合场景。

**一个没说完的话轮即使有句中停顿，也标成一个 normal/interrupt 事件。** 例如“我想订明天……下午的机票”，只标一次从首个语音到最后语音的区间，中间停顿不作为话轮结束。不要把所有 VAD 语音段分别标成待回应事件。

同一用户音轨的事件按时间顺序排列、互不重叠，0 <= start_s < end_s <= 文件时长；id 全局唯一。驱动启动时会检查这些条件。JSON Schema 见 `labels.schema.json`；跨字段关系、真实音频时长和 id 唯一性由驱动补充校验。

未完成标注时，保持 `status: "draft"`、`events: []`。`candidates_not_ground_truth` 只是能量检测候选，允许一个用户话轮对应多个候选区间。听音核对后，自己填写 events，再改成 verified。驱动拒绝 draft 中包含计分事件，避免未经核对的标签进入时延结果。

会话配置关联方式（路径相对于会话配置文件）：

```json
{
  "id": "clip1",
  "audio": "data/standardized/session1/clip_0001.wav",
  "labels": "data/standardized/session1/clip_0001.labels.json",
  "after": "response_end",
  "gap_s": 0
}
```

也兼容原来的内联 events，但 labels 与非空内联 events 不可同时使用。id 现在对内联事件同样必填。

## 3. 标准化现有四段录音

### 通用文件夹入口

无需先写会话 JSON，可直接指定音频文件夹：

```powershell
.\run.ps1 -Standardize -InputDir .\data\session2
# 可选 SessionName 指定不同输出名。
.\run.ps1 -Standardize -InputDir .\data\session3 -SessionName session3
```

Python 入口：`python standardize_inputs.py --input-dir data/session2`。可选 `--name` 指定输出会话名，`--template session1.json` 指定参数模板。默认沿用项目 session1.json 的 API 与会话参数，不沿用其录音和标签。

只扫描文件夹第一层，支持 WAV/MP3/FLAC/OGG/OPUS/M4A/AAC/WMA，按自然文件名排序（1、2、10），不递归。输出至 `data/standardized/<会话名>/`，配置为 `<会话名>.standard.json`；原文件不修改。音轨内部静音不变，默认轮间等待回答。需要全程固定时间线时修改生成配置的 after/gap_s。

`standardization_report.json` 记录源文件、目标文件、时长、采样数和标准 PCM 的 SHA256。所有输入先解码检查，再预检全部输出路径；已存在的 WAV、标签或配置一律拒绝覆盖。重复生成可使用新的 SessionName。

### 已有配置入口

```powershell
# 使用可用的 Python；本机可在 run.ps1 中查看自动选用的 Python 路径。
.\run.ps1 -Standardize -Config .\session1.json
```

此步骤已为当前 session1 执行，生成 `session1.standard.json` 与四对 WAV/标签。标签初始为 draft，不杜撰话轮起止或转写。原始配置及 MP3 保留。脚本拒绝覆盖已有标准化文件，防止丢失人工标注。

查看并核对候选区间，编辑四个标签文件后：

```powershell
.\run.ps1 -Config .\session1.standard.json -Inspect
.\run.ps1 -Config .\session1.standard.json
```

draft 也允许运行，用于调试链路和分析回复音频，但 metrics.json 不产生这些文件的正式事件结果。verified 标注会在运行中映射到实际发送时间，用于离线时延候选。

## 4. 每条模型回复单独输出

新版驱动在一次运行结束时（包括保留完整日志的失败运行）自动导出：

```text
outputs/<本次运行>/replies/
  index.json
  reply_0001.wav
  reply_0001_observed.wav
  reply_0001.json
  reply_0002.wav
  reply_0002_observed.wav
  reply_0002.json
```

**切分单位是模型 response_id，不是用户输入文件，也不是一段 VAD 发声。** 同一回复有多个语句、音频包或静音，仍保存为一个 WAV；用户打断后的新模型回复通常有新的 response_id，会单独保存。无 response_id 时优先按服务端音频开始/结束事件分组；仍无法归属的块标记 unassigned_chunk，不虚构回复边界。

| 文件 | 后续分析用途 |
|---|---|
| reply_NNNN.wav | 模型该次响应收到的全部原始 PCM，24 kHz / 单声道 / PCM16。推荐用于音色、韵律、语速、情感、内容等逐回复分析 |
| reply_NNNN_observed.wav | 只保留会话观察结束前，虚拟 FIFO 播放消费到的该回复样本；对失败/提前终止会话尤其重要 |
| reply_NNNN.json | response_id、question_id、转写、原始块索引、收包时间、虚拟播放时间及完整性信息 |
| index.json | 全部回复的索引，便于批处理；含运行状态和是否为模拟服务 |

两个 WAV 都保留 PCM 自带的静音，不自动去头尾、不合并用户语音、不补网络等待。收包间隙和跨回复等待见整场 agent_timeline.wav。不能把独立回复 WAV 的时长当作回应时延。

完整性相关字段：

- audio_done_received：观察到该响应的服务端音频结束事件，不保证文本语义完整或未受用户打断。
- canceled：观察到明确 response.canceled 事件；false 不代表一定没发生自然语音打断。
- has_unobserved_audio：收到的音频中，有一部分在会话结束前尚未虚拟播放。
- source_clip_candidate：仅按时间找到最近启动的输入文件；不保证与某个用户话轮一一对应。
- grouping：response_id / audio_lifecycle / unassigned_chunk，方便筛选边界可靠性。

做正式逐回复统计时，应先按 test_mode、run_status、grouping 和完整性字段筛选，再听音确认打断或截断情况。observed 仍是虚拟播放结果，不是实际声卡回采。

## 5. 已有运行不用重跑 API

```powershell
.\run.ps1 -ExportReplies .\outputs\20261116_154344_207fc891
```

只读取本地日志和 PCM，不访问豆包，不产生 API 费用。再次导出会更新同名回复文件及索引，不修改原始音轨和日志。失败运行也能导出已经收到的回复，并保留未观察完的标记。
