# 模型回复转录、时间戳与句子音频

脚本 `transcribe_replies.py` 调用用户提供的接口 `https://agi.tongji.edu.cn/nonstandard/asr/whisper`，以 multipart 上传 `model=Whisper` 和 file，Authorization 使用 Bearer。密钥使用独立环境变量 **TONGJI_ASR_API_KEY**，请在项目 `.env` 中增加该行并填写，不能直接使用豆包密钥。

```powershell
cd 'D:\学习\研究生学习\bench_v3\session'
# 编辑 .env，增加 TONGJI_ASR_API_KEY=实际密钥
notepad .env
# 整场运行：自动读取 replies/index.json，默认上传完整回复，不重复上传 observed 版本
.\run.ps1 -Transcribe .\outputs\20261116_154344_207fc891
# 或单条回复
.\run.ps1 -Transcribe .\outputs\20261116_154344_207fc891\replies\reply_0001.wav
```

默认除 model/file 外，尝试附加 response_format=verbose_json，以及 timestamp_granularities[]=word 和 segment。这些是请求时间戳的可选字段，**尚未确认该自定义 API 支持**。如果返回参数不支持错误，可使用 `-AsrBasic`，仅发送原始 curl 的 model/file 字段。不会自动重试上传，避免重复请求。接口只返回纯文本时，脚本保存转写，但不会伪造时间戳或按字数推算句子位置。

每批生成独立 asr_<时间>_<随机ID> 目录，每条回复保存：

- raw_response.json：API 原始 JSON（非 JSON 结果会包装为 text）。
- transcript.json：全文、原始分段、词级时间、句子/分段候选及切片路径。
- transcript.txt：全文。
- sentences.csv：id、start_s、end_s、text、boundary_method、audio。
- sentence_0001.wav 等：24 kHz / mono / PCM16 的候选句子或原始 ASR 段音频。
- 批次 index.json：每条是否成功、是否有时间戳、输出目录；失败保留 error.json，其余回复继续处理。

支持 Whisper 常见 text / segments[{start,end,text}] / words[{start,end,word}]，以及 data/result/transcription 包装；支持 segments 内 words。start/end 的单位必须是秒。其他结构会保留原始结果并报错，供适配，不会擅自将毫秒解释为秒。

**所有时间戳以当前回复 WAV 起点为零，不是整个会话起点。** 回复 WAV 是按音频块拼接的，可能没有网络等待间隙，所以也不能直接加一个会话偏移就认为获得准确全场时间。若要映射整场时间，需要结合每条 reply_NNNN.json 的 chunks 做分段映射。

有词级时间时按句末标点聚合，起止取首词和末词时间。标点与缩写可能导致误切，需要复核。只有 ASR 段级时间时，按句末标点聚合相邻段，段内部的句界仍需进一步对齐。纯文本响应标记为 `text_only_no_timestamps`，此时没有音频切片。

Python 入口提供更多选项：

```powershell
python transcribe_replies.py <音频或运行目录> --no-cut --timeout 180
python transcribe_replies.py <音频> --response-json <已保存的raw_response.json>
```

第二条完全离线，可在不重新请求接口的情况下重新生成区间和切片。输出目录默认新建，不覆盖原始回复。逐句分析前建议听音复核 ASR 边界，尤其是短句、尾音、长静音及被打断的回复。
