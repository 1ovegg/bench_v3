# 更新日志（CHANGELOG）

本文件记录语音大模型 Benchmark 项目的核心迭代、问题修复与验证结果。

---

## 2026-12-03

### 逐回复音色一致性评审

- 在声音角色评测中新增 `timbre_turn`，评价同一条回复内部的音色连贯性。每条回复从原 WAV 起点按 **2.5 秒窗口、1 秒步长**切分。对至少含 **1.5 秒有效语音**的窗口提取 ECAPA-TDNN 说话人向量，计算所有有效窗口对的余弦相似度，并保存窗口起止时间与重叠比例。滑窗适用于有句界和无句界的回复。 [滑窗提取](session/score_speaker.py)
- Audio LLM 接收整条回复 WAV、声学摘要和窗口比较数据，按 `timbre_turn_v1` 提示词先试听、再用相似度辅助复核，给出 `timbre_consistency` 的 1–5 分、理由和回听位置。程序校验引用的窗口对和音频区间。有效窗口不足两段时，报告记录原因并留空分数。 [任务准备](session/prepare_judges.py) · [Prompt 与校验](session/run_judges.py)
- 主线评测自动接入滑窗结果，可用 `--judge-task timbre_turn` 单独评分。单场报告新增「角色一致性中的回复内音色」章节。`speaker_consistency.json` 保存窗口和两两相似度，`judgments/report.json` 保存评分与证据。 [运行说明](session/README.md#回复内音色一致性)

#### 验证结果

- 复用校园展览场景的 7 条豆包回复，由 `qwen3.5-omni-plus` 逐条评审，7 条均取得有效评分，均为 5/5。只有一句话的 `reply_0002` 得到 **10 个有效窗口、45 对相似度**。本次复评验证了逐回复评分链路，换声检出率仍需通过已知换声位置的样本验证。 [单场报告](session/outputs/exhibition_rehearsal_07_20261203/timbre_window_evaluation/benchmark_report.md) · [评审明细](session/outputs/exhibition_rehearsal_07_20261203/timbre_window_evaluation/judgments/report.json)
- 15 项相关测试通过，覆盖两两计算、短回复、评审输入和窗口引用校验。全量测试中，旧韵律测试的 10 ms 预期与当前 50 ms 配置不一致，本机回环用例未跑完。

---

## 2026-12-02

### 3. 本地中文 FunASR 转录后端接入（[transcribe_funasr.py](session/transcribe_funasr.py)、[transcribe_replies.py](session/transcribe_replies.py)、[run_benchmark.py](session/run_benchmark.py)）
- **改动内容**：
  - 创建独立隔离虚拟环境 `session/.venv_funasr`（Python 3.11 + PyTorch CPU + `funasr 1.4.29` + `modelscope 1.40.3`），并将 `paraformer-zh`、`fsmn-vad`、`ct-punc` 权重缓存至 `session/_model_cache/modelscope`，同时将该虚拟环境目录加入 [session/.gitignore](session/.gitignore)。
  - 新增 `transcribe_funasr.py`：支持本地离线加载缓存权重，输出与 Whisper 兼容的字级 `raw_response.json` 并复用 `transcribe_replies.process()` 生成标准 `asr_*` 批次产物。
  - 在 `transcribe_replies.py` 中新增 `--backend {whisper_api,funasr}`（及 `--offline`、`--funasr-python`）路由，并内置 `merge_zero_length_items()` 处理 Whisper 零时长标点词；在 `run_benchmark.py` 中新增 `--transcribe-backend {whisper_api,funasr}` 与 `--download-funasr`。
- **验证结果**：
  - 使用 `transcribe_replies.py --backend funasr --offline` 对 [tts_role_e2e_20261202](session/outputs/tts_role_e2e_20261202) 4 条真实中文回复进行离线转录测试，全部 4 条均为 `timestamped`（CPU RTF 约 `0.146–0.199`），完整保留了此前 Whisper `words` 丢失的句首「别」字，且自动输出中文数词（「十分钟」「两分钟」）与句末标点。
  - 使用 `transcribe_replies.py --backend funasr --offline` 对最新评测 [qwen_tts_interview_20261202](session/outputs/qwen_tts_interview_20261202) 的 4 条真实回复进行字/词级时间戳转录与分句测试，全部 4 条返回 `timestamped`（共 33 / 58 / 65 / 18 个字级时间戳，零漏字、零零时长词）；其中 `reply_0003` 将 `+` 与 `1-2` 准确转写为「加」「一到二」，并通过 `ct-punc` 恢复的句号按 `word_punctuation` 切分为 2 句（`0.13–2.79s` 与 `3.13–13.585s`，中间保留 `0.34s` 句间停顿），补充了此前缺失的 `transition` 句间边界。

### 1. 中文音节强制对齐完善（[align_syllables.py](session/align_syllables.py)）
- **问题背景**：在 [tts_role_e2e_20261202](session/outputs/tts_role_e2e_20261202) 端到端实测中，存在两类问题：
  1. 阿拉伯数字按单字逐位映射（如 `10分钟` 被拆成 `yi` + `ling`），与实际口语读音（`shi`）不符；
  2. 本地 Whisper `words` 词级时间戳在 `reply_0002` 句首丢失了「别」字，且含同音错字（`捋捋` → `屡屡`），直接对齐污染了下游边界与音节特征。
- **修复内容**：
  - 新增 `number_to_chinese_chars()`，在 `text_to_align_units()` 中将整数、小数、4 位年份（如 `2026年`）及量词前独立数字 `"2"`（如 `2分钟` → `两分钟`）规范化为中文口语读音音节。
  - 新增 `reconcile_unit_texts()` 并在 `align_run()` 中优先使用采集产物 `replies/index.json` 的模型原生文本（其次使用 `transcript.json` 全文）对 ASR 分句做相似度校对（相似度 ≥ `0.80` 时映射恢复漏字、同音字及标点），同时在对齐清单中记录 `text_source`。
- **验证结果**：
  - 在 `tts_role_e2e_20261202` 4 条真实回复上离线测试：`reply_0002` 成功恢复并对齐「别」（`0.0202–0.1209s`），`reply_0003` 将 `10分钟` 正确对齐为「十」「分」「钟」，[import_alignment.py](session/import_alignment.py) 导入校验全部通过。

### 2. 主线评审网关重试与断点重跑（[run_judges.py](session/run_judges.py)）
- **问题背景**：实测中 `emotion_turn/T4` 因远端瞬时断连（`Remote end closed connection without response`）失败并连带阻塞 `emotion_episode`，而原有 `--resume` 会跳过已有 `failed` / `blocked_by_turn_results` 日志且不会更新已存在的 `report.json`。
- **修复内容**：
  - 在 `Backend.request()` 中新增指数退避重试（默认 `--retries 3`，退避 `2s / 4s / 8s`），覆盖 `http.client.HTTPException`、`URLError`、`TimeoutError`、`ConnectionError`、`HTTP 429/500/502/503/504` 及流式响应未完整返回错误。
  - 新增 `--retry-failed`（配合 `--resume` 使用），自动清理对应 `.started.json` 并重跑 `failed`、`blocked_by_turn_results` 与 `interrupted` 任务，同时刷新 `report.json`（保留已 `scored` 任务不重复请求）。
- **验证结果**：
  - 单元测试验证模拟 `RemoteDisconnected` 连续 2 次失败后第 3 次重试成功，以及 `run_batch(..., retry_failed=True)` 将 `['failed', 'blocked_by_turn_results']` 恢复重跑至 `['scored', 'scored']`。

### 3. 保留 ASR 已识别出的中文数字读法（[align_syllables.py](session/align_syllables.py)）
- 句子校对时，如果原生文本中的阿拉伯数字与 ASR 的汉字读法对应且数值一致，优先保留 ASR 的口语形式。仍以阿拉伯数字表示的内容由强制对齐阶段的原有规则处理。
- 复跑 `tts_role_e2e_20261202` 的 4 条回复，`reply_0003` 保留「最后花两分钟」，句首的 `10分钟` 对齐为「十／分／钟」。4 条回复全部通过导入校验。

### 4. Qwen 专用 TTS 的面试练习场景（[场景](session/qwen_tts_interview.scenario.json)、[合成脚本](session/synthesize_qwen_tts.py)）
- 预设四轮用户台词，用同一普通话音色演绎轻松、有点挫败、专注和释然。采用 `qwen-audio-3.1-tts-plus`，逐轮设置独立的表达指令和语速。
- 百炼鉴权从 `session/.env` 读取。合成时保存 WAV、实际请求参数、用量和请求 ID。
- 实测使用 `longanfengyue_v3.1` 完成 4 轮合成。将百炼北京 OSS 的下载地址升级为 HTTPS，并以实际 PCM 数据重写服务返回的流式长度占位 WAV 头。4 条录音均通过 Bench 输入检查，见[合成记录](session/outputs/qwen_tts_interview_20261202/synthesis.json)。
- 评审任务只传入用户发言、用户情绪以及对助手的预期等所需字段。用户 TTS 的表演指令和语速保留在合成记录中，避免评审把用户的目标语气套用到助手回复。已补充针对逐轮和整段任务的回归测试。

### 5. 句内韵律评分锚点（[prosody_evidence.py](session/prosody_evidence.py)）
- 主线评审使用 `prosody_anchored_v1`，先核查异常候选区间及相邻音节，再按可听影响逐维评分。确认有问题时要求降分、给出局部证据并定位。
- 使用同一模型、同一组音频和同一份音节对齐证据进行五条音频的新旧规则对照。三个异常对照中，目标维度正确降分从 0 组提高到 1 组。另一组停顿异常被归到节奏，局部加速仍漏检。本轮输出未产生结构化问题位置，详见[对照记录](session/outputs/prosody_rubric_anchor_20261202/comparison.json)。

---

## 2026-12-01（前期优化记录）

### 1. 韵律声学特征压缩与校验规范化（[prosody_evidence.py](session/prosody_evidence.py)、[run_prosody_pilot.py](session/run_prosody_pilot.py)）
- **改动内容**：
  - `prosody_evidence.py` 新增 `compress_track()`，在保留 10 ms 帧精度计算 `local_acoustics.windows` 和 `ending_f0` 的基础上，将发往模型的 `frame_tracks` 压缩为 50 ms 步长（`BIN_FRAMES = 5`，`PROSODY_EVIDENCE_VERSION = 'frame_tracks_50ms_v2'`），并在无音节对齐时省略 `null` 音节占位字段。
  - `run_prosody_pilot.py` 移除冗余旧版 `contours`，在 Prompt 中给出 `feature` 允许枚举白名单与前缀约束，并在 `check_result()` 中校验 `allowed_feature_paths()`。
- **验证结果**：
  - 重测 5 个韵律对比样本（[retest_comparison.json](session/outputs/prosody_contrast_qwen35_frame50ms_v2/retest_comparison.json)），严格校验通过率由 `0/5` 提升至 `5/5`，`input.json` 紧凑字符数减少约 `57.6%–59.2%`。

### 2. 五维韵律与音节强制对齐主线整合（[prepare_judges.py](session/prepare_judges.py)、[run_judges.py](session/run_judges.py)、[run_benchmark.py](session/run_benchmark.py)）
- **改动内容**：
  - 将 `prosody` 任务从单一综合分拆分为 `pitch`、`stress`、`rhythm`、`pausing`、`final_intonation` 五维，共享 `PROSODY_RUBRICS`、`PROSODY_GUIDANCE` 与 `allowed_feature_paths()` 校验，并支持可选 `problem_spans` 与 `overall_score`。
  - 新增 `align_syllables.py`（基于 `torchaudio.pipelines.MMS_FA` + `pypinyin`），并在 `run_benchmark.py` 中接入 `--auto-align` / `--download-aligner`。
