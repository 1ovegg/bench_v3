# 句间一致性合并数据集：180段，27套文本，4种音色

本目录包含原dataset_v1的12段、第一次扩充48段，以及本批20套新文本120段。旧文件未重新合成；全部音频统一存放在audio/，源片段统一存放在sources/，没有独立的批次数据目录。统一manifest、summary和试听页面覆盖全部180段。

## 新批次（20套文本，每套6版本）
每段5–8句，4种音色均衡作为基准，每种5套：龙安灵心、龙安欢、龙安风月、许南川。20套内容独立编写，文本顺序、参数和目标位置使用固定种子2026111503。句数分层均衡，单句原文在新批内部不重复。

|版本|干预|
|---|---|
|normal|同音色、默认参数基准|
|prosody_only|随机1–3句，仅改变rate、pitch或volume；同一音频可涉及多个维度|
|speaker_only|随机1–3句更换音色，韵律请求参数保持默认|
|mixed_disjoint|同一音频内同时存在两种干预，但位于不相交句子集合|
|mixed_overlap|同一音频内同时存在两种干预，至少一句同时换音色和改韵律|
|mixed_sequence|连续2–4句的混合干预序列，交替安排换音色、双重干预和韵律变化|

变化句数量与位置不固定。summary.csv分别列出speaker_count、prosody_count和overlap_count；manifest保存实际位置、参数和源片段。同一文本各版本未改动句子PCM完全一致。

## 旧批次
原12段为3套文本各4版本。第一扩充批为4套文本各12版本，包括单参数快慢语速、升降调、大小音量、换男女声、轻微变速、随机种子对照和句间停顿候选。旧批次的配置分别保存在provenance/dataset_v1/plan.json及根plan.json，新批计划在provenance/batch3_plan.json。

## 标注与解释
- 配置上的speaker/prosody/intervention标签是合成干预事实，不是听感不自然的真值；perceived_unnaturalness均待人工复核。同voice ID不保证实际听感音色完全相同。
- 参数只改一个也可能引起多种声学变化：pitch可能影响时长。parameter_crosstalk.csv记录实际源句时长比例和RMS变化，不包含F0估计。
- 全部采用完整句独立合成再无损拼接，通常额外加入250ms静音，保留模型自带静音；没有整段一次生成的连续录音基准。旧awkward_gap样本只改变额外句间静音，具体见metadata。
- WAV为24kHz/单声道/16bit，不归一化。时间戳按真实采样点计算，包含源句首尾静音，不等同于VAD语音起止点。
- 句子标注记录相对基准的干预，boundaries字段记录相邻句voice/rate/pitch/volume实际配置差别。连续多个改动句之间不一定存在参数突变。
- 人工确认“仍自然”后才能将样本用作合理变化负例，确认生硬后才能用作衔接异常正例。提供review_audio、review_sentences、review_boundaries三个CSV，既有人工填写值会保留。
- 将同一个text_id/split_group的所有版本放在同一训练/验证/测试划分，防止共享文本和源音频泄漏。内容跨组比较时，必须同时检查音色和实际韵律条件；comparisons.csv只将基准音色相同的跨文本配对标为内容对照。
- 旧随机种子对照实测有4个重复版本。统一去重后共有176个不同文件波形，unique_evaluation.csv排除字节相同的重复文件；不能将同源变体当作完全独立录音估计置信区间。
- 未执行人工试听、解耦模型或ECAPA评测，不把配置标签当作人工真值。

## 使用入口
- index.html：离线试听全部180段。
- manifest.json和metadata/：逐句时间、原文、参数、音色、哈希、变化类型和边界。
- annotations/：start/end/text/label格式的speaker、prosody、intervention三套JSON及边界JSON。
- summary.csv：全量清单与变化数量；unique_evaluation.csv：去重清单；comparisons.csv：配对比较。
- parameter_crosstalk.csv：源句时长和RMS变化；review_*.csv：人工标注。
- sources/：原始句子及请求参数，不包含密钥。
- qc/integrity.json：完整性检查、总时长和重复警告。
- scripts/batch3_generate.mjs：历史生成脚本，统一目录后已禁用，避免重新创建分批目录，密钥只从环境变量或隐藏输入读取；scripts/merge_batch3.py：历史合并脚本，已合并状态下直接退出；scripts/validate_and_package.py：统一校验并打包。
- provenance/：此前清单及计划的历史备份，不是独立数据集；其中旧路径只用于追溯。不要直接运行只服务于最早48段的generate.mjs来覆盖合并后的manifest。
