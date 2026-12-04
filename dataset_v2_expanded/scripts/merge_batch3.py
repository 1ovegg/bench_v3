from pathlib import Path as _UnifiedPath
if not _UnifiedPath('D:/学习/研究生学习/bench_v3/dataset_v2_expanded/batch_v3_20texts').exists():
 print('All audio and sources are already unified; nothing to merge.')
 raise SystemExit(0)
from pathlib import Path
import json,shutil,hashlib,copy
root=Path('D:/学习/研究生学习/bench_v3/dataset_v2_expanded');batch=root/'batch_v3_20texts';m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));new=json.loads((batch/'manifest.json').read_text(encoding='utf-8'));assert len(new['samples'])==120
if len(m['samples'])==180:
 old_ids={sample['id']:sample['sha256'] for sample in m['samples']}
 assert all(old_ids.get(sample['id'])==sample['sha256'] for sample in new['samples'])
 print('Batch already merged; preserving manifest and review files.')
 raise SystemExit(0)
backup=root/'provenance'/'before_batch3_merge';backup.mkdir(parents=True,exist_ok=True)
for name in ['manifest.json','README.md','summary.csv','unique_evaluation.csv','review_audio.csv','review_sentences.csv','review_boundaries.csv','comparisons.csv','parameter_crosstalk.csv']:
 if (root/name).exists() and not (backup/name).exists():shutil.copy2(root/name,backup/name)
byid={s['id']:s for s in m['samples']};assert len(byid) in [60,180]
for original in new['samples']:
 if original['id'] in byid:
  assert original['sha256']==byid[original['id']]['sha256'];continue
 s=copy.deepcopy(original);s['file']='batch_v3_20texts/'+s['file']
 for r in s['sentences']:r['source_file']='batch_v3_20texts/'+r['source_file']
 for p in (batch/'annotations').glob(s['id']+'.*.json'):
  dest=root/'annotations'/p.name
  if dest.exists():assert dest.read_bytes()==p.read_bytes()
  else:shutil.copy2(p,dest)
 (root/'metadata'/(s['id']+'.json')).write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8');m['samples'].append(s)
assert len(m['samples'])==180;m.setdefault('merged_batches',{})['batch_v3_20texts']=120;m.setdefault('batch_plan_files',{})['batch_v3_20texts']='batch_v3_20texts/plan.json';m['voices']=sorted({r['voice_id'] for sample in m['samples'] for r in sample['sentences']});m['text_count']=len({sample['text_id'] for sample in m['samples']});m['sample_count']=len(m['samples']);(root/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
validator=root/'scripts/validate_and_package.py';code=validator.read_text(encoding='utf-8-sig');code=code.replace('assert len(samples)==60','assert len(samples)==180').replace('assert len(byid)==60','assert len(byid)==180')
needle="  if s.get('origin_batch')=='dataset_v1':"
assert needle in code
code=code.replace(needle,"  if s.get('origin_batch')=='batch_v3_20texts':\n   expected=r['planned_changes']\n  elif s.get('origin_batch')=='dataset_v1':")
code=code.replace("  assert set(changed)==set(expected),(s['id'],i,changed,expected)","  assert set(changed)==set(expected),(s['id'],i,changed,expected)\n  assert all(r['parameters'][k]==v for k,v in expected.items())")
code=code.replace("'origin_batch':s.get('origin_batch','dataset_v2_expanded'),'duplicate_of'", "'origin_batch':s.get('origin_batch','dataset_v2_expanded'),'base_voice':baseline['sentences'][0]['voice_id'],'speaker_count':sum(r['speaker_intervention'] for r in s['sentences']),'prosody_count':sum(r['prosody_intervention'] for r in s['sentences']),'overlap_count':sum(r['speaker_intervention'] and r['prosody_intervention'] for r in s['sentences']),'duplicate_of'")
# Validate the mixed experimental conditions in addition to audio integrity.
code=code.replace("summary=[];review=[];review_sentence=[];review_boundary=[];cross=[];pairs=[]", """summary=[];review=[];review_sentence=[];review_boundary=[];cross=[];pairs=[]
for sample in samples:
 if sample.get('origin_batch')!='batch_v3_20texts':continue
 rows=sample['sentences'];S={r['sentence_index'] for r in rows if r['speaker_intervention']};P={r['sentence_index'] for r in rows if r['prosody_intervention']}
 assert S==set(sample['speaker_sentences']) and P==set(sample['prosody_sentences'])
 assert S&P==set(sample['overlap_sentences'])
 if sample['variant']=='normal':assert not S and not P
 if sample['variant']=='speaker_only':assert S and not P
 if sample['variant']=='prosody_only':assert P and not S
 if sample['variant']=='mixed_disjoint':assert S and P and not S&P
 if sample['variant']=='mixed_overlap':assert S&P
 if sample['variant']=='mixed_sequence':
  both=sorted(S|P);assert len(both)>=2 and all(b==a+1 for a,b in zip(both,both[1:]))
 assert S|P==set(sample['changed_sentences'])
 assert len(S|P)<len(rows)
""")
start=code.index("readme='''");end=code.index("(root/'README.md').write_text",start)
new_readme="""readme=f'''# 句间一致性合并数据集：180段，27套文本，4种音色

本目录包含原dataset_v1的12段、第一次扩充48段，以及本批20套新文本120段。旧文件未重新合成；新批存放在batch_v3_20texts/。统一manifest、summary和试听页面覆盖全部180段。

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
原12段为3套文本各4版本。第一扩充批为4套文本各12版本，包括单参数快慢语速、升降调、大小音量、换男女声、轻微变速、随机种子对照和句间停顿候选。旧批次的配置分别保存在provenance/dataset_v1/plan.json及根plan.json，新批计划在batch_v3_20texts/plan.json。

## 标注与解释
- 配置上的speaker/prosody/intervention标签是合成干预事实，不是听感不自然的真值；perceived_unnaturalness均待人工复核。同voice ID不保证实际听感音色完全相同。
- 参数只改一个也可能引起多种声学变化：pitch可能影响时长。parameter_crosstalk.csv记录实际源句时长比例和RMS变化，不包含F0估计。
- 全部采用完整句独立合成再无损拼接，通常额外加入250ms静音，保留模型自带静音；没有整段一次生成的连续录音基准。旧awkward_gap样本只改变额外句间静音，具体见metadata。
- WAV为24kHz/单声道/16bit，不归一化。时间戳按真实采样点计算，包含源句首尾静音，不等同于VAD语音起止点。
- 句子标注记录相对基准的干预，boundaries字段记录相邻句voice/rate/pitch/volume实际配置差别。连续多个改动句之间不一定存在参数突变。
- 人工确认“仍自然”后才能将样本用作合理变化负例，确认生硬后才能用作衔接异常正例。提供review_audio、review_sentences、review_boundaries三个CSV，既有人工填写值会保留。
- 将同一个text_id/split_group的所有版本放在同一训练/验证/测试划分，防止共享文本和源音频泄漏。内容跨组比较时，必须同时检查音色和实际韵律条件；comparisons.csv只将基准音色相同的跨文本配对标为内容对照。
- 旧随机种子对照实测有4个重复版本。统一去重后共有{len(seen)}个不同文件波形，unique_evaluation.csv排除字节相同的重复文件；不能将同源变体当作完全独立录音估计置信区间。
- 未执行人工试听、解耦模型或ECAPA评测，不把配置标签当作人工真值。

## 使用入口
- index.html：离线试听全部180段。
- manifest.json和metadata/：逐句时间、原文、参数、音色、哈希、变化类型和边界。
- annotations/：start/end/text/label格式的speaker、prosody、intervention三套JSON及边界JSON。
- summary.csv：全量清单与变化数量；unique_evaluation.csv：去重清单；comparisons.csv：配对比较。
- parameter_crosstalk.csv：源句时长和RMS变化；review_*.csv：人工标注。
- sources/和batch_v3_20texts/sources/：原始句子及请求参数，不包含密钥。
- qc/integrity.json：完整性检查、总时长和重复警告。
- scripts/batch3_generate.mjs：新批生成与断点复用，密钥只从环境变量或隐藏输入读取；scripts/merge_batch3.py：合并；scripts/validate_and_package.py：统一校验并打包。
- provenance/：此前清单及计划的备份。不要直接运行只服务于最早48段的generate.mjs来覆盖合并后的manifest。
'''
"""
code=code[:start]+new_readme+code[end:]
code=code.replace('60段句间一致性扩充集','180段句间一致性合并集').replace('扩充批4套内容各12版本，原批3套内容各4版本。','新增20套文本120段，累计27套文本180段。')
code=code.replace("(root/'qc/integrity.json').write_text", """from collections import Counter
qc['text_count']=len({sample['text_id'] for sample in samples})
qc['batch_counts']=dict(Counter(sample.get('origin_batch','dataset_v2_expanded') for sample in samples))
qc['voice_ids']=sorted({r['voice_id'] for sample in samples for r in sample['sentences']})
new=[sample for sample in samples if sample.get('origin_batch')=='batch_v3_20texts']
qc['new_batch_variant_counts']=dict(Counter(sample['variant'] for sample in new))
qc['new_batch_changed_sentence_count_distribution']=dict(Counter(len(sample['changed_sentences']) for sample in new))
qc['new_batch_overlap_sentence_count_distribution']=dict(Counter(sum(r['speaker_intervention'] and r['prosody_intervention'] for r in sample['sentences']) for sample in new))
qc['new_batch_baseline_voice_counts']=dict(Counter(sample['sentences'][0]['voice_id'] for sample in new if sample['variant']=='normal'))
(root/'qc/integrity.json').write_text""")
code=code.replace("  if r['prosody_intervention']:assert r['voice_id']==ref['voice_id']", "  if r['prosody_intervention'] and not r['speaker_intervention']:assert r['voice_id']==ref['voice_id']")
code=code.replace("'source_files':len(list((root/'sources').glob('*.wav')))", "'source_files':len({r['source_file'] for sample in samples for r in sample['sentences']})")
compile(code,'validate_and_package.py','exec')
validator.write_text(code,encoding='utf-8')
print('Merged 120 new samples; unified validation now expects 180.')
