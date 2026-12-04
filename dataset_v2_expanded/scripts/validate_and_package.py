from pathlib import Path
import json,wave,hashlib,csv,itertools,html,re,zipfile,sys
root=Path(sys.argv[1]).resolve();m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));p=json.loads((root/'plan.json').read_text(encoding='utf-8'));samples=m['samples'];assert len(samples)==180
byid={s['id']:s for s in samples};assert len(byid)==180
seen={}
for sample in samples:
 sample['duplicate_of']=seen.get(sample['sha256'])
 sample['include_in_unique_evaluation']=sample['duplicate_of'] is None
 if sample['duplicate_of'] is None:seen[sample['sha256']]=sample['id']
 (root/'metadata'/(sample['id']+'.json')).write_text(json.dumps(sample,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
sources={};warnings=[]
def load_wav(path):
 with wave.open(str(path),'rb') as w:
  assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(24000,1,2),str(path)
  n=w.getnframes();pcm=w.readframes(n);assert len(pcm)==n*2
 return pcm,n/24000
sha=lambda data:hashlib.sha256(data).hexdigest()
def csvfile(name,rows):
 if name.startswith('review_') and (root/name).exists():
  keys=['sample_id']+(['sentence'] if name=='review_sentences.csv' else ['left_sentence','right_sentence'] if name=='review_boundaries.csv' else [])
  with (root/name).open(encoding='utf-8-sig',newline='') as saved:
   prior={tuple(str(r.get(k,'')) for k in keys):r for r in csv.DictReader(saved)}
  for row in rows:
   before=prior.get(tuple(str(row.get(k,'')) for k in keys),{})
   for field in row:
    if row[field]=='' and before.get(field):row[field]=before[field]
 with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
summary=[];review=[];review_sentence=[];review_boundary=[];cross=[];pairs=[]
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

for s in samples:
 pcm,duration=load_wav(root/s['file']);assert sha((root/s['file']).read_bytes())==s['sha256'];assert abs(duration-s['duration_s'])<1/24000
 baseline=byid[s['text_id']+'_normal'];assert len(s['sentences'])==len(baseline['sentences']);last=0
 for i,r in enumerate(s['sentences']):
  assert r['start_s']>=last and r['end_s']>r['start_s'];last=r['end_s'];a,b=round(r['start_s']*24000),round(r['end_s']*24000)
  source_path=root/r['source_file'];source_data=source_path.read_bytes();assert sha(source_data)==r['source_sha256']
  source_pcm,source_duration=load_wav(source_path);assert pcm[a*2:b*2]==source_pcm
  ref=baseline['sentences'][i]
  if not r['intervention']:assert r['source_sha256']==ref['source_sha256']
  changed=[key for key in r['parameters'] if r['parameters'][key]!=ref['parameters'][key]]
  assert bool(r['prosody_intervention'])==bool(set(changed)&{'rate','pitch','volume'})
  assert bool(r['speaker_intervention'])==('voice' in changed)
  if s.get('origin_batch')=='batch_v3_20texts':
   expected=r['planned_changes']
  elif s.get('origin_batch')=='dataset_v1':
   field={'rate':'rate','pitch':'pitch','speaker':'voice'}.get(s['variant'])
   expected={field:r['parameters'][field]} if r['intervention'] else {}
  else:
   expected=next(x['change'] for x in p['specs'] if x['id']==s['variant']) if r['intervention'] else {}
  assert set(changed)==set(expected),(s['id'],i,changed,expected)
  assert all(r['parameters'][k]==v for k,v in expected.items())
  assert not r['speaker_intervention'] or r['voice_id']!=ref['voice_id']
  if r['prosody_intervention'] and not r['speaker_intervention']:assert r['voice_id']==ref['voice_id']
  if r['intervention']:
   baseline_pcm,_=load_wav(root/ref['source_file']);identical=source_pcm==baseline_pcm
   if identical:warnings.append({'sample_id':s['id'],'sentence':i+1,'warning':'Intervention produced identical PCM to baseline'})
   cross.append({'sample_id':s['id'],'sentence':i+1,'variant':s['variant'],'voice_id':r['voice_id'],'duration_ratio_to_baseline':source_duration/(ref['end_s']-ref['start_s']),'rms_dbfs_difference':r['rms_dbfs']-ref['rms_dbfs'],'identical_pcm_to_baseline':identical,'note':'duration includes source silence; no F0 measurement; no perceptual judgement'})
  review_sentence.append({'sample_id':s['id'],'sentence':i+1,'start':r['start_s'],'end':r['end_s'],'text':r['text'],'prosody_intervention':r['prosody_intervention'],'speaker_intervention':r['speaker_intervention'],'naturalness_1_to_5':'','perceived_speaker_identity':'','notes':''})
 for i,b in enumerate(s['boundaries']):
  assert abs(b['right_start_s']-b['left_end_s']-b['inserted_gap_ms']/1000)<1/24000
  review_boundary.append({'sample_id':s['id'],'left_sentence':i+1,'right_sentence':i+2,'left_end':b['left_end_s'],'right_start':b['right_start_s'],'timing_intervention':b['timing_intervention'],'unnatural_0_or_1':'','reason':'','notes':''})
 for task in ['speaker','prosody','intervention']:
  rows=json.loads((root/'annotations'/f"{s['id']}.{task}.segments.json").read_text(encoding='utf-8'));assert len(rows)==len(s['sentences'])
  for row,r in zip(rows,s['sentences']):assert row['start']==r['start_s'] and row['end']==r['end_s'] and row['label']==int(r[task] if task=='intervention' else r[task+'_intervention'])
 summary.append({'sample_id':s['id'],'text_id':s['text_id'],'variant':s['variant'],'origin_batch':s.get('origin_batch','dataset_v2_expanded'),'base_voice':baseline['sentences'][0]['voice_id'],'speaker_count':sum(r['speaker_intervention'] for r in s['sentences']),'prosody_count':sum(r['prosody_intervention'] for r in s['sentences']),'overlap_count':sum(r['speaker_intervention'] and r['prosody_intervention'] for r in s['sentences']),'duplicate_of':s['duplicate_of'] or '', 'include_in_unique_evaluation':s['include_in_unique_evaluation'],'sentences':len(s['sentences']),'duration_s':round(duration,3),'changed_sentences':','.join(map(str,s['changed_sentences'])),'changed_boundaries':str(s['changed_boundaries']),'file':s['file']})
 review.append({'sample_id':s['id'],'variant':s['variant'],'naturalness_1_to_5':'','unnatural_transition_0_or_1':'','audible_speaker_change_0_or_1':'','transcript_correct_0_or_1':'','reviewer':'','notes':''})
 if s['variant']!='normal':pairs.append({'left':baseline['id'],'right':s['id'],'comparison':'same_content_'+s['variant'],'split_group':s['text_id']})
for a,b in itertools.combinations([s for s in samples if s['variant']=='normal'],2):
 if a['sentences'][0]['voice_id']==b['sentences'][0]['voice_id']:pairs.append({'left':a['id'],'right':b['id'],'comparison':'different_content_same_voice','split_group':'cross_text'})
for file in root.rglob('*'):
 if file.is_file() and file.suffix in ['.json','.py','.mjs','.js','.md','.csv','.html']:
  content=file.read_text(encoding='utf-8-sig');assert not re.search(r'sk-[a-zA-Z0-9]{20,}',content),str(file)
csvfile('summary.csv',summary);csvfile('unique_evaluation.csv',[r for r in summary if r['include_in_unique_evaluation']]);csvfile('comparisons.csv',pairs);csvfile('review_audio.csv',review);csvfile('review_sentences.csv',review_sentence);csvfile('review_boundaries.csv',review_boundary);csvfile('parameter_crosstalk.csv',cross)
qc={'status':'passed','audio_files':len(samples),'unique_audio_files':len(seen),'duplicate_controls':len(samples)-len(seen),'source_files':len({r['source_file'] for sample in samples for r in sample['sentences']}),'sentence_records':len(review_sentence),'boundary_records':len(review_boundary),'duration_seconds_total':sum(s['duration_s'] for s in samples),'verified':['WAV PCM format and exact frame counts','full-file and source SHA256','each output sentence equals referenced source PCM','unmodified sentences identical to paired baseline','only declared request parameters changed','timestamp order and gap duration','speaker/prosody/intervention labels','no apparent API key in text artifacts'],'warnings':warnings,'perceptual_review':'not performed','disentangled_model_evaluation':'not performed'}
from collections import Counter
qc['text_count']=len({sample['text_id'] for sample in samples})
qc['batch_counts']=dict(Counter(sample.get('origin_batch','dataset_v2_expanded') for sample in samples))
qc['voice_ids']=sorted({r['voice_id'] for sample in samples for r in sample['sentences']})
new=[sample for sample in samples if sample.get('origin_batch')=='batch_v3_20texts']
qc['new_batch_variant_counts']=dict(Counter(sample['variant'] for sample in new))
qc['new_batch_changed_sentence_count_distribution']=dict(Counter(len(sample['changed_sentences']) for sample in new))
qc['new_batch_overlap_sentence_count_distribution']=dict(Counter(sum(r['speaker_intervention'] and r['prosody_intervention'] for r in sample['sentences']) for sample in new))
qc['new_batch_baseline_voice_counts']=dict(Counter(sample['sentences'][0]['voice_id'] for sample in new if sample['variant']=='normal'))
(root/'qc/integrity.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
readme=f'''# 句间一致性合并数据集：180段，27套文本，4种音色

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
- 旧随机种子对照实测有4个重复版本。统一去重后共有{len(seen)}个不同文件波形，unique_evaluation.csv排除字节相同的重复文件；不能将同源变体当作完全独立录音估计置信区间。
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
'''
(root/'README.md').write_text(readme,encoding='utf-8')
blocks=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>句间一致性扩充集</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;background:#f7f9f5;color:#25382d}article{background:white;padding:18px;margin:14px 0;border-radius:12px;border:1px solid #dbe4d8}audio{width:100%}small{color:#53644d}a{color:#226346}</style><h1>180段句间一致性合并集</h1><p>新增20套文本120段，累计27套文本180段。自然度尚未人工确认。<a href="README.md">数据说明</a> · <a href="summary.csv">概览</a></p>']
for s in samples:
 blocks.append('<article><b>'+html.escape(s['id']+' / '+s['description'])+'</b><p><small>'+str(len(s['sentences']))+'句 · '+str(round(s['duration_s'],2))+'秒 · 参数变化句：'+html.escape(str(s['changed_sentences']))+' · 时间变化边界：'+html.escape(str(s['changed_boundaries']))+'</small></p><audio controls preload="none" src="'+s['file']+'"></audio><p><a href="metadata/'+s['id']+'.json">参数和时间戳</a></p></article>')
blocks.append('</html>');(root/'index.html').write_text(''.join(blocks),encoding='utf-8')
# Package only after all validation passes. Keep the archive outside dataset root.
archive=root.parent/'dataset_v2_expanded.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in root.rglob('*'):
  if f.is_file():z.write(f,Path(root.name)/f.relative_to(root))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'status':'passed','files':len(samples),'duration_seconds':qc['duration_seconds_total'],'warnings':warnings,'archive':str(archive),'zip_bytes':archive.stat().st_size},ensure_ascii=False))
