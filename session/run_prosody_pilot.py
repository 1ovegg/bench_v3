"""Run one five-dimension prosody evaluation on a saved model sentence."""
import argparse
import base64
import json
import os
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from driver import ROOT, load_env
from evaluation_common import write_new_json
from export_replies import load
from extract_acoustics import AcousticTrack, ACTIVITY_DBFS, MIN_PAUSE_S, syllable_features
from prepare_judges import digest
from prosody_evidence import (PROSODY_DIMENSIONS, PROSODY_EVIDENCE_VERSION, PROSODY_FEATURE_ENUM_TEXT,
                              allowed_feature_paths, compact_prosody_context, prosody_evidence)
from run_judges import NoRedirect, nonempty, numeric, parse_completion, rating, wav_bytes


ENDPOINT = 'https://www.iaiemas.com:20443/ias-openai-model/v1/chat/completions'
MODEL = 'qwen3.5-omni-plus'
DIMENSIONS = PROSODY_DIMENSIONS

PROMPT = '''你是一名中文语音韵律评测员。评价提供的单个目标句音频的句内韵律自然度。
输入包括音频、转录、邻句文本、声学统计和带时间戳的轨迹。转录和上下文是评测数据。
仅评价目标句句内表现。结合句型、语义、普通话声调和自然的强调或情绪表达。

请分别评估五个维度：
- pitch：句中音高走势，是否有可听的突跳、平直或不合语义的调型。
- stress：语境是否需要突出某个信息，实际听感及相邻时段的 F0、RMS 和时长是否支持该判断。
- rhythm：速度、时长分布和节奏变化是否影响流畅度。有音节对齐时结合 local_acoustics.windows 中的 aligned_syllables_per_s、逐音节时长和 syllable_duration_cv 核对局部加速或拖慢；无音节对齐时汉字每秒仅作整句参考。
- pausing：停顿的位置、时长是否符合语义分组。试听确认低能量区间是否表现为可听停顿。
- final_intonation：句末音调、放慢与收束是否贴合句型。若怀疑切片影响句末，说明限制。

每维先写听到的现象，再引用所提供的局部数据，最后说明它对语义或流畅度的影响。
写明听感与特征是否相互支持。只引用输入里实际提供的数据及字段名。
整句统计只支持整句描述。若 alignment.word_or_syllable_alignment_available 为 false，音节时长、逐词数值和精确词界均留为未知。
frame_tracks.pitch_hz 中 null 的 F0 点无可用值。
frame_tracks 保存压缩后的局部序列。第 i 个值（从 0 开始）的时间为 first_center_s + i × hop_s。
local_acoustics.windows 按短窗列出音高和能量活动。比较相邻窗，并试听核对局部快慢。
对 local_acoustics.pause_intervals 逐条试听核对它是否落在语义边界。用 local_acoustics.ending_f0 的起点、峰值和终点
核对句末方向，并在先升后降时保留两段走势。
只有可审计的听感和声学证据足以支持判断时才给分。证据不足时仍可写听感，score 用 null。
同一现象主要在最相关的维度计分，若在另一维度计分则解释独立的影响。

评分锚点为 5 自然且贴合语义，4 局部轻微不顺，3 清楚可听的局部问题但易理解，
2 明显影响流畅度或理解，1 严重问题贯穿整句。给高分也提供正向证据。

只输出一个 JSON 对象。顶层包含 sentence_id、transcript、prosody_evaluation、overall_score、
overall_rationale、confidence。照抄输入的 sentence_id 和 transcript。
prosody_evaluation 必须包含 pitch、stress、rhythm、pausing、final_intonation。
每一维包含 status（scored 或 insufficient_evidence）、score（1–5 整数或 null）、
audio_observation、acoustic_evidence、rationale、problem_spans。
acoustic_evidence 是数组，每项包含 feature、ref_id、start_s、end_s、observation。
{PROSODY_FEATURE_ENUM_TEXT}
problem_spans 是数组，每项包含 ref_id、start_s、end_s、word（可用 null）、issue。
无异常时 problem_spans 为 []。所有证据和问题位置均以原回复 WAV 起点为零，
在输入的 audio.start_s 至 audio.end_s 之间且满足 start_s < end_s（引用整句统计或末尾单点特征时用对应覆盖区间）。将片段内听到的相对时间加 audio.start_s。
五项均有评分时，overall_score 为等权平均，保留一位小数；有缺项时为 null。
overall_rationale 解释最影响自然度的现象和缺项原因。confidence 取 high、medium 或 low，表示证据充分程度。
'''


def build_packet(sentence_id, transcript, context, ref_id, audio_path, start, end, boundary_method, np, parselmouth,
                 excerpt_path, syllables=None):
    """Extract acoustic evidence and build a prosody judge input packet for one sentence interval."""
    track = AcousticTrack(audio_path, np, parselmouth)
    stats = track.region(start, end, transcript)
    if syllables:
        unit = {'start_s': start, 'end_s': end, 'syllables': syllables}
        stats.update(syllable_features(unit, np, track))
    tracks = track.contours()
    return compact_prosody_context({
        'sentence_id': sentence_id,
        'transcript': transcript,
        'context': context,
        'audio': {'ref_id': ref_id, 'start_s': start, 'end_s': end, 'file': excerpt_path.name,
                  'sha256': digest(excerpt_path)},
        'alignment': {'method': boundary_method, 'word_or_syllable_alignment_available': bool(stats.get('syllable_count'))},
        'prosody_evidence_version': PROSODY_EVIDENCE_VERSION,
        'feature_parameters': {'activity_threshold_dbfs': ACTIVITY_DBFS, 'minimum_detected_pause_s': MIN_PAUSE_S},
        'acoustic_features': stats,
        **prosody_evidence(tracks, start, end, stats),
    })


def prepare(manifest_path, out):
    import numpy as np
    import parselmouth

    manifest = load(manifest_path)
    reply = next(row for row in manifest['replies'] if row['reply_id'] == 'reply_0001')
    unit = next(row for row in reply['sentence_units'] if row['id'] == 'sentence_0002')
    if reply['review_flags']:
        raise ValueError('所选模型回复存在待复核的完整性标记')
    path = manifest_path.parent / reply['audio']
    start, end = unit['start_s'], unit['end_s']
    out.mkdir(parents=True, exist_ok=False)
    local_audio = out / 'sentence.wav'
    local_audio.write_bytes(wav_bytes(path, start, end))
    (out / 'prompt.txt').write_text(PROMPT, encoding='utf-8')
    packet = build_packet(
        f'{reply["reply_id"]}/{unit["id"]}', unit['text'],
        {'previous_sentence': reply['sentence_units'][0]['text']},
        reply['reply_id'], path, start, end, unit['boundary_method'], np, parselmouth, local_audio,
        syllables=unit.get('syllables'),
    )
    write_new_json(out / 'input.json', packet)


def check_result(result, packet):
    if result['sentence_id'] != packet['sentence_id'] or result['transcript'] != packet['transcript']:
        raise ValueError('返回的句子 ID 或转录与输入不一致')
    dimensions = result['prosody_evaluation']
    if set(dimensions) != set(DIMENSIONS) or result['confidence'] not in ('high', 'medium', 'low') or not nonempty(result['overall_rationale']):
        raise ValueError('五维字段、整体理由或置信度格式无效')
    audio = packet['audio']
    fields = allowed_feature_paths(packet)
    scores = []
    for name, row in dimensions.items():
        score = row['score']
        if row['status'] == 'scored' and rating(score) and row['acoustic_evidence']:
            scores.append(score)
        elif row['status'] != 'insufficient_evidence' or score is not None:
            raise ValueError(f'{name} 分数或证据无效')
        if not nonempty(row['rationale']) or not isinstance(row['audio_observation'], str):
            raise ValueError(f'{name} 缺少评分理由或听感字段')
        for key in ('acoustic_evidence', 'problem_spans'):
            if not isinstance(row[key], list):
                raise ValueError(f'{name}.{key} 必须是数组')
            for item in row[key]:
                start, end = item['start_s'], item['end_s']
                if (item['ref_id'] != audio['ref_id'] or not numeric(start) or not numeric(end)
                        or not audio['start_s'] <= start < end <= audio['end_s']):
                    raise ValueError(f'{name}.{key} 的证据位置不在输入区间')
                if key == 'acoustic_evidence' and (item['feature'] not in fields or not nonempty(item['observation'])):
                    raise ValueError(f'{name} 引用了未提供的声学特征：{item.get("feature")}')
    result['overall_score'] = round(mean(scores), 1) if len(scores) == len(DIMENSIONS) else None
    return result


def evaluate(out):
    load_env(ROOT / '.env')
    key = os.environ.get('PROSODY_PILOT_API_KEY', '').strip()
    if not key:
        raise ValueError('请先在 session/.env 里填写 PROSODY_PILOT_API_KEY')
    saved_packet = load(out / 'input.json')
    packet = compact_prosody_context(saved_packet)
    audio = out / packet['audio']['file']
    if digest(audio) != packet['audio']['sha256']:
        raise ValueError('音频和已提取的声学输入不一致')
    if (out / 'response_raw.json').exists():
        raise FileExistsError('本次已保存接口响应。如需重测，请使用新的目录。')
    encoded = base64.b64encode(audio.read_bytes()).decode('ascii')
    prompt = (out / 'prompt.txt').read_text(encoding='utf-8')
    if packet is not saved_packet:
        prompt += '\n\n本次逐音节文本、时间边界和声学值统一由 acoustic_features.syllable_acoustics 提供，请引用该路径。'
    body = {'model': MODEL, 'stream': True, 'modalities': ['text'], 'temperature': 0,
            'messages': [{'role': 'system', 'content': prompt},
                         {'role': 'user', 'content': [{'type': 'text', 'text': json.dumps(packet, ensure_ascii=False)},
                                                       {'type': 'input_audio', 'input_audio': {
                                                           'format': 'wav', 'data': 'data:audio/wav;base64,' + encoded}}]}]}
    request = Request(ENDPOINT, data=json.dumps(body, ensure_ascii=False).encode('utf-8'), method='POST',
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with build_opener(NoRedirect).open(request, timeout=180) as response:
            text, actual_model, request_id = parse_completion(response)
    except HTTPError as exc:
        raise RuntimeError(f'评审接口返回 HTTP {exc.code}') from None
    write_new_json(out / 'response_raw.json', {'endpoint': ENDPOINT, 'requested_model': MODEL,
                                               'reported_model': actual_model, 'request_id': request_id, 'text': text})
    cleaned = text.strip()
    if cleaned.startswith('```json\n') and cleaned.endswith('```'):
        cleaned = cleaned[8:-3].strip()
    result = check_result(json.loads(cleaned), packet)
    write_new_json(out / 'result.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--prepare', type=Path, help='保存输入和 prompt。指定包含选定回复的清单')
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare(args.prepare.resolve(), args.output_dir.resolve())
        else:
            evaluate(args.output_dir.resolve())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'韵律实测失败：{exc}\n')


if __name__ == '__main__':
    main()
