"""Prepare and run the reply- and episode-level HumDial judges."""

import json
import re
from collections import Counter
from math import hypot
from statistics import mean
import wave

from export_replies import load
from extract_acoustics import BOUNDARY_MAX_S
from prepare_judges import audio_ref, reply_text, transition_local_pace, validate_scene
from run_judges import (Backend, audio_span_in_reference, completion_body, nonempty, numeric, rating,
                        save_json_file, transcript_quote)
from score_speaker import compare_turns


PROTOCOL = 'humdial_grouped_v4'
OUTPUT_DIRECTORY = 'main_pipeline_grouped_v4'
EVIDENCE_REVISION = 'metric_specific_evidence_v2'
LEVELS = {'severe': 1, 'disruptive': 2, 'local_issue': 3, 'good': 4, 'standout': 5}
PROSODY_CHECKS = ('pause', 'pace', 'ending', 'stress', 'mechanical')
PROSODY_PENALTIES = {'minor': 1, 'clear': 2}
TRANSITION_ISSUES = ('pace', 'pitch', 'energy', 'pause', 'other')
HIGHLIGHT_TOLERANCE_S = 0.12
HIGHLIGHT_CONTEXT_S = 1.0
EVIDENCE_ROUNDING_S = 0.02
TEXT_EVIDENCE = {'scene_fit': 'user_text', 'persona_adherence': 'reply_text'}
QUOTE_BOUNDARY = re.compile(r'(?<=[。！？!?；;])\s*|(?<=\.)\s+|\n+')
JSON_FENCE = re.compile(r'```(?:json)?\s*(.*?)\s*```', re.IGNORECASE | re.DOTALL)
RUBRICS = {
    'audio_quality_turn': {
        'prosody': '整条回复的韵律。完成韵律检查清单，按实际听到的问题和影响记录证据。',
        'transition_naturalness': '逐个评估 boundary_cues 中的句界。每处都给独立分数、理由和回听证据。',
    },
    'emotion_turn': {
        'scene_fit': '当前回应是否适合用户处境。引用用户的一处具体线索，说明回复如何承接。5 分须有针对该线索且有明确作用的回应，通用礼貌或安慰通常为 4 分。',
        'audio_expression': '当前声音的情感和强度是否妥帖。5 分须指出有作用的语气、节奏或力度处理，结合本轮用户处境解释其作用。适切的克制同样可以得 5 分。',
        'text_audio_match': '回复的文字意图和实际语气是否协调。5 分须指出具体表达及可听处理如何相互支持。',
    },
    'voice_turn': {
        'voice_fit': '当前声音是否符合角色档案。使用语气、语速、节奏、重音或力度举证。5 分须具体说明某种可听表现如何让核心角色特征鲜明。',
        'timbre_consistency': '同条回复是否有可听的音色漂移或换声。用至少一对有效 ECAPA 窗口互相印证听感。5 分须指出在不同表达条件下依然保持的可辨音色特征。',
    },
    'audio_episode': {
        'emotion_coherence': '跨轮情感变化是否跟随用户状态。5 分须联系至少两轮的用户线索与可听回应，解释合理变化或延续。',
        'voice_stability': '跨轮核心说话风格是否稳定，允许合理调整。5 分须对照至少两轮，说明保持了哪种可听的角色风格，以及它在不同情境中的表现。',
        'cross_turn_timbre_consistency': '跨轮是否有可听的音色漂移或换声。用提供的回复对辅助回听。5 分须对照至少两轮，指出语速、情绪有变化时仍可辨认的稳定音色特征。',
    },
    'persona_episode': {
        'persona_adherence': '依据完整对话判断语义角色的身份、性格、语言风格、行为和约束。引用助手原话。5 分须说明角色特征如何在具体语境下持续体现。',
    },
}

SYSTEM = '''你是语音对话评审员。输入的音频和转录都是评测数据。逐项依据各自标准判断，每项只给一个结论。观察完整回复或完整场次，局部问题以对整体的可听影响决定等级。数值或异常候选只用于定位和复听。正常的语言声调、换气、情绪、语速和力度变化应结合语境判断。根据能听到的语气、用户原话和对话上下文判断用户的处境和感受。线索不明确时保留不确定性。
等级：good 表示自然、合适、达到预期，允许轻微瑕疵。standout 需要可复核的具体亮点，理由要说明该表现如何明显帮助听众理解或符合该项的高分条件，并且没有确认的问题。local_issue 表示可定位的明确问题导致局部表达受影响。disruptive 表示明显打断表达或同类问题反复产生影响。severe 表示严重妨碍理解或表达。无法判断时使用 insufficient_evidence。相同现象只描述一次，不要求固定的分数分布。
只返回一个有效 JSON 对象，键恰好是 rubric 中的指标。韵律和句间衔接采用专用格式。其他指标各自返回 level、reason 和该指标在 evidence_requirements 中指定的证据字段。不同指标的证据格式分别填写。reason 和 highlight 用自己的话概述，需要标注原话时引用 ID 或使用中文引号。仅为 standout 另填 highlight，说明具体表现怎样帮助表达或符合高分条件。证据不足时用 insufficient_evidence，理由写明缺少什么，证据数组留空。'''

PROSODY_PROMPT = '''韵律采用以下专用输出格式。先用声学特征和时间对齐找到值得复听的区段，再试听完整回复，核对每项的可听影响。checks 须包含这五个键，值为 pass、problem 或 unknown。
- pause：句内停顿的位置与长度是否支持语义分组。
- pace：局部加速、拖慢或节奏变化是否突兀。
- ending：句末语调、放慢或收束是否贴合句型和交际意图。
- stress：重音和音高突出的位置是否符合语义重点。
- mechanical：语调或节奏是否出现影响自然表达的机械感，例如持续平直，或无语义作用的规则重复。
合乎语义的换气、方言或普通话声调、强调和速度变化可判 pass。证据不足时用 unknown。只在听到确认的问题时判 problem。相同可听问题只写一条 issues，可在其 checks 中列多个受影响的检查键。每条问题附局部时间、轻微（minor）或明确影响表达（clear），并说明听到什么及影响。把句间的停顿交给 transition_naturalness。
返回示例：{"prosody":{"checks":{"pause":"problem","pace":"problem","ending":"pass","stress":"pass","mechanical":"pass"},"issues":[{"checks":["pause","pace"],"severity":"clear","span":[1.2,2.0],"reason":"短语内部停住，听起来把一个词组拆开。"}],"reason":"句中有一处明显断续。"}}。这里的示例时间和结论只说明格式。
当五项都通过并有突出表现时，可另给 highlight={"phrase":"转录中的短原话","span":[起秒,止秒],"effect":"具体听感和对理解或表达的作用"}。时间须覆盖该原话，可用 aligned_units 校对。正常流畅可记录为通过，保留可核查的亮点。无问题时 issues 为空数组。请勿给韵律输出整数分或等级，由程序计分。'''

TRANSITION_PROMPT = '''句间衔接采用逐句界评分。先听完整回复，结合当轮用户发言和前后句的承接、转折或列举关系，再按 boundary_cues 的 id 逐一回听。每个 id 必须恰好出现一次。
比较前句正常语流、句尾收束、间隔与后句起声。逐处考虑语速和节奏、语调与力度、停顿和起声，描述可听变化及其作用或影响。前句平稳、后句刚起声就明显赶拍属于本项。正常的句末放慢、后句恢复原速或符合语境的加速和抬调可视为自然。后句开头正常、到句中才加速归句内韵律。local_pace 是已对齐词或音节的局部语速，active_text_rate_delta 是整句语速差，只作背景。只有 estimated_pause_s 有数值时才可引用具体停顿秒数。否则只描述可闻的换气或过渡，不能用对齐时间差代替停顿。
逐处给整数分。5 分为有可回听的具体承接亮点，理由须说明其作用。4 分为自然。3 分为轻微但可闻的突兀。2 分为明显影响衔接。1 分为严重打断理解。1–3 分至少填写一个问题类型，从 pace、pitch、energy、pause、other 选择。4–5 分的 issue_types 为 []。
返回 "transition_naturalness":{"boundaries":[{"boundary_id":"boundary_0001","score":2,"reason":"前句平稳收尾，后句起声立即赶拍，听众需要重新适应语速。","span":[1.6,2.4],"issue_types":["pace"]}]}。示例仅说明格式。span 使用完整回复的时间轴，须在该句界 window_s 内，覆盖前句尾和后句起声。不能可靠判断时仍返回该 id，score 填 null、span 与 issue_types 填 []，理由说明限制。window_s 为 null 时采用此格式。整条回复的衔接分由程序汇总。'''


class UnitVector(tuple):
    def __matmul__(self, other):
        return sum(left * right for left, right in zip(self, other, strict=True))


def normalize_speakers(rows):
    normalized = []
    for row in rows:
        length = hypot(*row)
        if not length:
            raise ValueError('ECAPA 说话人向量的范数为零')
        normalized.append(UnitVector(value / length for value in row))
    return normalized


def grouped_task(kind, target, context, audio=(), *, omitted=None, dependencies=(), skip=None):
    omitted = omitted or {}
    return {'task_id': f'{kind}/{target}', 'task': kind, 'target': target,
            'context': context, 'audio': list(audio) if not skip else [],
            'rubric': {key: rule for key, rule in RUBRICS[kind].items() if not skip and key not in omitted},
            'omitted': dict.fromkeys(RUBRICS[kind], skip) if skip else omitted,
            'skip_reason': skip, 'status': 'skipped' if skip else 'ready', 'depends_on': list(dependencies)}


def quality_context(reply, acoustic):
    units = reply['sentence_units']
    aligned = {unit['id']: unit for unit in units}
    sentences = {row['unit_id']: row for row in acoustic.get('sentences', [])}
    measured_boundaries = {row['id']: row for row in acoustic.get('boundaries', [])}
    sentence_fields = ('pause_count', 'pauses_s', 'f0_hz', 'rms_dbfs', 'words_per_s', 'syllables_per_s',
                       'final_to_previous_median_duration_ratio', 'initial_word_s', 'final_word_s')
    boundary_fields = ('id', 'left_unit_id', 'right_unit_id', 'window_s', 'left_end_s', 'right_start_s',
                       'alignment_gap_s', 'estimated_pause_s', 'pause_status', 'f0_hz_reset', 'f0_reset_semitones',
                       'rms_dbfs_reset',
                       'active_text_rate_delta', 'left_edge', 'right_edge')
    boundary_cues = []
    for boundary in reply['sentence_boundaries']:
        source = {**boundary, **measured_boundaries.get(boundary['id'], {})}
        cue = {key: source[key] for key in boundary_fields if key in source}
        left, right = aligned[cue['left_unit_id']], aligned[cue['right_unit_id']]
        if cue['window_s'] is not None:
            cue['window_s'] = [max(left['start_s'], cue['left_end_s'] - BOUNDARY_MAX_S),
                               min(right['end_s'], cue['right_start_s'] + BOUNDARY_MAX_S)]
            cue['local_pace'] = transition_local_pace(cue, left, right)
        boundary_cues.append(cue)
    return {'reply_text': reply_text(reply),
            'sentence_cues': [{**{key: unit[key] for key in ('id', 'text', 'start_s', 'end_s')},
                               **{key: sentences[unit['id']][key] for key in sentence_fields
                                  if key in sentences.get(unit['id'], {})},
                               'aligned_units': [[round(item['start_s'], 3), round(item['end_s'], 3), item['text']]
                                                 for item in (unit.get('syllables') or unit.get('words') or [])]}
                              for unit in units],
            'boundary_cues': boundary_cues}


def build_jobs(manifest, scenario, mapping, acoustics, speaker_rows, user_audio, language):
    associations = validate_scene(scenario, mapping, manifest)
    replies = {reply['reply_id']: reply for reply in manifest['replies']}
    speaker = {row['reply_id']: row for row in speaker_rows}
    episode = manifest['episode']
    settings = {key: scenario[key] for key in ('background', 'relationship', 'dialogue_goal')}
    profile = scenario['voice_persona_profile']
    jobs, prior, turns, full_audio = [], [], [], []
    for source, association in zip(scenario['turns'], associations, strict=True):
        turn_id, reply_id = source['turn_id'], association['reply_id']
        reply = replies.get(reply_id)
        turn = {key: source[key] for key in ('turn_id', 'user_text')}
        turn.update(reply_id=reply_id, reply_text=reply_text(reply) if reply else '')
        turns.append(turn)
        skip = ('missing_verified_reply' if reply is None else 'reply_requires_review' if reply['review_flags']
                else None)
        audio, quality, omitted, windows = [], {}, {}, {}
        if not skip:
            audio = [audio_ref(reply_id, reply['audio'], 0, reply['audio_duration_s'])]
            full_audio.extend(audio)
            quality = quality_context(reply, acoustics.get(reply_id, {}))
            if not quality['boundary_cues']:
                omitted['transition_naturalness'] = ('single_sentence' if len(reply['sentence_units']) == 1
                                                     else 'boundary_evidence_unavailable')
            windows = speaker.get(reply_id, {}).get('window_consistency', {})
        jobs.append(grouped_task('audio_quality_turn', reply_id or turn_id,
                                 {'language': language, 'user_text': turn['user_text'], **quality},
                                 audio, omitted=omitted, skip=skip))
        context = {'language': language, 'scenario': settings, 'turn': turn, 'history': turns[:-1]}
        emotion = grouped_task('emotion_turn', turn_id, context,
                               [user_audio[turn_id], *audio] if turn_id in user_audio else audio,
                               skip=skip)
        voice = grouped_task('voice_turn', turn_id, {**context, 'voice_persona_profile': profile,
                                                    'speaker_windows': windows}, audio, skip=skip,
                             omitted={} if windows.get('pairs') else {'timbre_consistency': 'insufficient_speaker_windows'})
        jobs.extend((emotion, voice))
        prior.extend((emotion['task_id'], voice['task_id']))
    covered = {audio['ref_id'] for audio in full_audio}
    complete = episode['status'] == 'completed' and len(full_audio) == len(turns)
    unmapped = any(key not in covered and not reply['review_flags'] for key, reply in replies.items())
    skip = 'incomplete_episode_evidence' if not complete or unmapped else None
    # Keep positions for invalid embeddings so the adjacent-reply flag remains accurate.
    speaker_turns = [speaker.get(ref['ref_id'], {'status': 'missing'}) for ref in full_audio]
    pairs = compare_turns(speaker_turns, normalize_speakers)['pairs']
    context = {'language': language, 'scenario': settings, 'turns': turns}
    jobs.append(grouped_task('audio_episode', episode['id'],
                             {**context, 'voice_persona_profile': profile, 'speaker_pairs': pairs}, full_audio,
                             dependencies=prior, skip=skip or ('insufficient_replies' if len(full_audio) < 2 else None),
                             omitted={} if pairs else {'cross_turn_timbre_consistency': 'insufficient_speaker_pairs'}))
    jobs.append(grouped_task('persona_episode', episode['id'], {**context, 'persona_profile': scenario['persona_profile']},
                             skip=skip or ('incomplete_dialogue' if not all(turn['reply_text'] for turn in turns) else None)))
    return jobs


def text_evidence_turns(context, metric):
    return [*context['history'], context['turn']] if metric == 'scene_fit' else context['turns']


def quote_options(context, metric):
    return {f'{turn["turn_id"]}.{index}': [turn['turn_id'], phrase]
            for turn in text_evidence_turns(context, metric)
            for index, phrase in enumerate(
                (part.strip() for part in QUOTE_BOUNDARY.split(turn[TEXT_EVIDENCE[metric]]) if part.strip()), 1)}


def evidence_requirements(job):
    context = job['context']
    reply_ids = [ref['ref_id'] for ref in job['audio'] if ref['role'] == 'reply']
    requirements = {}
    for metric in job['rubric']:
        if metric in TEXT_EVIDENCE:
            role = '用户' if metric == 'scene_fit' else '助手'
            requirements[metric] = {'field': 'quote_ids',
                                    'format': f'从 options 选择能支撑理由的{role}原话 ID 数组，引用 ID 即可。',
                                    'options': quote_options(context, metric)}
        elif metric == 'timbre_consistency':
            requirements[metric] = {'field': 'window_ids',
                                    'format': '从 speaker_windows.pairs 照抄一对 window_ids，只填两个窗口 ID。',
                                    'example': context['speaker_windows']['pairs'][0]['window_ids']}
        elif metric not in ('prosody', 'transition_naturalness'):
            requirements[metric] = {'field': 'reply_spans',
                                    'format': '数组，每项为 [回复 ID, 起秒, 止秒]，使用该 WAV 自身时间轴。',
                                    'allowed_reply_ids': reply_ids}
            if job['task'] == 'audio_episode':
                requirements[metric]['format'] += '引用至少两条回复，跨轮音色须覆盖一个已给出的回复对。'
    return requirements


class HumDialBackend(Backend):
    def request(self, job, root, dependencies, timeout, retries=3):
        context = dict(job['context'])
        if dependencies:
            context['prior_turn_judgments'] = [
                {'turn_id': row['target'], 'task': row['task'], 'scores': row['scores'], 'reasons': row['reasons']}
                for row in dependencies if row['scores']]
        system = SYSTEM
        for metric, prompt in (('prosody', PROSODY_PROMPT), ('transition_naturalness', TRANSITION_PROMPT)):
            if metric in job['rubric']:
                system += f'\n\n{prompt}'
        if 'transition_naturalness' in job['rubric']:
            context['boundary_cues'] = [
                {key: value for key, value in cue.items()
                 if key != 'alignment_gap_s' or cue.get('estimated_pause_s') is not None}
                for cue in context['boundary_cues']]
        body = completion_body(system, {'rubric': job['rubric'], 'context': context,
                                        'evidence_requirements': evidence_requirements(job)},
                               job['audio'], root, self.model)
        return self.request_payload(body, timeout, retries)


def checked_quotes(context, metric, result):
    if 'quote_ids' in result:
        options = quote_options(context, metric)
        ids = result['quote_ids']
        if not isinstance(ids, list) or not ids or any(not isinstance(id_, str) or id_ not in options for id_ in ids):
            raise ValueError('quote_ids 须从本指标的原话选项中选择')
        return [options[id_] for id_ in dict.fromkeys(ids)]

    source = TEXT_EVIDENCE[metric]
    turns = text_evidence_turns(context, metric)
    texts = {turn['turn_id']: turn[source] for turn in turns}
    aliases = ({f'user_{turn_id}': turn_id for turn_id in texts} if metric == 'scene_fit'
               else {turn['reply_id']: turn['turn_id'] for turn in turns if turn.get('reply_id')})
    checked = []
    for item in result.get('evidence') or ():
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
            continue
        ref_id, quote = item
        turn_id = aliases.get(ref_id, ref_id)
        exact = transcript_quote(texts.get(turn_id, ''), quote)
        if exact and [turn_id, exact] not in checked:
            checked.append([turn_id, exact])
    if not checked:
        raise ValueError('证据须引用对应轮次的原话，重试时从 quote_ids 选项中选择')
    return checked


def checked_timbre_pair(job, result):
    windows = job['context']['speaker_windows']
    refs = {window['id']: window for window in windows['windows']}
    pairs = [pair['window_ids'] for pair in windows['pairs']]
    if 'window_ids' in result:
        ids = result['window_ids']
        if not isinstance(ids, list) or len(ids) != 2 or not all(isinstance(id_, str) for id_ in ids):
            raise ValueError('window_ids 须包含两个窗口 ID')
        pair = next((pair for pair in pairs if set(pair) == set(ids)), None)
    else:
        reply_ids = {ref['ref_id'] for ref in job['audio'] if ref['role'] == 'reply'}
        targets = set()
        for item in result.get('evidence') or ():
            if not isinstance(item, list):
                continue
            if len(item) == 2 and all(isinstance(id_, str) for id_ in item):
                if any(set(item) == set(pair) for pair in pairs):
                    targets.update(item)
                continue
            if len(item) != 3 or not isinstance(item[0], str) or not all(numeric(value) for value in item[1:]):
                continue
            ref_id, start, end = item
            if audio_span_in_reference(refs.get(ref_id), start, end):
                targets.add(ref_id)
            elif ref_id in reply_ids and start < end:
                matches = [id_ for id_, ref in refs.items()
                           if abs(start - ref['start_s']) <= EVIDENCE_ROUNDING_S
                           and abs(end - ref['end_s']) <= EVIDENCE_ROUNDING_S]
                if len(matches) == 1:
                    targets.add(matches[0])
        pair = next((pair for pair in pairs if set(pair) <= targets), None)
    if pair is None:
        raise ValueError('音色证据须选择 speaker_windows.pairs 中的一对窗口 ID')
    return [[id_, refs[id_]['start_s'], refs[id_]['end_s']] for id_ in pair]


def checked_evidence(job, metric, result):
    context = job['context']
    if metric in TEXT_EVIDENCE:
        return checked_quotes(context, metric, result)
    if metric == 'timbre_consistency':
        return checked_timbre_pair(job, result)

    refs = {ref['ref_id']: ref for ref in job['audio'] if ref['role'] == 'reply'}
    evidence = result.get('reply_spans', result.get('evidence'))
    checked = []
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, list) or len(item) != 3 or not isinstance(item[0], str):
                continue
            ref_id, start, end = item
            ref = refs.get(ref_id)
            if (ref and numeric(start) and numeric(end)
                    and start >= ref['start_s'] - EVIDENCE_ROUNDING_S
                    and end <= ref['end_s'] + EVIDENCE_ROUNDING_S):
                span = [ref_id, max(start, ref['start_s']), min(end, ref['end_s'])]
                if audio_span_in_reference(ref, *span[1:]) and span not in checked:
                    checked.append(span)
    if not checked:
        raise ValueError('缺少当前请求中有效的回复 ID 与回听区间')
    targets = {item[0] for item in checked}
    if job['task'] == 'audio_episode' and len(targets) < 2:
        raise ValueError('跨轮声音证据须引用至少两条回复')
    if metric == 'cross_turn_timbre_consistency' and not any(
            {pair['left_reply_id'], pair['right_reply_id']} <= targets for pair in context['speaker_pairs']):
        raise ValueError('跨轮音色证据须引用一个已计算相似度的回复对')
    return checked


def spoken_characters(value):
    return ''.join(char for char in value if char.isalnum()).casefold()


def aligned_highlight(context, phrase, start, end):
    needle = spoken_characters(phrase)
    if not needle:
        return False
    for sentence in context.get('sentence_cues', []):
        tokens = [(spoken_characters(text), first, last)
                  for first, last, text in sentence.get('aligned_units', [])]
        text = ''.join(token for token, _, _ in tokens)
        times = [(first, last) for token, first, last in tokens for _ in token]
        index = text.find(needle)
        while index >= 0:
            first = times[index][0]
            last = times[index + len(needle) - 1][1]
            if (first - HIGHLIGHT_CONTEXT_S <= start <= first + HIGHLIGHT_TOLERANCE_S
                    and last - HIGHLIGHT_TOLERANCE_S <= end <= last + HIGHLIGHT_CONTEXT_S
                    and start < last and end > first):
                return True
            index = text.find(needle, index + 1)
    return False


def prosody_penalty(issues):
    # An overlapping cluster of reports can describe the same audible event.
    total, end, penalty = 0, -1, 0
    for issue in sorted(issues, key=lambda item: item['span']):
        start, stop = issue['span']
        weight = PROSODY_PENALTIES[issue['severity']]
        if start >= end:
            total += penalty
            end, penalty = stop, weight
        else:
            end, penalty = max(end, stop), max(penalty, weight)
    return total + penalty


def score_prosody(job, result):
    checks, issues, reason = result['checks'], result['issues'], result['reason']
    if isinstance(checks, dict):
        # A positive subcheck still needs the usual aligned highlight to earn a 5.
        checks = {key: 'pass' if value == 'standout' else value for key, value in checks.items()}
    if (not nonempty(reason) or not isinstance(checks, dict) or checks.keys() != set(PROSODY_CHECKS)
            or any(value not in ('pass', 'problem', 'unknown') for value in checks.values())
            or not isinstance(issues, list)):
        raise ValueError('韵律检查须提供五项结论、理由和问题数组')
    ref, = job['audio']
    problems = {name for name, value in checks.items() if value == 'problem'}
    covered = set()
    for issue in issues:
        names, severity, span = issue['checks'], issue['severity'], issue['span']
        if (not isinstance(names, list) or not names or not set(names) <= problems
                or severity not in PROSODY_PENALTIES or not nonempty(issue['reason'])
                or not audio_span_in_reference(ref, *span)):
            raise ValueError('韵律问题须引用有效检查项、严重度和录音区间')
        covered.update(names)
    if covered != problems:
        raise ValueError('韵律问题项缺少可回听证据')
    row = {'reason': reason, 'checks': checks, 'issues': issues}
    if all(value == 'unknown' for value in checks.values()):
        return {**row, 'status': 'insufficient_evidence'}
    penalty = prosody_penalty(issues)
    score = max(1, 5 - penalty)
    if score == 5:
        highlight = result.get('highlight')
        span = highlight.get('span') if isinstance(highlight, dict) else None
        if (all(value == 'pass' for value in checks.values()) and isinstance(span, list) and len(span) == 2
                and audio_span_in_reference(ref, *span) and nonempty(highlight.get('phrase'))
                and nonempty(highlight.get('effect')) and aligned_highlight(job['context'], highlight['phrase'], *span)):
            row['highlight'] = highlight
        else:
            score = 4
            row['adjustment'] = 'standout_not_supported_by_alignment'
    return {**row, 'status': 'scored', 'score': score, 'deduction': penalty}


def score_transitions(job, result):
    cues = {cue['id']: cue for cue in job['context']['boundary_cues']}
    submitted = result['boundaries']
    if not isinstance(submitted, list):
        raise ValueError('句间衔接须返回逐句界结果数组')
    by_id = {item['boundary_id']: item for item in submitted}
    if len(by_id) != len(submitted) or by_id.keys() != cues.keys():
        missing = ', '.join(sorted(cues.keys() - by_id.keys())) or '无'
        raise ValueError(f'每个候选句界须恰好评一次。缺少：{missing}。请检查多余或重复的 ID。')
    ref, = job['audio']
    rows = []
    for boundary_id, cue in cues.items():
        item = by_id[boundary_id]
        score, reason, span, issue_types = (item[key] for key in ('score', 'reason', 'span', 'issue_types'))
        if not nonempty(reason) or not isinstance(issue_types, list) or any(
                issue not in TRANSITION_ISSUES for issue in issue_types):
            raise ValueError(f'{boundary_id} 须给出具体理由和有效问题类型')
        if score is None:
            if span != [] or issue_types:
                raise ValueError(f'{boundary_id} 证据不足时，区间和问题类型须留空')
            status = 'insufficient_evidence'
        else:
            if not rating(score) or bool(issue_types) != (score <= 3):
                raise ValueError(f'{boundary_id} 须给出 1–5 整数分，仅 1–3 分填写问题类型')
            window = cue['window_s']
            if (not isinstance(span, list) or len(span) != 2 or not audio_span_in_reference(ref, *span)
                    or window is None or not window[0] - .01 <= span[0] < cue['left_end_s']
                    or not cue['right_start_s'] < span[1] <= window[1] + .01):
                raise ValueError(f'{boundary_id} 的回听区间须在本句界窗口内并覆盖前句尾和后句起声')
            status = 'scored'
        rows.append({'boundary_id': boundary_id, 'status': status, 'score': score,
                     'reason': reason, 'span': span, 'issue_types': issue_types})
    values = [row['score'] for row in rows if row['status'] == 'scored']
    summary = {'boundaries': rows, 'boundary_count': len(rows), 'scored_boundary_count': len(values)}
    if not values:
        return {**summary, 'status': 'insufficient_evidence', 'reason': '所有候选句界均缺少可评证据。'}
    worst = min(values)
    return {**summary, 'status': 'scored', 'score': mean(values), 'worst_score': worst,
            'worst_boundary_ids': [row['boundary_id'] for row in rows if row['score'] == worst],
            'reason': f'已评分 {len(values)}/{len(rows)} 个句界，衔接分为有效句界的均值。'}


def validate_metric(job, metric, result):
    if metric == 'prosody':
        return score_prosody(job, result)
    if metric == 'transition_naturalness':
        return score_transitions(job, result)
    level, reason = result['level'], result['reason']
    if not nonempty(reason):
        raise ValueError('缺少具体理由')
    if level == 'insufficient_evidence':
        return {'status': level, 'reason': reason}
    evidence = checked_evidence(job, metric, result)
    checked = {'status': 'scored', 'score': LEVELS[level], 'level': level, 'reason': reason, 'evidence': evidence}
    if level == 'standout':
        if nonempty(result.get('highlight')):
            checked['highlight'] = result['highlight']
        else:
            checked.update(level='good', score=LEVELS['good'], adjustment='standout_evidence_missing')
    return checked


def result_metrics(job, raw):
    if not isinstance(raw, dict):
        raise ValueError('评审结果须为 JSON 对象')
    metrics = {}
    for metric in job['rubric']:
        try:
            metrics[metric] = validate_metric(job, metric, raw[metric])
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            metrics[metric] = {'status': 'failed', 'reason': str(error)}
    return metrics


def parse_grouped_response(raw):
    text = raw.strip()
    fenced = JSON_FENCE.fullmatch(text)
    try:
        return json.loads(fenced[1] if fenced else text)
    except json.JSONDecodeError as error:
        raise ValueError(f'无效 JSON（第 {error.lineno} 行第 {error.colno} 列）：{error.msg}。'
                         '请完整返回对象，reason 和 highlight 用中文引号或直接概述。') from error


def run_grouped(jobs, directory, output, backend, retry_failed):
    results = {}
    for index, job in enumerate(jobs, 1):
        job_id = job['task_id']
        path = output / f'{index:06d}.json'
        marker = output / f'{index:06d}.started.json'
        row = load(path) if path.is_file() else {key: job[key] for key in ('task_id', 'task', 'target')}
        if row['task_id'] != job_id:
            raise ValueError(f'进度文件任务 ID 不匹配：{path}')
        metrics = row.get('metrics', {})
        selected = {key: rule for key, rule in job['rubric'].items() if key not in metrics or
                    retry_failed and metrics[key]['status'] in ('failed', 'interrupted')}
        if path.is_file() and not selected:
            results[job_id] = row
            continue
        metrics.update({key: {'status': 'not_applicable' if reason == 'single_sentence' else 'skipped', 'reason': reason}
                        for key, reason in job['omitted'].items()})
        if selected:
            attempt = {'metrics': list(selected), 'evidence_revision': EVIDENCE_REVISION}
            try:
                if marker.exists() and not retry_failed:
                    metrics.update(dict.fromkeys(selected, {'status': 'interrupted', 'reason': '上次请求已开始，结果未知'}))
                else:
                    save_json_file(marker, {'task_id': job_id, 'metrics': list(selected)}, overwrite=True)
                    request = {**job, 'rubric': selected}
                    if retry_failed:
                        feedback = {key: metrics[key]['reason'] for key in selected if key in metrics}
                        request['context'] = {**job['context'], 'previous_validation_errors': feedback}
                    raw, reported, request_id = backend.request(request, directory,
                                                                [results[dep] for dep in job['depends_on']], 120)
                    attempt.update(raw_response=raw, reported_model=reported, request_id=request_id)
                    metrics.update(result_metrics(request, parse_grouped_response(raw)))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, wave.Error) as error:
                attempt['error'] = str(error)
                metrics.update(dict.fromkeys(selected, {'status': 'failed', 'reason': str(error)}))
            row.setdefault('attempts', []).append(attempt)
        statuses = {item['status'] for item in metrics.values()}
        status = ('partial' if 'scored' in statuses and statuses & {'failed', 'interrupted'} else
                  next(value for value in ('failed', 'interrupted', 'scored', 'insufficient_evidence', 'skipped')
                       if value in statuses))
        row.update(status=status, model=backend.model, metrics=metrics,
                   scores={key: item['score'] for key, item in metrics.items() if item['status'] == 'scored'},
                   reasons={key: item['reason'] for key, item in metrics.items() if item['status'] == 'scored'})
        temporary = path.with_suffix('.tmp')
        save_json_file(temporary, row, overwrite=True)
        temporary.replace(path)
        if marker.exists() and 'interrupted' not in statuses:
            marker.unlink()
        results[job_id] = row
    return list(results.values())
