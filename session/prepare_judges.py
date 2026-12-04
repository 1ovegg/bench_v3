"""Prepare evidence-linked audio and text judge tasks from an evaluation manifest."""
import argparse
import hashlib
import math
import os
from pathlib import Path
from statistics import median
import wave

from evaluation_common import load_evaluation_manifest, write_new_json
from export_replies import load
from extract_acoustics import ACTIVITY_DBFS, FRAME_S, MIN_PAUSE_S, PITCH_FLOOR_HZ
from prosody_evidence import (PROSODY_EVIDENCE_VERSION, PROSODY_RUBRICS, compact_prosody_context, compress_track,
                              prosody_evidence, slice_track)
from scenario import validate_scenario


TRANSITION_EVIDENCE_VERSION = 'boundary_v2'
EMOTION_TURN_EVIDENCE_VERSION = 'emotion_turn_v3'

RUBRICS = {
    'prosody': PROSODY_RUBRICS,
    'transition': {'transition_naturalness': '结合句型、语义和听感，核对边界两侧的语速、停顿、音高和能量变化，评价前句收尾、过渡和后句起声是否自然。'},
    'timbre_turn': {'timbre_consistency': '试听当前回复，结合有效语音窗口的两两余弦相似度，评价回复内部的音色是否连贯。'},
    'emotion_turn': {'scene_fit': '结合用户当前情绪和场景评价回应是否合宜。',
                     'audio_expression': '试听当前回复，评价语气是否清楚体现本轮允许的情感表达，以及强度是否合适。',
                     'text_audio_match': '评价回复文本的情感意图和实际声音表达是否协调。'},
    'emotion_episode': {'emotion_coherence': '评价多轮情感是否随用户状态合理变化，定位不合理突变或连续偏离。按顺序试听所有回复，并参照逐轮评审。'},
    'voice_turn': {'voice_fit': '评价当前声音是否符合预设的声音角色。',
                   'voice_style': '评价核心声音风格是否可辨，并说明声学或听感证据。',
                   'context_adaptation': '评价声音是否适应用户情绪和当前任务，并保持角色核心属性。'},
    'voice_episode': {'voice_stability': '结合首轮和后续所有回复评估核心声音风格的稳定性。允许符合场景的灵活变化。'},
    'persona_episode': {'persona_adherence': '基于完整对话判断身份、核心性格、语言风格、行为和约束的遵循程度。指出具体轮次。'},
}


def relative_path(path, root):
    path = path.resolve(strict=True)
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:  # Windows paths on separate drives
        return path.as_posix()


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def keyed(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'重复的 {key}')
    return indexed


def reply_text(reply):
    return reply['asr'].get('text') or reply.get('text') or ''


def audio_ref(ref_id, path, start, end, role='reply'):
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError(f'无效的音频区间：{ref_id}')
    return {'ref_id': ref_id, 'file': path, 'start_s': start, 'end_s': end, 'role': role}


def task(kind, target, context, audio=(), *, depends_on=(), skip=None):
    return {'task_id': f'{kind}/{target}', 'task': kind, 'target': target, 'rubric': RUBRICS[kind],
            'status': 'skipped' if skip else 'ready', 'skip_reason': skip,
            'context': context, 'audio': list(audio), 'depends_on': list(depends_on)}


def transition_tracks(track, window, left_end, right_start):
    if not window:
        return {}
    start, end = window
    tracks = {}
    for side, (left, right) in {'left_tail': (start, left_end), 'right_head': (right_start, end)}.items():
        tracks[side] = {}
        for name, width in (('pitch_hz', 3 / PITCH_FLOOR_HZ), ('rms_dbfs', FRAME_S)):
            if name in track:
                values = slice_track(track[name], max(left, start + width / 2), min(right, end - width / 2))
                compact = compress_track(values)
                if any(value is not None for value in compact['values']):
                    tracks[side][name] = compact
    return tracks


def transition_sentence_summary(features, edge):
    summary = {}
    for source, key in (('f0_hz', 'f0_median_hz'), ('rms_dbfs', 'rms_median_dbfs'),
                        ('syllable_durations_s', 'syllable_median_duration_s')):
        value = (features.get(source) or {}).get('median')
        if value is not None:
            summary[key] = round(value, 4)
    for key in ('duration_s', 'orthographic_units_per_active_s', 'syllables_per_aligned_speech_s',
                f'{edge}_syllable_s'):
        if features.get(key) is not None:
            summary[key] = round(features[key], 4)
    return summary


def transition_local_pace(boundary, left, right):
    if not boundary['window_s']:
        return {}
    start, end = boundary['window_s']
    pace = {}
    for side, features, low, high, edge in (
        ('left_tail', left, start, boundary['left_end_s'], slice(-3, None)),
        ('right_head', right, boundary['right_start_s'], end, slice(3)),
    ):
        label = 'word' if features.get('words') else 'syllable'
        syllables = [row for row in features.get(f'{label}s', []) if low <= row['start_s'] < row['end_s'] <= high][edge]
        if len(syllables) < 2:
            continue
        durations = [row['end_s'] - row['start_s'] for row in syllables]
        pace[side] = {'window_s': [syllables[0]['start_s'], syllables[-1]['end_s']],
                      f'{label}_count': len(syllables), f'median_{label}_s': round(median(durations), 4),
                      f'{label}s_per_aligned_speech_s': round(len(syllables) / sum(durations), 2)}
    return pace


def check_feature_scope(manifest, features):
    if features['episode'] != manifest['episode'] or features.get('metric') != 'acoustic_features':
        raise ValueError('声学特征文件与评测清单不属于同一 Episode')
    replies = keyed(manifest['replies'], 'reply_id')
    extracted = keyed(features['replies'], 'reply_id')
    if replies.keys() != extracted.keys():
        raise ValueError('声学特征文件中的回复列表与评测清单不匹配')
    for reply_id, reply in replies.items():
        evidence = extracted[reply_id]
        if evidence['review_flags'] != reply['review_flags'] or (reply['review_flags'] and evidence['status'] == 'extracted'):
            raise ValueError(f'声学特征与清单的回复完整性状态不一致：{reply_id}')
        if evidence['status'] != 'extracted':
            continue
        units = [(unit['id'], unit['start_s'], unit['end_s'], unit['boundary_method'], unit.get('syllables'))
                 for unit in reply['sentence_units']]
        measured = [(unit['unit_id'], unit['start_s'], unit['end_s'], unit['boundary_method'], unit.get('syllables'))
                    for unit in evidence['sentences']]
        boundaries = [(b['id'], b['left_unit_id'], b['right_unit_id'], b['left_end_s'], b['right_start_s'])
                      for b in reply['sentence_boundaries']]
        measured_boundaries = [(b['id'], b['left_unit_id'], b['right_unit_id'], b['left_end_s'], b['right_start_s'])
                               for b in evidence['boundaries']]
        if units != measured or boundaries != measured_boundaries or not math.isclose(
                reply['audio_duration_s'], evidence['turn']['duration_s'], rel_tol=0, abs_tol=0.0001):
            raise ValueError(f'声学特征与清单的回复时长、句界或顺序不一致：{reply_id}')
    return extracted


def quality_tasks(replies, acoustics, paths):
    tasks, coverage = [], []
    for reply in replies:
        reply_id = reply['reply_id']
        evidence = acoustics[reply_id]
        state = evidence['status'] if evidence['status'] != 'extracted' else (
            'available' if reply['sentence_units'] else 'no_sentence_alignment')
        coverage.append({'reply_id': reply_id, 'status': state, 'asr_status': reply['asr']['status'],
                         'review_flags': reply['review_flags']})
        if state != 'available':
            continue
        units = reply['sentence_units']
        by_id = keyed(units, 'id')
        measured_by_id = keyed(evidence['sentences'], 'unit_id')
        for i, (unit, measured) in enumerate(zip(units, evidence['sentences'])):
            start, end = unit['start_s'], unit['end_s']
            context = {'reply_text': reply_text(reply), 'target_sentence': unit['text'],
                       'previous_sentence': units[i - 1]['text'] if i else None,
                       'next_sentence': units[i + 1]['text'] if i + 1 < len(units) else None,
                       'alignment': {'method': unit['boundary_method'],
                                     'word_or_syllable_alignment_available': bool(measured.get('syllable_count') or measured.get('word_count'))},
                       'prosody_evidence_version': PROSODY_EVIDENCE_VERSION,
                       'feature_parameters': {'activity_threshold_dbfs': ACTIVITY_DBFS,
                                              'minimum_detected_pause_s': MIN_PAUSE_S},
                       'acoustic_features': measured,
                       **prosody_evidence(evidence['track'], start, end, measured)}
            tasks.append(task('prosody', f'{reply_id}/{unit["id"]}', compact_prosody_context(context),
                              [audio_ref(reply_id, paths[reply_id], start, end)]))
        for boundary in evidence['boundaries']:
            left, right = by_id[boundary['left_unit_id']], by_id[boundary['right_unit_id']]
            left_measured, right_measured = measured_by_id[left['id']], measured_by_id[right['id']]
            window = boundary['window_s']
            context = {'reply_text': reply_text(reply), 'previous_sentence': left['text'], 'next_sentence': right['text'],
                       'previous_boundary_method': left['boundary_method'], 'next_boundary_method': right['boundary_method'],
                       'transition_evidence_version': TRANSITION_EVIDENCE_VERSION, 'acoustic_features': boundary,
                       'local_pace': transition_local_pace(boundary, left_measured, right_measured),
                       'sentence_summaries': {
                           'previous': transition_sentence_summary(left_measured, 'final'),
                           'next': transition_sentence_summary(right_measured, 'initial'),
                       },
                       'edge_tracks': transition_tracks(evidence['track'], window, boundary['left_end_s'],
                                                        boundary['right_start_s'])}
            if window and not 0 <= window[0] <= boundary['left_end_s'] <= boundary['right_start_s'] <= window[1] <= reply['audio_duration_s']:
                raise ValueError(f'句间窗口与原回复时间轴不一致：{reply_id}/{boundary["id"]}')
            tasks.append(task('transition', f'{reply_id}/{boundary["id"]}', context,
                              [audio_ref(reply_id, paths[reply_id], *window)] if window else (),
                              skip='alignment_requires_review' if window is None else None))
    return tasks, coverage


def timbre_tasks(manifest, manifest_path, speaker_report, acoustics, paths, diagnostic):
    if (speaker_report.get('metric') != 'speaker_embedding_cosine'
            or speaker_report.get('episode') != manifest['episode']
            or speaker_report.get('diagnostic') != diagnostic
            or speaker_report.get('evaluation_manifest_sha256') != digest(manifest_path)):
        raise ValueError('音色滑窗产物与本次评测清单不匹配，请用同一评测清单重新提取')
    protocol = speaker_report['window_protocol']
    if protocol.get('pairing') != 'all_pairs':
        raise ValueError('逐回复音色评审需要两两窗口相似度')
    measured = keyed(speaker_report['replies'], 'reply_id')
    if measured.keys() != {reply['reply_id'] for reply in manifest['replies']}:
        raise ValueError('音色滑窗产物的回复列表与评测清单不匹配')

    tasks = []
    for reply in manifest['replies']:
        reply_id = reply['reply_id']
        evidence = measured[reply_id].get('window_consistency', {})
        skip = None
        if reply['review_flags']:
            skip = 'reply_requires_review'
        elif not evidence.get('pairs'):
            skip = 'insufficient_speaker_windows' if evidence else 'missing_speaker_window_evidence'
        audio = [] if skip else [audio_ref(reply_id, paths[reply_id], 0, reply['audio_duration_s'])]
        context = {'speaker_windows': evidence, 'window_protocol': protocol,
                   'acoustic_features': acoustics[reply_id].get('turn')}
        tasks.append(task('timbre_turn', reply_id, context, audio, skip=skip))
    return tasks


def validate_scene(scenario, mapping, manifest):
    episode = manifest['episode']
    validate_scenario(scenario, {clip['id'] for clip in manifest['user_clips']})
    if scenario['scenario_id'] != episode['scenario_id'] or mapping['episode_id'] != episode['id']:
        raise ValueError('场景或话轮映射与本次运行不匹配')
    if mapping.get('verified') is not True:
        raise ValueError('高级评审需要已核验的场景话轮与模型回复关联')
    turns = keyed(scenario['turns'], 'turn_id')
    assignments = keyed(mapping['turns'], 'turn_id')
    reply_order = {reply['reply_id']: i for i, reply in enumerate(manifest['replies'])}
    if assignments.keys() != turns.keys():
        raise ValueError('话轮映射必须覆盖场景话轮')
    ordered = [assignments[turn_id] for turn_id in turns]
    assigned = [row['reply_id'] for row in ordered if row['reply_id'] is not None]
    if len(assigned) != len(set(assigned)) or set(assigned) - reply_order.keys():
        raise ValueError('话轮映射必须覆盖场景话轮，且每条已映射回复须唯一有效')
    if assigned != sorted(assigned, key=reply_order.__getitem__):
        raise ValueError('已映射回复的顺序须与运行中的回复时间顺序一致')
    return ordered


def scenario_tasks(scenario, mapping, manifest, acoustics, paths, reference=None):
    associations = validate_scene(scenario, mapping, manifest)
    settings = {key: scenario[key] for key in ('background', 'relationship', 'dialogue_goal')}
    replies = keyed(manifest['replies'], 'reply_id')
    turns, full_audio, tasks = [], [], []
    for scene_turn, association in zip(scenario['turns'], associations):
        turn_id, reply_id = scene_turn['turn_id'], association['reply_id']
        reply = replies.get(reply_id)
        selected_text = reply_text(reply) if reply else ''
        turn = {key: scene_turn[key] for key in ('turn_id', 'user_clip_id', 'user_text', 'user_emotion',
                                               'expected_intent', 'expected_intensity', 'allowed_variation')}
        turn.update(reply_id=reply_id, reply_text=selected_text,
                    acoustic_features=acoustics[reply_id].get('turn') if reply else None)
        dialogue_turn = {key: turn[key] for key in ('turn_id', 'user_text', 'reply_id', 'reply_text')}
        skip = 'missing_verified_reply' if reply is None else ('reply_requires_review' if reply['review_flags'] else None)
        audio = [] if skip else [audio_ref(reply_id, paths[reply_id], 0, reply['audio_duration_s'])]
        full_audio.extend(audio)
        history = [{key: row[key] for key in dialogue_turn} for row in turns]
        tasks.append(task('emotion_turn', turn_id, {'scenario': settings, 'history': history, 'turn': turn,
                                                   'emotion_evidence_version': EMOTION_TURN_EVIDENCE_VERSION},
                          audio, skip=skip or ('missing_reply_text' if not selected_text else None)))
        tasks.append(task('voice_turn', turn_id, {'scenario': settings, 'history': history, 'turn': turn,
                                                'voice_persona_profile': scenario['voice_persona_profile']},
                          [*audio, reference] if reference and audio else audio,
                          skip=skip or ('missing_reply_text' if not selected_text else None)
                          or ('missing_acoustic_evidence' if turn['acoustic_features'] is None else None)))
        turns.append(turn)
    episode_id = manifest['episode']['id']
    complete = manifest['episode']['status'] == 'completed' and len(full_audio) == len(turns)
    mapped = {turn['reply_id'] for turn in turns}
    unmapped = [reply_id for reply_id in replies.keys() - mapped if not replies[reply_id]['review_flags']]
    episode_skip = 'incomplete_episode_evidence' if not complete else ('unmapped_complete_replies' if unmapped else None)
    for kind, dependency in (('emotion_episode', 'emotion_turn'), ('voice_episode', 'voice_turn')):
        context = {'scenario': settings, 'turns': turns, 'unmapped_reply_ids': sorted(unmapped)}
        if kind == 'voice_episode':
            context.update(voice_persona_profile=scenario['voice_persona_profile'], first_reply_anchor=turns[0]['reply_id'])
        tasks.append(task(kind, episode_id, context,
                          [*full_audio, reference] if reference and kind == 'voice_episode' else full_audio,
                          depends_on=[f'{dependency}/{turn["turn_id"]}' for turn in turns],
                          skip=episode_skip))
    dialogue = [{key: turn[key] for key in ('turn_id', 'user_text', 'reply_text')} for turn in turns]
    tasks.append(task('persona_episode', episode_id, {'scenario': settings, 'persona_profile': scenario['persona_profile'],
                                                      'dialogue': dialogue, 'unmapped_reply_ids': sorted(unmapped)},
                      skip=episode_skip or ('incomplete_dialogue' if not all(row['reply_text'] for row in dialogue) else None)))
    return tasks


def prepare(manifest_path, acoustic_path, output, diagnostic=False, scenario_path=None, mapping_path=None,
            speaker_path=None):
    manifest = load_evaluation_manifest(manifest_path, diagnostic)
    feature_report = load(acoustic_path)
    if feature_report['diagnostic'] != diagnostic:
        raise ValueError('声学特征文件的诊断模式与本次评审不一致')
    acoustics = check_feature_scope(manifest, feature_report)
    root = output.parent
    paths = {reply['reply_id']: relative_path(manifest_path.parent / reply['audio'], root) for reply in manifest['replies']}
    tasks, coverage = quality_tasks(manifest['replies'], acoustics, paths)
    sources = {'evaluation_manifest': relative_path(manifest_path, root), 'acoustic_features': relative_path(acoustic_path, root)}
    meta = {}
    if speaker_path:
        speaker_report = load(speaker_path)
        tasks.extend(timbre_tasks(manifest, manifest_path, speaker_report, acoustics, paths, diagnostic))
        sources['speaker_consistency'] = relative_path(speaker_path, root)
        meta['timbre_evidence_protocol'] = {key: speaker_report[key] for key in (
            'window_protocol', 'model', 'model_sha256', 'vad', 'min_speech_s', 'sample_rate')}
    if scenario_path:
        expected = manifest['episode'].get('scenario_sha256')
        if not expected or digest(scenario_path) != expected:
            raise ValueError('联合场景须与采集时登记的场景文件一致')
        scenario = load(scenario_path)
        reference = None
        if scenario.get('voice_reference_wav'):
            path = scenario_path.parent / scenario['voice_reference_wav']
            with wave.open(str(path), 'rb') as reader:
                duration = reader.getnframes() / reader.getframerate()
            reference = audio_ref('voice_reference', relative_path(path, root), 0, duration, 'reference')
        tasks.extend(scenario_tasks(scenario, load(mapping_path), manifest, acoustics, paths, reference))
        sources.update(scenario=relative_path(scenario_path, root), turn_map=relative_path(mapping_path, root))
    return {'schema_version': '1.0', 'rubric_version': '1.0', 'prosody_evidence_version': PROSODY_EVIDENCE_VERSION, **meta,
            'episode': manifest['episode'], 'diagnostic': diagnostic,
            'sources': sources, 'source_sha256': {key: digest(root / path) for key, path in sources.items()},
            'quality_reply_coverage': coverage, 'advanced_status': 'prepared' if scenario_path else 'scenario_and_turn_map_required',
            'jobs': tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--acoustics', type=Path)
    parser.add_argument('--speaker', type=Path, help='包含当前评测清单对应滑窗结果的 speaker_consistency.json')
    parser.add_argument('--scenario', type=Path)
    parser.add_argument('--turn-map', type=Path)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if bool(args.scenario) != bool(args.turn_map):
        parser.error('--scenario 和 --turn-map 须同时指定')
    manifest = args.manifest.resolve()
    output = args.output.resolve() if args.output else manifest.with_name('judge_inputs.json')
    try:
        report = prepare(manifest, args.acoustics.resolve() if args.acoustics else manifest.with_name('acoustic_features.json'),
                         output, args.diagnostic, args.scenario, args.turn_map, args.speaker)
        write_new_json(output, report)
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f'评审任务准备失败：{exc}\n')
    print(f'Judge inputs: {output} ({sum(job["status"] == "ready" for job in report["jobs"])} ready)')


if __name__ == '__main__':
    main()
