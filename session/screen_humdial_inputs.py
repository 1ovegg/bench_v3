"""Audit local HumDial Task 3 transcripts and export complete, question-free dialogues."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
import unicodedata
import wave

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from prepare_judges import digest
from run_humdial_task3 import DATASET


LANGUAGES = ('zh', 'en')
PRIMARY = {'zh': 'funasr_zh.jsonl', 'en': 'whisper_en.jsonl'}
REVIEW = {'zh': 'whisper_zh_review.jsonl', 'en': 'whisper_en_review.jsonl'}
DECISIONS = {'pass', 'audio_text_mismatch', 'missing_boundary_content', 'uncertain_boundary', 'invalid_audio'}
TOKEN = re.compile(r"[\u3400-\u9fff]|[a-z0-9]+(?:'[a-z]+)?")
EVENT = re.compile(r'\[[^\]]*\]|【[^】]*】')


def load_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


@lru_cache(maxsize=1)
def english_normalizer():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer({})


def tokens(text, language):
    normalized = unicodedata.normalize('NFKC', text).lower().replace('’', "'")
    normalized = EVENT.sub('', normalized)
    if language == 'en':
        normalized = english_normalizer()(normalized)
    return tuple(TOKEN.findall(normalized))


def turn_key(dialogue, turn):
    return f'{dialogue["dialogue_id"]}/{turn["turn_id"]}'


def wave_evidence(path, expected):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
            raise ValueError(f'Expected mono PCM16: {path}')
        rate, count = wav.getframerate(), wav.getnframes()
        samples = np.frombuffer(wav.readframes(count), dtype='<i2')
    duration = len(samples) / rate
    frame_length = rate // 100
    frames = samples[:len(samples) // frame_length * frame_length].astype(np.float32).reshape(-1, frame_length)
    if not len(frames):
        raise ValueError(f'Audio shorter than 10 ms: {path}')
    levels = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), 1) / 32768)
    active = np.flatnonzero(levels >= max(-47, np.percentile(levels, 85) - 24))
    return {'duration_s': round(duration, 4), 'metadata_delta_s': round(duration - expected, 4),
            'wav_frames_complete': count == len(samples),
            'leading_quiet_s': round(active[0] / 100, 2) if active.size else None,
            'trailing_quiet_s': round((len(levels) - active[-1] - 1) / 100, 2) if active.size else None,
            'first_20ms_dbfs': round(float(np.max(levels[:2])), 1),
            'last_20ms_dbfs': round(float(np.max(levels[-2:])), 1)}


def similarity(reference, hypothesis):
    return round(Levenshtein.normalized_similarity(reference, hypothesis), 4)


def missing_edge(reference, hypothesis, *, end):
    if not end:
        reference, hypothesis = reference[::-1], hypothesis[::-1]
    min_prefix = max(3, math.ceil(len(reference) * .25))
    max_gap = min(len(reference) - min_prefix, len(reference) - len(hypothesis) + 7)
    full_distance = Levenshtein.distance(reference, hypothesis)
    options = []
    for gap in range(1, max_gap + 1):
        prefix = reference[:-gap]
        distance = Levenshtein.distance(prefix, hypothesis)
        prefix_similarity = similarity(prefix, hypothesis)
        if distance < full_distance and prefix_similarity >= .70:
            options.append((distance, gap, prefix_similarity))
    if not options:
        return None
    distance, gap, prefix_similarity = min(options)
    missing = reference[-gap:]
    return {'tokens': list(missing if end else missing[::-1]), 'count': gap,
            'remaining_similarity': prefix_similarity, 'edit_improvement': full_distance - distance}


def compare(raw, reference, others, language, audio):
    hypothesis = tokens(raw['text'], language)
    score = similarity(reference, hypothesis)
    head = missing_edge(reference, hypothesis, end=False)
    tail = missing_edge(reference, hypothesis, end=True)
    other = None
    if hypothesis and score < .88:
        match = process.extractOne(hypothesis, others, scorer=Levenshtein.normalized_similarity,
                                   score_cutoff=max(.65, score + .12))
        if match:
            _, alternative_score, alternative_key = match
            other = {'id': alternative_key, 'similarity': round(alternative_score, 4)}

    flags = []
    if not hypothesis or not reference or score < (.79 if language == 'zh' else .80):
        flags.append('low_text_agreement')
    if other:
        flags.append('closer_reference')
    minimum_block = 6 if language == 'zh' else 4
    gaps = [{'reference': list(reference[op.src_start:op.src_end]),
             'transcript': list(hypothesis[op.dest_start:op.dest_end])}
            for op in Levenshtein.opcodes(reference, hypothesis)
            if op.tag != 'equal' and 0 < op.src_start < op.src_end < len(reference)
            and op.src_end - op.src_start >= minimum_block]
    if gaps:
        flags.append('unmatched_internal_span')
    minimum = 3 if language == 'zh' else 2
    for side, edge, silence, level in (('start', head, audio['leading_quiet_s'], audio['first_20ms_dbfs']),
                                       ('end', tail, audio['trailing_quiet_s'], audio['last_20ms_dbfs'])):
        at_boundary = silence is not None and silence <= .05
        if edge and (edge['count'] >= minimum or at_boundary) and edge['edit_improvement'] >= minimum - 1:
            flags.append(f'missing_{side}')
        if silence is not None and silence <= .01 and level >= -40:
            flags.append(f'active_at_{side}')
    if not audio['wav_frames_complete'] or abs(audio['metadata_delta_s']) > .15:
        flags.append('wav_duration_mismatch')
    if audio['leading_quiet_s'] is None:
        flags.append('no_active_audio')
    return {'backend': raw['backend'], 'transcript': raw['text'], 'similarity': score,
            'missing_start': head, 'missing_end': tail, 'closer_reference': other, 'unmatched_internal_spans': gaps,
            'flags': flags}


def asr_index(path):
    rows = load_jsonl(path) if path.is_file() else []
    indexed = {row['id']: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f'Duplicate transcript keys: {path}')
    return indexed


def collect(dataset, audit, language):
    source = dataset / language
    dialogues = load_jsonl(source / 'task3.jsonl')
    primary = asr_index(audit / PRIMARY[language])
    review = asr_index(audit / REVIEW[language])
    items = [(turn_key(row, turn), turn, i == len(row['turns']) - 1)
             for row in dialogues for i, turn in enumerate(row['turns'])]
    refs = {key: tokens(turn['text'], language) for key, turn, _ in items}
    if len(refs) != len(items) or (primary.keys() | review.keys()) - refs.keys():
        raise ValueError(f'Unexpected or duplicate turn keys for {language}')
    audio_paths = {source / turn['split_audio_file'] for _, turn, _ in items}
    if len(audio_paths) != len(items) or audio_paths != set(source.rglob('*.wav')):
        raise ValueError(f'Incorrect WAV inventory for {language}')

    records = []
    for key, turn, is_question in items:
        if key not in primary:
            continue
        path = source / turn['split_audio_file']
        audio = wave_evidence(path, turn['segment_duration'])
        others = {other_key: value for other_key, value in refs.items() if key != other_key}
        asr = compare(primary[key], refs[key], others, language, audio)
        second = compare(review[key], refs[key], others, language, audio) if key in review else None
        records.append({'id': key, 'language': language, 'file': turn['split_audio_file'],
                        'reference': turn['text'], 'is_final_question': is_question,
                        'audio': audio, 'primary': asr, 'review_asr': second})
    return dialogues, records


def export(dataset, destination, audit, collected, decisions):
    source_keys = {record['id'] for _, records in collected.values() for record in records if not record['is_final_question']}
    if decisions.keys() - source_keys:
        raise ValueError(f'Unknown decision IDs: {sorted(decisions.keys() - source_keys)}')
    for key, decision in decisions.items():
        if decision.get('decision') not in DECISIONS or not decision.get('reason'):
            raise ValueError(f'Invalid decision for {key}')
    indexes = {}
    summary = {'source': str(dataset), 'source_index_sha256': {}, 'languages': {}, 'excluded_dialogues': []}
    for language, (dialogues, records) in collected.items():
        expected = sum(len(row['turns']) for row in dialogues)
        if len(records) != expected:
            raise ValueError(f'Incomplete {language} transcripts: {len(records)}/{expected}')
        unresolved = [r['id'] for r in records if not r['is_final_question'] and r['primary']['flags'] and not r['review_asr']]
        if unresolved:
            raise ValueError(f'Missing secondary ASR results: {unresolved}')
        records_by_id = {record['id']: record for record in records}
        summary['source_index_sha256'][language] = digest(dataset / language / 'task3.jsonl')
        kept = []
        for dialogue in dialogues:
            body, question = dialogue['turns'][:-1], dialogue['turns'][-1]
            records_by_id[turn_key(dialogue, question)].update(decision='final_question_removed', retained=False)
            body_records = [records_by_id[turn_key(dialogue, turn)] for turn in body]
            for record in body_records:
                decision = decisions.get(record['id'])
                if decision:
                    record.update(decision)
                elif record['primary']['flags']:
                    raise ValueError(f'Review decision missing for {record["id"]}')
                else:
                    record['decision'] = 'pass'
            issues = [record for record in body_records if record['decision'] != 'pass']
            included = not issues
            for record in body_records:
                record['retained'] = included
            if included:
                row = {key: value for key, value in dialogue.items() if key not in ('audio_file', 'textgrid_file')}
                kept.append({**row, 'duration': body[-1]['end_time'], 'turns': body, 'terminal_question_removed': True})
            else:
                summary['excluded_dialogues'].append({'dialogue_id': dialogue['dialogue_id'], 'language': language,
                                  'issues': [{key: record[key] for key in ('id', 'decision', 'reason')} for record in issues]})
        indexes[language] = kept
        summary['languages'][language] = {'source_dialogues': len(dialogues), 'transcribed_wavs': expected,
                                          'retained_dialogues': len(kept),
                                          'retained_wavs': sum(len(row['turns']) for row in kept),
                                          'reviewed_wavs': sum(r['review_asr'] is not None for r in records),
                                          'turn_decisions': dict(Counter(r['decision'] for r in records)),
                                          'retained_by_turn_count': dict(Counter(len(row['turns']) for row in kept))}

    version = destination / 'no_concat'
    if version.exists():
        raise FileExistsError(version)
    with TemporaryDirectory(prefix='.export-', dir=destination) as temp:
        staged = Path(temp) / 'no_concat'
        for language, rows in indexes.items():
            index = staged / language / 'task3.jsonl'
            (index.parent / 'task3').mkdir(parents=True)
            for row in rows:
                for turn in row['turns']:
                    relative = Path(turn['split_audio_file'])
                    copyfile(dataset / language / relative, index.parent / relative)
            write_jsonl(index, rows)
        staged.rename(version)
    for language, (_, records) in collected.items():
        write_jsonl(audit / f'turns_{language}.jsonl', records)
    write_json(audit / 'summary.json', summary)
    print(json.dumps(summary['languages'], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--audit-dir', type=Path)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    audit = args.audit_dir or args.destination / 'audit'
    collected = {language: collect(args.dataset, audit, language) for language in LANGUAGES}
    if args.export:
        decisions = json.loads((audit / 'decisions.json').read_text(encoding='utf-8'))
        export(args.dataset, args.destination, audit, collected, decisions)
        return
    for language, (dialogues, records) in collected.items():
        candidates = [record for record in records if not record['is_final_question'] and record['primary']['flags']]
        write_jsonl(audit / f'candidates_{language}.jsonl', candidates)
        write_json(audit / f'review_ids_{language}.json', [record['id'] for record in candidates])
        print(language, len(dialogues), len(records), len(candidates),
              Counter(flag for record in candidates for flag in record['primary']['flags']))


if __name__ == '__main__':
    main()
