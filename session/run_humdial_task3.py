"""Sample and capture HumDial Task 3 with the same audio and role on both services."""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import random
import re
import time

import driver
from evaluation_common import write_new_json
from export_replies import load, write_wav
from prepare_judges import digest
from websockets.asyncio.client import connect


DATASET = driver.ROOT.parent / 'datasets' / 'humdial_eibench_task3' / 'no_concat'
SCREENED_DATASET = DATASET.parent.with_name('humdial_eibench_task3_screened_v1') / 'no_concat'
OUTPUT = driver.ROOT / 'outputs' / 'humdial_task3_20261203'
SEED = 20261203
ROLE = ('You are a warm, attentive voice assistant. Understand what the user says and respond naturally in the '
        'language they use. Notice their emotional cues and acknowledge them appropriately. Keep your voice gentle, '
        'calm, and clear, adjusting your tone to the situation. Keep each reply brief, usually one or two sentences.')
DOUBAO_URL = 'wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue'
MODELS = {'doubao': {'model': '1.2.6.1', 'voice': 'zh_female_vv_jupiter_bigtts'},
          'qwen': {'model': 'qwen-audio-3.1-realtime-flash', 'voice': 'longanqian_v3.1'}}


def sample(dataset, output):
    rng = random.Random(SEED)
    chosen, sources = [], {}
    for language in ('zh', 'en'):
        lang_root = (dataset / language).resolve(strict=True)
        index = lang_root / 'task3.jsonl'
        sources[language] = {'path': str(index), 'sha256': digest(index)}
        rows = [json.loads(line) for line in index.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        inputs = [(row, row['turns'] if row.get('terminal_question_removed') else row['turns'][:-1]) for row in rows]
        for retained in (3, 4):
            candidates = sorted((item for item in inputs if len(item[1]) == retained),
                                key=lambda item: item[0]['dialogue_id'])
            for row, user_turns in rng.sample(candidates, 10):
                turns = []
                for turn in user_turns:
                    path = (lang_root / turn['split_audio_file']).resolve(strict=True)
                    if not path.is_relative_to(lang_root):
                        raise ValueError(f'Unexpected audio path for {row["dialogue_id"]}')
                    turns.append({'turn_id': turn['turn_id'], 'audio': str(path), 'audio_sha256': digest(path),
                                  'text': turn['text'], 'emotion': turn['emotion'],
                                  'duration_s': turn['segment_duration']})
                emotional = [turn['turn_id'] for turn in turns if turn['emotion'] not in (None, '', 'neutral')]
                item = {'dialogue_id': row['dialogue_id'], 'language': language,
                        'turn_count': retained, 'target_turn_id': emotional[1], 'turns': turns}
                if not row.get('terminal_question_removed'):
                    removed = row['turns'][-1]
                    item['excluded_turn'] = {'turn_id': removed['turn_id'], 'text': removed['text'],
                                             'file': removed['split_audio_file']}
                chosen.append(item)
    output.mkdir(parents=True, exist_ok=True)
    write_new_json(output / 'sample_manifest.json', {'seed': SEED, 'sources': sources, 'instructions': ROLE,
                   'models': MODELS, 'target_policy': 'second_non_neutral_user_turn', 'samples': chosen})
    print(f'Fixed {len(chosen)} dialogues and {sum(r["turn_count"] for r in chosen)} audio turns', flush=True)


def sample_config(model, item):
    return {**MODELS[model], 'name': item['dialogue_id'], 'instructions': ROLE,
            'quiet_ms': 550, 'response_timeout_s': 45, 'max_send_lag_ms': 1000, 'final_tail_s': .6,
            'timeout_action': 'stop', 'clips': [{'id': f't{turn["turn_id"]:02d}', 'audio': turn['audio'],
                                                 'after': 'response_end', 'gap_s': .15} for turn in item['turns']]}


async def capture_doubao(item, target, key):
    config = sample_config('doubao', item)
    clips = await asyncio.to_thread(driver.prepare, config, target)
    driver.save_json(target / 'config.json', {**config, 'endpoint': DOUBAO_URL})
    driver.save_json(target / 'plan.json', {'name': item['dialogue_id'], 'clips': [driver.public_clip(c) for c in clips]})
    runner = driver.Runner(config, clips, target)
    # Some natural pauses trigger an early response. Export its audio and check
    # which turns can be associated even if a later turn times out.
    run_error = None
    try:
        await runner.run(DOUBAO_URL, key)
    except RuntimeError as exc:
        run_error = str(exc)
    rows = load(target / 'replies' / 'index.json')['replies']
    results = []
    for turn in item['turns']:
        turn_id = turn['turn_id']
        completed = [row for row in rows if row['source_clip_candidate'] == f't{turn_id:02d}'
                     and row['audio_done_received'] and not row['canceled'] and row['received_duration_s'] > 0]
        if not completed:
            continue
        reply = completed[-1]
        results.append({'turn_id': turn_id, 'audio': str(target / reply['audio']),
                        'native_text': reply['text'], 'audio_s': reply['received_duration_s'],
                        'completed_deliveries': len(completed)})
    return results, run_error


async def capture_qwen(item, target, key, endpoint):
    config = sample_config('qwen', item)
    clips = await asyncio.to_thread(driver.prepare, config, target)
    write_new_json(target / 'config.json', {**config, 'endpoint': 'dashscope_beijing_workspace',
                                            'turn_detection': 'manual_commit'})
    driver.save_json(target / 'plan.json', {'name': item['dialogue_id'], 'clips': [driver.public_clip(c) for c in clips]})
    results = []
    frame_duration_s = driver.FRAME_MS / 1000
    input_bytes_per_s = driver.IN_RATE * 2
    threshold = config.get('vad_threshold_dbfs', -45)
    with driver.Trace(target, mode='x') as trace:
        async with connect(endpoint, additional_headers={'Authorization': 'Bearer ' + key}, proxy=None,
                           open_timeout=15, close_timeout=3) as ws:
            async def send(kind, **fields):
                message = json.dumps({'type': kind, **fields}, ensure_ascii=False)
                sent_s = trace.now()
                await ws.send(message)
                return sent_s

            async def receive(stop, audio=None, text=None):
                first_received_s = None
                async with asyncio.timeout(45):
                    while True:
                        message = await ws.recv()
                        received_s = trace.now()
                        event = json.loads(message)
                        kind = event.get('type')
                        if kind == 'response.audio.delta':
                            pcm = base64.b64decode(event.pop('delta'), validate=True)
                            event['audio_bytes'] = len(pcm)
                            if pcm:
                                if first_received_s is None:
                                    first_received_s = received_s
                                trace.log('agent_audio_chunk', received_s=received_s,
                                          response_id=event.get('response_id'), bytes=len(pcm))
                            if audio is not None:
                                audio.extend(pcm)
                        elif kind == 'response.audio_transcript.delta' and text is not None:
                            text.append(event.get('delta', ''))
                        trace.log('server_event', received_s=received_s, data=event)
                        if kind == 'error':
                            detail = event.get('error', {})
                            raise RuntimeError(f'Qwen {detail.get("code")}: {detail.get("message", "")}')
                        if kind == stop:
                            return event, first_received_s

            created, _ = await receive('session.created')
            actual = created.get('session', {}).get('model')
            if actual and actual != MODELS['qwen']['model']:
                raise RuntimeError(f'Unexpected Qwen model: {actual}')
            await send('session.update', session={
                'modalities': ['text', 'audio'], 'instructions': ROLE, 'voice': MODELS['qwen']['voice'],
                'input_audio_format': 'pcm', 'output_audio_format': 'pcm', 'turn_detection': None})
            await receive('session.updated')
            for clip, turn in zip(clips, item['turns'], strict=True):
                clip_id = clip['id']
                trace.log('clip_start', clip_id=clip_id, duration_s=clip['duration_s'])
                start_s = trace.now()
                frame_end_s = start_s
                speech_end_s = None
                for offset in range(0, len(clip['pcm']), driver.FRAME_BYTES):
                    chunk = clip['pcm'][offset:offset + driver.FRAME_BYTES]
                    clip_audio_s = offset / input_bytes_per_s
                    await driver.wait_until(trace.epoch + max(start_s + clip_audio_s, frame_end_s - .002))
                    sent_s = await send('input_audio_buffer.append', audio=base64.b64encode(chunk).decode('ascii'))
                    lag_ms = (sent_s - start_s - clip_audio_s) * 1000
                    if lag_ms > config['max_send_lag_ms']:
                        raise RuntimeError(f'{clip_id} realtime audio send lag exceeded {config["max_send_lag_ms"]} ms')
                    active = driver.dbfs(chunk.ljust(driver.FRAME_BYTES, b'\0')) >= threshold
                    frame_end_s = sent_s + min(frame_duration_s, len(chunk) / input_bytes_per_s)
                    if active:
                        speech_end_s = frame_end_s
                    trace.log('input_frame', clip_id=clip_id, clip_audio_s=clip_audio_s,
                              sent_s=sent_s, lag_ms=lag_ms, contains_speech_candidate=active)
                await driver.wait_until(trace.epoch + frame_end_s)
                trace.log('clip_end', clip_id=clip_id)
                commit_sent_s = await send('input_audio_buffer.commit')
                trace.log('input_commit_sent', clip_id=clip_id, sent_s=commit_sent_s)
                await receive('input_audio_buffer.committed')
                response_create_sent_s = await send('response.create', response={'modalities': ['text', 'audio']})
                trace.log('response_create_sent', clip_id=clip_id, sent_s=response_create_sent_s)
                audio, text = bytearray(), []
                done, first_received_s = await receive('response.done', audio, text)
                if done.get('response', {}).get('status') != 'completed' or not audio or len(audio) % 2:
                    raise RuntimeError(f'Incomplete Qwen output at turn {turn["turn_id"]}')
                path = target / f'reply_{turn["turn_id"]:04d}.wav'
                write_wav(path, audio)
                timing = {'clock': 'session_monotonic', 'endpoint_source': 'client_audio_vad',
                          'speech_end_s': speech_end_s, 'commit_sent_s': commit_sent_s,
                          'response_create_sent_s': response_create_sent_s, 'first_received_s': first_received_s,
                          'first_audio_receive_latency_s': first_received_s - speech_end_s
                          if speech_end_s is not None else None}
                results.append({'turn_id': turn['turn_id'], 'audio': str(path), 'native_text': ''.join(text),
                                'audio_s': len(audio) / 48000, 'completed_deliveries': 1, 'timing': timing})
    return results, None


async def capture(model, output, workers, attempts):
    driver.load_env(driver.ROOT / '.env')
    destination = output / 'captures' / model
    destination.mkdir(parents=True, exist_ok=True)
    manifest = load(output / 'sample_manifest.json')
    endpoint, workspace = None, ''
    if model == 'qwen':
        key = os.environ['DASHSCOPE_API_KEY']
        workspace = os.environ['DASHSCOPE_WORKSPACE_ID'].strip()
        if not re.fullmatch('[A-Za-z0-9-]+', workspace):
            raise ValueError('Invalid DashScope workspace ID')
        endpoint = f'wss://{workspace}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={MODELS[model]["model"]}'
    else:
        key = os.environ['DOUBAO_API_KEY']
    limiter = asyncio.Semaphore(workers)

    async def one(item):
        sample_id = item['dialogue_id']
        folder = destination / sample_id
        best = folder / 'result.json'
        if best.exists():
            return load(best)
        async with limiter:
            outcomes = []
            for attempt in range(1, attempts + 1):
                target = folder / f'attempt_{attempt:02d}'
                if target.exists():
                    previous = target / 'result.json'
                    if previous.exists():
                        outcomes.append(load(previous))
                        continue
                    target = folder / f'attempt_{attempt:02d}_{time.time_ns()}'
                target.mkdir(parents=True)
                try:
                    if model == 'doubao':
                        results, error = await capture_doubao(item, target, key)
                    else:
                        results, error = await capture_qwen(item, target, key, endpoint)
                except Exception as exc:
                    results, error = [], str(exc) or type(exc).__name__
                if error:
                    error = error.replace(key, '[redacted]')
                    if workspace:
                        error = error.replace(workspace, '[workspace]')
                outcome = {'model': model, 'dialogue_id': sample_id, 'attempt': str(target),
                           'status': 'completed' if len(results) == len(item['turns']) else 'incomplete',
                           'turns': results, 'error': error}
                write_new_json(target / 'result.json', outcome)
                outcomes.append(outcome)
                if outcome['status'] == 'completed':
                    break
            result = max(outcomes, key=lambda row: (item['target_turn_id'] in [t['turn_id'] for t in row['turns']],
                                                     len(row['turns'])))
            write_new_json(best, result)
            print(f'{model} {sample_id}: {len(result["turns"])}/{item["turn_count"]}', flush=True)
            return result

    rows = await asyncio.gather(*(one(item) for item in manifest['samples']))
    index = destination / 'index.json'
    if not index.exists():
        write_new_json(index, {'model': MODELS[model], 'rows': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=SCREENED_DATASET if SCREENED_DATASET.is_dir() else DATASET)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--attempts', type=int, default=2)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not args.model:
        sample(args.dataset.resolve(), output)
    else:
        asyncio.run(capture(args.model, output, args.workers, args.attempts))


if __name__ == '__main__':
    main()
