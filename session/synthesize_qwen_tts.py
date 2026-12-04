"""Synthesize the user turns of a scenario with Alibaba Cloud Qwen-Audio-TTS."""
import argparse
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import wave

from driver import ROOT, load_env
from evaluation_common import write_new_json
from run_judges import NoRedirect
from scenario import validate_scenario


MODEL = 'qwen-audio-3.1-tts-plus'
SAMPLE_RATE = 16000
SEED = 2041
DEFAULT_SCENARIO = ROOT / 'qwen_tts_interview.scenario.json'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'qwen_tts_interview_20261202'


def build_plan(scene):
    turns = scene['turns']
    clip_ids = [turn['user_clip_id'] for turn in turns]
    validate_scenario(scene, set(clip_ids))
    if len(set(clip_ids)) != len(turns) or any(not re.fullmatch(r'clip[0-9]+', clip_id) for clip_id in clip_ids):
        raise ValueError('每轮合成需使用不同的 clip ID，例如 clip1。')
    voice = scene['tts_voice']
    if not isinstance(voice, str) or not voice.strip():
        raise ValueError('场景缺少 tts_voice。')
    plan = []
    for turn in turns:
        instruction, rate = turn['tts_instruction'], turn['tts_rate']
        if not isinstance(instruction, str) or not instruction.strip() or not 0.5 <= rate <= 2:
            raise ValueError(f'{turn["turn_id"]} 需要合成指令及 0.5–2.0 的语速。')
        plan.append({
            'turn_id': turn['turn_id'], 'user_clip_id': turn['user_clip_id'],
            'audio': f'{turn["user_clip_id"]}.wav',
            'request': {'model': MODEL, 'input': {
                'text': turn['user_text'], 'voice': voice, 'instruction': instruction,
                'rate': rate, 'format': 'wav', 'sample_rate': SAMPLE_RATE, 'seed': SEED,
            }},
        })
    return plan


def normalize_wav(wav):
    with wave.open(io.BytesIO(wav), 'rb') as audio:
        frames = audio.getnframes()
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE) or not frames:
            raise ValueError('合成音频需要为非空的 16 kHz 单声道 PCM16 WAV。')
        pcm = audio.readframes(frames)
    if len(pcm) == frames * 2:
        return wav, frames / SAMPLE_RATE
    # DashScope can use a streaming-length placeholder even for a completed download.
    if wav[4:8] != (0x7fffffbf).to_bytes(4, 'little') or frames != 0x7fffff9b // 2 or not pcm or len(pcm) % 2:
        raise ValueError('合成音频数据不完整。')
    fixed = io.BytesIO()
    with wave.open(fixed, 'wb') as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        audio.writeframes(pcm)
    return fixed.getvalue(), len(pcm) / (2 * SAMPLE_RATE)


def synthesize(body, endpoint, key, opener):
    request = Request(endpoint, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    try:
        with opener.open(request, timeout=60) as response:
            payload = json.load(response)
    except HTTPError as exc:
        detail = exc.read(600).decode('utf-8', 'replace').replace(key, '[redacted]')
        raise RuntimeError(f'合成请求返回 HTTP {exc.code}。{detail}') from None
    output = payload.get('output') or {}
    url = (output.get('audio') or {}).get('url')
    if output.get('finish_reason') != 'stop' or not isinstance(url, str):
        raise ValueError(f'合成未返回完整音频。请求 ID {payload.get("request_id")}。')
    location = urlsplit(url)
    if (location.scheme == 'http' and location.hostname
            and location.hostname.endswith('.oss-cn-beijing.aliyuncs.com') and location.port is None):
        location = location._replace(scheme='https')
    if location.scheme != 'https' or not location.hostname or location.username or location.password:
        raise ValueError('合成服务返回了无效的 HTTPS 音频地址。')
    with opener.open(Request(location.geturl()), timeout=60) as response:
        wav = response.read()
    wav, duration = normalize_wav(wav)
    return wav, {
        'request_id': payload.get('request_id'),
        'usage': payload.get('usage'),
        'duration_s': duration,
    }


def render(plan, scene, target, endpoint, key):
    if target.exists():
        raise FileExistsError(f'输出目录已存在：{target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(NoRedirect)
    with TemporaryDirectory(prefix='.qwen-tts-', dir=target.parent) as temp:
        staging = Path(temp) / 'result'
        staging.mkdir()
        clips = []
        for row in plan:
            wav, details = synthesize(row['request'], endpoint, key, opener)
            (staging / row['audio']).write_bytes(wav)
            clips.append({**row, **details})
            print(f'{row["turn_id"]} {details["duration_s"]:.2f} s', flush=True)
        write_new_json(staging / 'scenario.json', scene)
        write_new_json(staging / 'synthesis.json', {'scenario_id': scene['scenario_id'], 'clips': clips})
        staging.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--dry-run', action='store_true', help='打印合成计划，无需鉴权。')
    args = parser.parse_args()
    try:
        scene = json.loads(args.scenario.read_text(encoding='utf-8-sig'))
        plan = build_plan(scene)
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return
        load_env(ROOT / '.env')
        key = os.environ.get('DASHSCOPE_API_KEY', '').strip()
        workspace = os.environ.get('DASHSCOPE_WORKSPACE_ID', '').strip()
        if not key or not workspace:
            raise ValueError('请在 session/.env 填写 DASHSCOPE_API_KEY 和 DASHSCOPE_WORKSPACE_ID。')
        if not re.fullmatch(r'[a-zA-Z0-9-]+', workspace):
            raise ValueError('DASHSCOPE_WORKSPACE_ID 应填写北京地域的业务空间 ID。')
        endpoint = f'https://{workspace}.cn-beijing.maas.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer'
        render(plan, scene, args.output_dir.resolve(), endpoint, key)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, wave.Error, EOFError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'TTS output: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
