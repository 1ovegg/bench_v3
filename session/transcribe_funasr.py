"""Batch timestamped Chinese transcription using local FunASR (paraformer-zh + fsmn-vad + ct-punc)."""
import argparse
import os
from pathlib import Path
import re
import time
import uuid

import driver
import transcribe_replies


CACHE_ROOT = driver.ROOT / '_model_cache' / 'modelscope'
LOCAL_MODELS = {
    'model': 'iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
    'vad_model': 'iic--speech_fsmn_vad_zh-cn-16k-common-pytorch',
    'punc_model': 'iic--punc_ct-transformer_cn-en-common-vocab471067-large',
}
SPOKEN_OR_OTHER = re.compile(r'([\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]+)|([^\s])')


def resolve_model_paths(offline=False):
    models_dir = CACHE_ROOT / 'models'
    resolved = {}
    for key, folder in LOCAL_MODELS.items():
        snapshot = models_dir / folder / 'snapshots' / 'master'
        if snapshot.is_dir():
            resolved[key] = str(snapshot)
        elif offline:
            raise FileNotFoundError(f'离线 FunASR 模型缓存缺失：{snapshot}')
        else:
            resolved[key] = {'model': 'paraformer-zh', 'vad_model': 'fsmn-vad', 'punc_model': 'ct-punc'}[key]
    return resolved


def load_funasr(offline=False, device='cpu'):
    os.environ.setdefault('MODELSCOPE_CACHE', str(CACHE_ROOT))
    if offline:
        os.environ.setdefault('MODELSCOPE_OFFLINE', '1')
    from funasr import AutoModel

    paths = resolve_model_paths(offline=offline)
    return AutoModel(**paths, disable_update=True, device=device)


def funasr_to_whisper_raw(item, duration_s):
    """Convert a single FunASR generate() result dict into Whisper-compatible raw_response."""
    text = str(item.get('text') or '').strip()
    timestamps = item.get('timestamp') or []
    tokens = []
    leading = ''
    for match in SPOKEN_OR_OTHER.finditer(text):
        spoken, other = match.group(1), match.group(2)
        if spoken is not None:
            tokens.append({'word': leading + spoken})
            leading = ''
        elif tokens:
            tokens[-1]['word'] += other
        else:
            leading += other
    if leading and tokens:
        tokens[-1]['word'] += leading

    words = []
    if tokens and len(tokens) == len(timestamps):
        for tok, (start_ms, end_ms) in zip(tokens, timestamps):
            start_s = max(0.0, min(duration_s, start_ms / 1000.0))
            end_s = max(start_s, min(duration_s, end_ms / 1000.0))
            if end_s <= start_s:
                end_s = min(duration_s, start_s + 0.001)
            if start_s < end_s:
                words.append({'start': round(start_s, 4), 'end': round(end_s, 4), 'word': tok['word']})
    return {
        'backend': 'local_funasr_paraformer_zh',
        'text': text,
        'words': words,
        'funasr_raw': item,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='单个音频、replies目录或运行目录')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-cut', action='store_true')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    audios = transcribe_replies.select_audio(args.input)
    if not audios:
        parser.error('未找到音频')
    root = args.output_dir or (args.input.resolve().parent if args.input.is_file() else args.input.resolve()) / (
        'asr_funasr_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    )
    root.mkdir(parents=True, exist_ok=False)

    model = load_funasr(offline=args.offline, device=args.device)
    rows = []
    for i, audio in enumerate(audios, 1):
        target = root / f'{i:04d}_{audio.stem}'
        try:
            pcm = driver.decode_audio(audio)
            duration_s = len(pcm) / 32000.0
            generated = model.generate(input=str(audio))
            raw = funasr_to_whisper_raw(generated[0] if generated else {}, duration_s)
            row = transcribe_replies.process(audio, target, raw=raw, cut=not args.no_cut)
        except Exception as exc:
            row = {'audio': str(audio), 'output': str(target), 'status': 'failed', 'error': str(exc)}
            target.mkdir(exist_ok=True)
            driver.save_json(target / 'error.json', row)
        rows.append(row)
        print(f"{audio.name}: {row['status']}", flush=True)
        driver.save_json(root / 'index.json', {'endpoint': 'local_funasr_paraformer_zh', 'files': rows})
    print(f'ASR output: {root}')
    if any(row['status'] == 'failed' for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
