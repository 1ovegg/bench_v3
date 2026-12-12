"""Transcribe every original HumDial Task 3 input locally, including the final question."""
import argparse
import json
import os
from pathlib import Path

from run_humdial_task3 import DATASET


def source_turns(dataset, language):
    root = dataset / language
    with (root / 'task3.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            for turn in row['turns']:
                path = (root / turn['split_audio_file']).resolve(strict=True)
                if not path.is_relative_to(root.resolve()):
                    raise ValueError(f'Audio path outside source dataset: {path}')
                yield f'{row["dialogue_id"]}/{turn["turn_id"]}', path


def funasr():
    from evaluate_humdial_task3 import read_pcm16
    from transcribe_funasr import load_funasr

    model = load_funasr(offline=True)

    def transcribe(paths, language):
        for path in paths:
            result = model.generate(input=read_pcm16(path, 16000), disable_pbar=True)
            item = result[0] if result else {}
            yield {'backend': 'local_funasr_paraformer_zh', 'text': item.get('text', ''),
                   'timestamps_ms': item.get('timestamp', [])}

    return transcribe


def main():
    from evaluate_humdial_task3 import WHISPER, local_whisper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('language', choices=('zh', 'en'))
    parser.add_argument('out', type=Path, help='Resumable JSONL of transcriptions')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--whisper-dir', type=Path, default=WHISPER)
    parser.add_argument('--backend', choices=('funasr', 'whisper'))
    parser.add_argument('--only', type=Path, help='JSON list of turn keys to transcribe')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check-boundaries', action='store_true', help='Add 250 ms of silence at both edges for Whisper and return word times')
    args = parser.parse_args()

    os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(args.threads))
    turns = dict(source_turns(args.dataset, args.language))
    if args.only:
        turns = {key: turns[key] for key in json.loads(args.only.read_text(encoding='utf-8'))}
    existing = set()
    if args.out.exists():
        with args.out.open(encoding='utf-8') as stream:
            existing = {json.loads(line)['id'] for line in stream if line.strip()}
    pending = [(key, path) for key, path in turns.items() if key not in existing]
    if not pending:
        print(f'{args.language}: {len(turns)}/{len(turns)} done', flush=True)
        return

    backend = args.backend or ('funasr' if args.language == 'zh' else 'whisper')
    if backend == 'funasr':
        transcribe = funasr()
    else:
        timestamps = 'word' if args.check_boundaries else True
        transcribe = local_whisper(args.whisper_dir, timestamps=timestamps,
                                   batch_size=1 if args.check_boundaries else 4,
                                   pad_s=.25 if args.check_boundaries else 0)
    batch_size = 1 if backend == 'funasr' else 4
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('a', encoding='utf-8', newline='\n') as stream:
        for offset in range(0, len(pending), batch_size):
            group = pending[offset:offset + batch_size]
            results = transcribe([path for _, path in group], args.language)
            for (key, _), result in zip(group, results, strict=True):
                stream.write(json.dumps({'id': key, **result}, ensure_ascii=False) + '\n')
                stream.flush()
            done = len(turns) - len(pending) + offset + len(group)
            if done % 20 == 0 or done == len(turns):
                print(f'{args.language}: {done}/{len(turns)} done', flush=True)


if __name__ == '__main__':
    main()
