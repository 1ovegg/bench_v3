"""Predict turn-level and sentence-level naturalness from an evaluation manifest."""
import argparse
from functools import cached_property
import math
from pathlib import Path
from statistics import mean
import sys
import wave

from evaluation_common import load_evaluation_manifest, write_new_json


MODEL_REPO = 'tarepan/SpeechMOS:ed25eacbfa42b99156c36ebec67a733b5dbb9b79'  # v1.2.0
MODEL_NAME = 'utmos22_strong'
MODEL_CACHE = 'tarepan_SpeechMOS_ed25eacbfa42b99156c36ebec67a733b5dbb9b79'
MODEL_CHECKPOINT = 'utmos22_strong_step7459_v1.pt'


class UTMOS:
    def __init__(self, cache, offline=False):
        self.cache = cache
        self.offline = offline

    @cached_property
    def backend(self):
        bundled = Path(__file__).resolve().parent / '_eval_deps'
        if bundled.is_dir():
            sys.path.insert(0, str(bundled))
        try:
            import torch
            import torchaudio
        except ImportError as exc:
            raise RuntimeError('请安装兼容的 torch 和 torchaudio，见 session/README.md。') from exc
        torch.hub.set_dir(str(self.cache))
        if self.offline:
            repository = self.cache / MODEL_CACHE
            checkpoint = self.cache / 'checkpoints' / MODEL_CHECKPOINT
            if not (repository / 'hubconf.py').is_file() or not checkpoint.is_file():
                raise FileNotFoundError('离线 UTMOS 缓存不完整，可用已缓存权重或显式下载。')
            model = torch.hub.load(str(repository), MODEL_NAME, source='local', pretrained=False)
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        else:
            # This is the verified release commit. Avoid the Hub's separate GitHub API lookup.
            model = torch.hub.load(MODEL_REPO, MODEL_NAME, trust_repo=True, skip_validation=True, progress=False)
        return torch, torchaudio, model

    def __call__(self, audio):
        with wave.open(str(audio), 'rb') as reader:
            if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
                raise ValueError(f'需要单声道 PCM16 WAV：{audio}')
            pcm = bytearray(reader.readframes(reader.getnframes()))
            rate = reader.getframerate()
        torch, _, model = self.backend
        samples = torch.frombuffer(pcm, dtype=torch.int16).float().unsqueeze(0) / 32768
        with torch.inference_mode():
            return model(samples, rate).item()

    def versions(self):
        torch, torchaudio, _ = self.backend
        return {'torch': torch.__version__, 'torchaudio': torchaudio.__version__}


def score(manifest_path, manifest, predict, min_duration):
    def evaluate(audio, duration):
        row = {'duration_s': duration, 'mos': None}
        if not audio:
            return {**row, 'status': 'missing_audio'}
        if duration < min_duration:
            return {**row, 'status': 'short_audio'}
        try:
            value = float(predict(manifest_path.parent / audio))
            if not math.isfinite(value):
                raise ValueError('UTMOS returned a non-finite score')
        except (OSError, RuntimeError, ValueError, wave.Error) as exc:
            return {**row, 'status': 'failed', 'error': str(exc)}
        return {**row, 'status': 'scored', 'mos': value}

    replies = []
    for reply in manifest['replies']:
        turn = {'reply_id': reply['reply_id'], 'asr_status': reply['asr']['status'],
                'review_flags': reply['review_flags'], 'sentences': []}
        if turn['review_flags']:
            turn.update(status='reply_requires_review', mos=None, duration_s=reply['audio_duration_s'])
        else:
            turn.update(evaluate(reply['audio'], reply['audio_duration_s']))
            for unit in reply['sentence_units']:
                turn['sentences'].append({'unit_id': unit['id'], 'boundary_method': unit['boundary_method'],
                                          **evaluate(unit.get('audio'), unit['end_s'] - unit['start_s'])})
        replies.append(turn)
    turn_scores = [row['mos'] for row in replies if row['status'] == 'scored']
    failed = sum(row['status'] == 'failed' for turn in replies for row in [turn, *turn['sentences']])
    return {'replies': replies, 'episode_mean_turn_mos': mean(turn_scores) if turn_scores else None,
            'scored_turn_count': len(turn_scores), 'reply_count': len(replies), 'failed_item_count': failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='prepare_evaluation.py 生成的 evaluation_input.json')
    parser.add_argument('--output', type=Path, help='默认写入清单同目录的 naturalness.json')
    parser.add_argument('--diagnostic', action='store_true', help='允许对提前中止的真实运行做诊断评分')
    parser.add_argument('--min-duration', type=float, default=1.0, help='短音频筛选阈值（秒）')
    parser.add_argument('--cache-dir', type=Path, default=Path(__file__).resolve().parent / '_model_cache')
    parser.add_argument('--offline', action='store_true', help='仅读取本地实现和权重缓存')
    args = parser.parse_args()
    if not math.isfinite(args.min_duration) or args.min_duration <= 0:
        parser.error('--min-duration 必须为有限正数')
    manifest_path = args.manifest.resolve()
    output = args.output.resolve() if args.output else manifest_path.parent / 'naturalness.json'
    try:
        if output.exists():
            raise FileExistsError(f'输出已存在，请指定其他路径：{output}')
        manifest = load_evaluation_manifest(manifest_path, args.diagnostic)
        predictor = UTMOS(args.cache_dir.resolve(), args.offline)
        backend = {}
        if any(not reply['review_flags'] and reply['audio_duration_s'] >= args.min_duration
               for reply in manifest['replies']):
            backend = predictor.versions()
        result = score(manifest_path, manifest, predictor, args.min_duration)
        report = {'metric': MODEL_NAME, 'implementation': MODEL_REPO, 'episode': manifest['episode'],
                  'diagnostic': args.diagnostic, 'min_duration_s': args.min_duration,
                  'backend': backend, **result}
        write_new_json(output, report)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f'自然度评价失败：{exc}\n')
    print(f'Naturalness: {output} ({result["scored_turn_count"]}/{result["reply_count"]} replies scored)')
    if result['failed_item_count']:
        parser.exit(1, f'{result["failed_item_count"]} scoring errors. See report for details.\n')


if __name__ == '__main__':
    main()
