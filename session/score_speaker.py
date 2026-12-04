"""Measure speaker consistency across replies and within each reply."""
import argparse
import hashlib
import importlib.util
from itertools import combinations
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median
import sys
import tempfile

from evaluation_common import load_evaluation_manifest, write_new_json


DEFAULT_BASELINE = Path(__file__).resolve().parents[2] / 'bench_v1' / 'tools' / 'speaker_drift' / 'drift.py'
MODEL_FILES = ('hyperparams.yaml', 'embedding_model.ckpt', 'mean_var_norm_emb.ckpt',
               'classifier.ckpt', 'label_encoder.ckpt')
WINDOW_S, WINDOW_HOP_S = 2.5, 1.0


def load_baseline(path):
    if not path.is_file():
        raise FileNotFoundError(f'找不到已有音色基线：{path}。可用 --baseline 指定。')
    packages = path.parent / '.venv' / 'Lib' / 'site-packages'
    if sys.version_info[:2] == (3, 11) and packages.is_dir():
        # The relocated Windows venv's launcher retains its original absolute path.
        sys.path.append(str(packages))
    spec = importlib.util.spec_from_file_location('speaker_drift', path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return baseline


class SpeakerEncoder:
    def __init__(self, cache, min_speech, threads):
        import faster_whisper
        import numpy as np
        import speechbrain
        import torch
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        torch.set_num_threads(threads)
        self.torch = torch
        self.np = np
        self.min_speech = min_speech
        self.decode_audio = decode_audio
        self.vad = get_speech_timestamps
        self.vad_options = VadOptions(min_silence_duration_ms=200)
        self.versions = {'torch': torch.__version__, 'speechbrain': speechbrain.__version__,
                         'faster_whisper': faster_whisper.__version__}
        self.encoder = EncoderClassifier.from_hparams(
            source=str(cache), savedir=str(cache), run_opts={'device': 'cpu'}, local_strategy=LocalStrategy.NO_LINK,
        )

    def measure(self, samples, rate):
        spans = self.vad(samples, vad_options=self.vad_options) if len(samples) else []
        speech_seconds = sum(span['end'] - span['start'] for span in spans) / rate
        if speech_seconds < self.min_speech:
            return {'status': 'insufficient_speech', 'speech_s': speech_seconds, 'embedding': None}
        voiced = self.np.concatenate([samples[span['start']:span['end']] for span in spans])
        with self.torch.inference_mode():
            vector = self.encoder.encode_batch(self.torch.from_numpy(voiced).unsqueeze(0), normalize=False)
        embedding = vector.detach().cpu().numpy().reshape(-1)
        if not self.np.isfinite(embedding).all() or self.np.linalg.norm(embedding) < 1e-12:
            raise ValueError('ECAPA 返回无效向量')
        return {'status': 'embedded', 'speech_s': speech_seconds, 'embedding': embedding.tolist()}


def compare_turns(replies, normalize_rows):
    valid = [(position, row) for position, row in enumerate(replies) if row['status'] == 'embedded']
    vectors = normalize_rows([row['embedding'] for _, row in valid]) if valid else []
    pairs = []
    for left, right in combinations(range(len(valid)), 2):
        left_pos, left_row = valid[left]
        right_pos, right_row = valid[right]
        similarity = max(-1.0, min(1.0, float(vectors[left] @ vectors[right])))
        pairs.append({'left_reply_id': left_row['reply_id'], 'right_reply_id': right_row['reply_id'],
                      'adjacent': right_pos == left_pos + 1, 'cosine_similarity': similarity})
    values = [pair['cosine_similarity'] for pair in pairs]
    adjacent = [pair['cosine_similarity'] for pair in pairs if pair['adjacent']]
    return {'status': 'available' if values else 'insufficient_replies', 'valid_reply_count': len(valid),
            'pair_count': len(values), 'mean_cosine': mean(values) if values else None,
            'median_cosine': median(values) if values else None, 'min_cosine': min(values) if values else None,
            'adjacent_pair_count': len(adjacent), 'adjacent_mean_cosine': mean(adjacent) if adjacent else None,
            'pairs': pairs}


def compare_reply_windows(samples, rate, encoder, normalize_rows):
    width, hop = round(WINDOW_S * rate), round(WINDOW_HOP_S * rate)
    windows, valid, embeddings = [], [], []
    for index, start in enumerate(range(0, len(samples), hop), 1):
        end = min(start + width, len(samples))
        window = {'id': f'w{index:03d}', 'start_s': start / rate, 'end_s': end / rate}
        try:
            measured = encoder.measure(samples[start:end], rate)
            window.update(status=measured['status'], speech_s=measured['speech_s'])
            if measured['status'] == 'embedded':
                valid.append(window)
                embeddings.append(measured['embedding'])
        except (OSError, RuntimeError, ValueError) as exc:
            window.update(status='failed', speech_s=None, error=str(exc))
        windows.append(window)
        if end == len(samples):
            break

    vectors = normalize_rows(embeddings) if len(valid) >= 2 else []
    pairs = []
    for left, right in combinations(range(len(valid)), 2):
        first, second = valid[left], valid[right]
        overlap = max(0.0, first['end_s'] - second['start_s'])
        shorter = min(first['end_s'] - first['start_s'], second['end_s'] - second['start_s'])
        similarity = max(-1.0, min(1.0, float(vectors[left] @ vectors[right])))
        pairs.append({'window_ids': [first['id'], second['id']], 'cosine_similarity': similarity,
                      'overlap_ratio': min(1.0, overlap / shorter)})
    return {'windows': windows, 'valid_window_count': len(valid), 'pairs': pairs}


def evaluate(manifest, root, encoder, baseline):
    rate = baseline.SAMPLE_RATE
    replies = []
    for reply in manifest['replies']:
        row = {'reply_id': reply['reply_id'], 'review_flags': reply['review_flags'],
               'embedding': None, 'speech_s': None, 'sentences': []}
        replies.append(row)
        if row['review_flags']:
            row['status'] = 'reply_requires_review'
            continue
        try:
            samples = encoder.decode_audio(str(root / reply['audio']), sampling_rate=rate)
            row.update(encoder.measure(samples, rate))
        except (OSError, RuntimeError, ValueError) as exc:
            row.update(status='failed', error=str(exc), embedding=None)
            continue
        row['window_consistency'] = compare_reply_windows(samples, rate, encoder, baseline.normalize_rows)
        for unit in reply['sentence_units']:
            sentence = {'unit_id': unit['id'], 'boundary_method': unit['boundary_method']}
            first, last = (round(unit[key] * rate) for key in ('start_s', 'end_s'))
            try:
                sentence.update(encoder.measure(samples[first:last], rate))
            except (OSError, RuntimeError, ValueError) as exc:
                sentence.update(status='failed', error=str(exc), embedding=None)
            row['sentences'].append(sentence)
    return replies, compare_turns(replies, baseline.normalize_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--model-dir', type=Path, help='已有 ECAPA 缓存目录，包含配置和检查点')
    parser.add_argument('--min-speech', type=float, default=1.5)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not math.isfinite(args.min_speech) or args.min_speech <= 0 or args.threads < 1:
        parser.error('--min-speech 和 --threads 必须为正数')
    manifest_path = args.manifest.resolve()
    output = args.output.resolve() if args.output else manifest_path.with_name('speaker_consistency.json')
    try:
        if output.exists():
            raise FileExistsError(f'输出已存在，请指定其他路径：{output}')
        manifest = load_evaluation_manifest(manifest_path, args.diagnostic)
        baseline_path = args.baseline.resolve()
        baseline = load_baseline(baseline_path)
        model_dir = args.model_dir.resolve() if args.model_dir else baseline_path.parent / '.cache' / 'ecapa'
        os.environ['HF_HUB_OFFLINE'] = '1'
        hashes = {}
        with tempfile.TemporaryDirectory(prefix='bench_ecapa_') as scratch:
            cache = Path(scratch)
            for name in MODEL_FILES:
                target = cache / name
                shutil.copyfile(model_dir / name, target)
                with target.open('rb') as asset:
                    hashes[name] = hashlib.file_digest(asset, 'sha256').hexdigest()
            encoder = SpeakerEncoder(cache, args.min_speech, args.threads)
            replies, comparison = evaluate(manifest, manifest_path.parent, encoder, baseline)
        report = {'metric': 'speaker_embedding_cosine', 'model': baseline.MODEL_ID, 'episode': manifest['episode'],
                  'diagnostic': args.diagnostic, 'min_speech_s': args.min_speech, 'sample_rate': baseline.SAMPLE_RATE,
                  'vad': {'name': 'faster_whisper_silero', 'min_silence_ms': 200},
                  'window_protocol': {'version': '1.0', 'length_s': WINDOW_S, 'hop_s': WINDOW_HOP_S,
                                      'pairing': 'all_pairs', 'overlap_denominator': 'shorter_window'},
                  'evaluation_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  'backend': encoder.versions, 'model_sha256': hashes, 'replies': replies, 'episode_comparison': comparison}
        write_new_json(output, report)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f'音色一致性评价失败：{exc}\n')
    print(f'Speaker consistency: {output} ({comparison["pair_count"]} turn pairs)')
    if any(row['status'] == 'failed' for reply in replies
           for row in [reply, *reply['sentences'], *reply.get('window_consistency', {}).get('windows', [])]):
        parser.exit(1, '部分音色向量提取失败，详见报告。\n')


if __name__ == '__main__':
    main()
