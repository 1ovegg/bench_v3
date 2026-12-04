"""Mandarin syllable-level forced alignment using torchaudio MMS_FA and pypinyin."""
import argparse
from difflib import SequenceMatcher
import os
from pathlib import Path
import re
import sys
import unicodedata
import wave

from evaluation_common import write_new_json
from export_replies import load
from prepare_evaluation import read_asr_batch
from prepare_judges import digest, keyed


DEPS = Path(__file__).resolve().parent / '_eval_deps'
if DEPS.is_dir() and str(DEPS) not in sys.path:
    sys.path.append(str(DEPS))

CHINESE_DIGITS = ('零', '一', '二', '三', '四', '五', '六', '七', '八', '九')
LIANG_FOLLOWERS = set('个只条天年月周分秒次遍位名本张件块元万千百亿')
NUMBER_PATTERN = re.compile(r'[0-9]+(?:\.[0-9]+)?')
TOKEN_PATTERN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]|' + NUMBER_PATTERN.pattern + r'|[A-Za-z]+')
ENGLISH_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


def english_align_units(text):
    return [(word, word.lower().replace("'", '').replace('’', '')) for word in ENGLISH_WORD.findall(text)]


def _int_to_chinese(value):
    """Convert a non-negative integer (< 100,000,000) to spoken Chinese characters."""
    if value == 0:
        return '零'
    if value >= 10000:
        high, low = divmod(value, 10000)
        head = _int_to_chinese(high) + '万'
        if low == 0:
            return head
        return head + ('零' if low < 1000 else '') + _int_to_chinese(low)
    units = ((1000, '千'), (100, '百'), (10, '十'))
    parts = []
    need_zero = False
    rem = value
    for scale, label in units:
        digit, rem = divmod(rem, scale)
        if digit:
            if need_zero and parts:
                parts.append('零')
            if not (scale == 10 and digit == 1 and not parts):
                parts.append(CHINESE_DIGITS[digit])
            parts.append(label)
            need_zero = False
        elif parts:
            need_zero = True
    if rem:
        if need_zero and parts:
            parts.append('零')
        parts.append(CHINESE_DIGITS[rem])
    return ''.join(parts)


def number_to_chinese_chars(token, next_char=''):
    """Convert an Arabic numeral token into spoken Chinese character units."""
    if '.' in token:
        whole, frac = token.split('.', 1)
        left = number_to_chinese_chars(whole) if whole else ['零']
        right = [CHINESE_DIGITS[int(ch)] for ch in frac]
        return left + ['点'] + right
    if (len(token) > 1 and token.startswith('0')) or len(token) >= 5 or (len(token) == 4 and next_char == '年'):
        return [CHINESE_DIGITS[int(ch)] for ch in token]
    value = int(token)
    if value == 2 and next_char in LIANG_FOLLOWERS:
        return ['两']
    return list(_int_to_chinese(value))


def text_to_align_units(text):
    """Map Chinese characters, numerals, and English words to (surface_text, mms_fa_token) pairs."""
    from pypinyin import Style, lazy_pinyin

    units = []
    source = text or ''
    for match in TOKEN_PATTERN.finditer(source):
        surface = match.group(0)
        if '0' <= surface[0] <= '9':
            rest = source[match.end():].lstrip()
            chars = number_to_chinese_chars(surface, rest[:1])
            for ch in chars:
                roman = ''.join(lazy_pinyin(ch, style=Style.NORMAL)).lower().replace('ü', 'v')
                roman = ''.join(c for c in roman if 'a' <= c <= 'z')
                if roman:
                    units.append((ch, roman))
            continue
        if surface.isascii():
            roman = ''.join(c for c in surface.lower() if 'a' <= c <= 'z')
        else:
            roman = ''.join(lazy_pinyin(surface, style=Style.NORMAL)).lower().replace('ü', 'v')
            roman = ''.join(c for c in roman if 'a' <= c <= 'z')
        if roman:
            units.append((surface, roman))
    return units


def _alnum_positions(text):
    indices = [i for i, ch in enumerate(text) if unicodedata.normalize('NFKC', ch).isalnum()]
    norm = ''.join(unicodedata.normalize('NFKC', text[i]).lower() for i in indices)
    return indices, norm


def _keep_spoken_numbers(reference, asr_text):
    """Keep a spoken numeral when it replaces a corresponding written numeral."""
    if not NUMBER_PATTERN.search(reference):
        return reference
    reference_tokens = list(TOKEN_PATTERN.finditer(reference))
    reference_values = [match.group() for match in reference_tokens]
    asr_values = TOKEN_PATTERN.findall(asr_text)
    matcher = SequenceMatcher(None, reference_values, asr_values, autojunk=False)
    replacements = []
    for tag, start, end, asr_start, asr_end in matcher.get_opcodes():
        if tag != 'replace' or end - start != 1:
            continue
        token = reference_tokens[start]
        if not NUMBER_PATTERN.fullmatch(token.group()):
            continue
        spoken = ''.join(asr_values[asr_start:asr_end])
        suffix = reference[token.end():].lstrip()
        expected = ''.join(number_to_chinese_chars(token.group(), suffix[:1]))
        if spoken.replace('两', '二') == expected.replace('两', '二'):
            replacements.append((token.start(), token.end(), spoken))
    for start, end, spoken in reversed(replacements):
        reference = reference[:start] + spoken + reference[end:]
    return reference


def reconcile_unit_texts(units, reference_text):
    """Reconcile ASR sentence unit texts against a more reliable full text when similarity is high."""
    if not units or not reference_text or not reference_text.strip():
        return [u['text'] for u in units], False
    ref_idx, ref_norm = _alnum_positions(reference_text)
    asr_texts = [u['text'] for u in units]
    asr_norm_parts = [_alnum_positions(t)[1] for t in asr_texts]
    asr_norm = ''.join(asr_norm_parts)
    if not ref_norm or not asr_norm:
        return asr_texts, False
    matcher = SequenceMatcher(None, ref_norm, asr_norm, autojunk=False)
    if matcher.ratio() < 0.80:
        return asr_texts, False
    asr_to_ref = {}
    for a, b, length in matcher.get_matching_blocks():
        for k in range(length):
            asr_to_ref[b + k] = a + k
    # Determine ref_norm start/end bounds for each unit.
    spans = []
    cursor = 0
    for idx, part in enumerate(asr_norm_parts):
        a_start, a_end = cursor, cursor + len(part)
        cursor = a_end
        mapped = [asr_to_ref[p] for p in range(a_start, a_end) if p in asr_to_ref]
        if not mapped:
            return asr_texts, False
        r_start = 0 if idx == 0 else mapped[0]
        r_end = len(ref_norm) - 1 if idx == len(asr_norm_parts) - 1 else mapped[-1]
        spans.append((r_start, r_end))
    # Expand interior boundaries so trailing punctuation/unmatched suffix stays attached cleanly.
    reconciled = []
    for idx, (r_start, r_end) in enumerate(spans):
        char_start = 0 if idx == 0 else ref_idx[r_start]
        if idx == len(spans) - 1:
            char_end = len(reference_text)
        else:
            next_char_start = ref_idx[spans[idx + 1][0]]
            char_end = next_char_start
            # Stop right after sentence-ending punctuation if present between units.
            between = reference_text[ref_idx[r_end] + 1:next_char_start]
            punct = re.search(r'[。！？!?]+[”’"\']*', between)
            if punct:
                char_end = ref_idx[r_end] + 1 + punct.end()
        piece = reference_text[char_start:char_end].strip()
        if not piece:
            return asr_texts, False
        reconciled.append(_keep_spoken_numbers(piece, asr_texts[idx]))
    return reconciled, reconciled != asr_texts


class SyllableAligner:
    """Lazy-loaded MMS_FA forced aligner cached under session/_model_cache."""

    def __init__(self, cache_dir=None, offline=False, device='cpu'):
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent / '_model_cache'
        self.offline = offline
        self.device = device
        self._loaded = None

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        import torch
        import torchaudio

        torch.hub.set_dir(str(self.cache_dir))
        bundle = torchaudio.pipelines.MMS_FA
        if self.offline:
            checkpoint = self.cache_dir / 'hub' / 'checkpoints' / 'model.pt'
            if not checkpoint.is_file():
                alt = self.cache_dir / 'checkpoints' / 'model.pt'
                checkpoint = alt if alt.is_file() else checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(f'离线 MMS_FA 缓存缺失：{checkpoint}')
        if os.environ.get('TORCH_HOME') is None:
            os.environ['TORCH_HOME'] = str(self.cache_dir)
        model = bundle.get_model(with_star=False)
        model.to(self.device).eval()
        self._loaded = (torch, torchaudio, bundle, model, bundle.get_tokenizer(), bundle.get_aligner())
        return self._loaded

    def align_interval(self, audio_path, text, start_s=0.0, end_s=None, *, language='zh'):
        """Force-align syllables within [start_s, end_s] of a mono PCM16 WAV."""
        units = english_align_units(text) if language == 'en' else text_to_align_units(text)
        if not units:
            return []
        with wave.open(str(audio_path), 'rb') as reader:
            if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
                raise ValueError(f'需要单声道 PCM16 WAV：{audio_path}')
            rate = reader.getframerate()
            nframes = reader.getnframes()
            duration = nframes / rate
            end_s = duration if end_s is None else min(end_s, duration)
            first = max(0, round(start_s * rate))
            last = min(nframes, round(end_s * rate))
            if not 0 <= first < last <= nframes:
                raise ValueError(f'对齐音频区间无效：[{start_s}, {end_s}]')
            reader.setpos(first)
            pcm = bytearray(reader.readframes(last - first))
        torch, torchaudio, bundle, model, tokenizer, aligner = self._load()
        waveform = torch.frombuffer(pcm, dtype=torch.int16).float().unsqueeze(0) / 32768.0
        if rate != bundle.sample_rate:
            waveform = torchaudio.functional.resample(waveform, rate, bundle.sample_rate)
        tokens = tokenizer([roman for _, roman in units])
        with torch.inference_mode():
            emission, _ = model(waveform.to(self.device))
            spans_per_unit = aligner(emission[0].cpu(), tokens)
        seg_duration = (last - first) / rate
        frame_step = seg_duration / emission.shape[1]
        syllables = []
        last_end = round(start_s, 4)
        for (surface, _), char_spans in zip(units, spans_per_unit):
            if not char_spans:
                continue
            s_time = max(last_end, round(start_s + char_spans[0].start * frame_step, 4))
            e_time = min(round(end_s, 4), round(start_s + char_spans[-1].end * frame_step, 4))
            if e_time <= s_time:
                e_time = min(round(end_s, 4), round(s_time + frame_step, 4))
            if e_time > s_time:
                syllables.append({'start_s': s_time, 'end_s': e_time, 'text': surface})
                last_end = e_time
        return syllables


def align_run(run, asr_batch, output, aligner):
    """Generate an import_alignment.py compatible JSON for all timestamped ASR replies in a run."""
    reply_index = load(run / 'replies' / 'index.json')
    reply_rows = keyed(reply_index['replies'], 'reply_id')
    replies = {key: (run / row['audio']).resolve() for key, row in reply_rows.items()}
    transcripts = read_asr_batch(asr_batch, set(replies.values()))
    aligned_replies = []
    for reply_id, audio_path in replies.items():
        batch_row = transcripts.get(audio_path)
        if not batch_row:
            continue
        transcript = load(Path(batch_row['output']) / 'transcript.json')
        units = transcript.get('units') or []
        if not units:
            continue
        texts = [unit['text'] for unit in units]
        text_source = 'asr_units'
        native_text = (reply_rows[reply_id].get('text') or '').strip()
        if native_text:
            reconciled, changed = reconcile_unit_texts(units, native_text)
            if changed or reconciled == texts:
                texts = reconciled
                text_source = 'capture_reply_text' if changed else 'asr_units'
        if text_source == 'asr_units' and transcript.get('text'):
            reconciled, changed = reconcile_unit_texts(units, transcript['text'])
            if changed:
                texts = reconciled
                text_source = 'asr_full_text'
        sentences = []
        for unit, text in zip(units, texts):
            syllables = aligner.align_interval(audio_path, text, unit['start_s'], unit['end_s'])
            sentences.append({'start_s': unit['start_s'], 'end_s': unit['end_s'],
                              'text': text, 'syllables': syllables})
        aligned_replies.append({
            'reply_id': reply_id,
            'audio_sha256': digest(audio_path),
            'method': 'forced_alignment',
            'aligner': 'torchaudio_mms_fa_pypinyin',
            'text_source': text_source,
            'sentences': sentences,
        })
    if not aligned_replies:
        raise ValueError('未找到可用于强制对齐的带时间戳 ASR 句子')
    payload = {'schema_version': '1.0', 'episode_id': run.name, 'replies': aligned_replies}
    write_new_json(output, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='采集运行目录')
    parser.add_argument('--asr-batch', type=Path, required=True, help='ASR 批次目录')
    parser.add_argument('--output', type=Path, required=True, help='输出的 alignment.json 路径')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    try:
        aligner = SyllableAligner(offline=args.offline)
        payload = align_run(args.run.resolve(), args.asr_batch.resolve(), args.output.resolve(), aligner)
    except (ImportError, FileNotFoundError, OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f'音节强制对齐失败：{exc}\n')
    total = sum(len(s['syllables']) for r in payload['replies'] for s in r['sentences'])
    print(f'Alignment JSON: {args.output} ({len(payload["replies"])} replies, {total} syllables)')


if __name__ == '__main__':
    main()
