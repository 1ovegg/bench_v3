"""Batch timestamped transcription and sentence crops using Tongji Whisper API."""
import argparse
import csv
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import driver

ENDPOINT = 'https://agi.tongji.edu.cn/nonstandard/asr/whisper'


def request_asr(audio, key, basic=False, timeout=180):
    boundary = '----asr' + uuid.uuid4().hex
    fields = [('model', 'Whisper')]
    if not basic:
        # Optional OpenAI-style fields: support by this custom API is unverified.
        fields += [('response_format', 'verbose_json'),
                   ('timestamp_granularities[]', 'word'), ('timestamp_granularities[]', 'segment')]
    pieces = []
    for name, value in fields:
        pieces.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    # Fixed ASCII upload filename avoids header injection and non-ASCII issues.
    filename = 'audio' + audio.suffix.lower()
    mime = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
    pieces.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: {mime}\r\n\r\n'.encode())
    pieces += [audio.read_bytes(), f'\r\n--{boundary}--\r\n'.encode()]
    request = urllib.request.Request(ENDPOINT, data=b''.join(pieces), headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'multipart/form-data; boundary=' + boundary})
    # Do not forward credentials or audio through an HTTP redirect.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read().decode('utf-8-sig')
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace').replace(key, '[REDACTED]')
        raise RuntimeError(f'ASR HTTP {exc.code}: {body[:2000]}') from None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {'text': raw, '_non_json_response': True}


def unwrap(raw):
    obj = raw
    for _ in range(5):
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except json.JSONDecodeError:
                return {'text': obj}
        if not isinstance(obj, dict):
            raise ValueError('不支持的 ASR 响应结构；请检查 raw_response.json')
        if any(k in obj for k in ('segments', 'words', 'text')):
            return obj
        child = next((obj[k] for k in ('data', 'result', 'transcription') if k in obj), None)
        if child is None:
            raise ValueError('ASR 响应缺少 text/segments/words，可能是业务错误；查看原始响应')
        obj = child
    raise ValueError('ASR 响应嵌套过深')


def merge_zero_length_items(items):
    """Merge zero-length punctuation tokens from ASR word outputs into adjacent tokens."""
    merged = []
    prefix = ''
    for item in items or []:
        row = dict(item)
        start, end = row.get('start'), row.get('end')
        text = str(row.get('word', ''))
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end <= start:
            prefix += text
            continue
        if prefix:
            row['word'] = prefix + text
            prefix = ''
        merged.append(row)
    if prefix and merged:
        merged[-1]['word'] = str(merged[-1].get('word', '')) + prefix
    return merged


def timed_items(items, duration, word=False, warnings=None):
    warnings = warnings if warnings is not None else []
    result = []
    for item in items or []:
        start, end = item.get('start'), item.get('end')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (start, end)):
            raise ValueError('时间戳必须是 Whisper 风格的 start/end 秒数')
        if not 0 <= start < end or start >= duration or end > duration + 1.0:
            raise ValueError(f'时间戳超出音频范围: {start}, {end}; duration={duration}')
        if end > duration:
            warnings.append({'kind': 'end_clamped', 'original_start_s': start,
                             'original_end_s': end, 'corrected_end_s': duration,
                             'level': 'word' if word else 'segment'})
        if result and start < result[-1]['start_s']:
            raise ValueError('时间戳顺序错误')
        result.append({'start_s': start, 'end_s': min(end, duration),
                       'text': str(item.get('word' if word else 'text', ''))})
    return result


def fix_leading_punctuation(items):
    result = []
    for item in items:
        item = dict(item)
        match = re.match(r'^\s*([，。！？；：、,.!?;:…）”’」』]+)', item['text'])
        if match and result:
            result[-1]['text'] = result[-1]['text'].rstrip() + match.group(1)
            item['text'] = item['text'][match.end():].lstrip()
        if item['text'].strip():
            result.append(item)
    return result


def normalize(raw, duration):
    data = unwrap(raw)
    warnings = []
    segments = fix_leading_punctuation(timed_items(data.get('segments'), duration, warnings=warnings))
    source_words = data.get('words') or [w for seg in data.get('segments', []) for w in seg.get('words', [])]
    words = fix_leading_punctuation(timed_items(merge_zero_length_items(source_words), duration, word=True, warnings=warnings))
    units = []
    if words:
        current = []
        for word in words:
            current.append(word)
            if re.search(r'[。！？!?][”’"\']*\s*$|\.[”’"\']*\s*$', word['text']):
                units.append({'start_s': current[0]['start_s'], 'end_s': current[-1]['end_s'],
                              'text': ''.join(w['text'] for w in current).strip(), 'boundary_method': 'word_punctuation'})
                current = []
        if current:
            units.append({'start_s': current[0]['start_s'], 'end_s': current[-1]['end_s'],
                          'text': ''.join(w['text'] for w in current).strip(), 'boundary_method': 'word_trailing_fragment'})
    else:
        # Merge comma-level ASR segments until sentence-final punctuation.
        # Do not split inside a segment without word alignment.
        current = []
        def emit_segments():
            units.append({'start_s': current[0]['start_s'], 'end_s': current[-1]['end_s'],
                          'text': ''.join(s['text'] for s in current).strip(),
                          'boundary_method': 'asr_segment' if len(current) == 1 else 'asr_segments_sentence'})
        for segment in segments:
            current.append(segment)
            if re.search(r'[。！？!?][”’"\']*\s*$|\.[”’"\']*\s*$', segment['text']):
                emit_segments()
                current = []
        if current:
            emit_segments()
    return {'text': data.get('text') or ''.join(x['text'] for x in segments or words),
            'duration_s': duration, 'timestamp_origin': 'reply_audio_start', 'timestamp_unit': 'seconds',
            'status': 'timestamped' if units else 'text_only_no_timestamps',
            'segments': segments, 'words': words, 'units': units,
            'timestamp_adjustments': warnings,
            'note': '只在句号/问号/感叹号处结束，逗号/分号/冒号处合并；仅段级时不在段内猜测边界，可能含多句。'}


def select_audio(path):
    path = path.resolve()
    if path.is_file():
        if path.name == 'index.json':
            return select_audio(path.parent)
        return [path]
    if (path / 'replies' / 'index.json').exists():
        path = path / 'replies'
    if (path / 'index.json').exists():
        index = driver.load_json(path / 'index.json')
        return [(path.parent / row['audio']).resolve() for row in index['replies']]
    return sorted(p for p in path.glob('*.wav') if not p.stem.endswith('_observed'))


def process(audio, out, raw=None, key=None, basic=False, timeout=180, cut=True):
    out.mkdir(parents=True, exist_ok=False)
    pcm = driver.decode_audio(audio)
    duration = len(pcm) / 32000
    started = time.perf_counter()
    raw = raw if raw is not None else request_asr(audio, key, basic, timeout)
    driver.save_json(out / 'raw_response.json', raw)
    result = normalize(raw, duration)
    result.update(audio=str(audio), request_elapsed_s=time.perf_counter() - started,
                  request_profile='basic' if basic else 'verbose_timestamps_requested')
    for index, unit in enumerate(result['units'], 1):
        unit['id'] = f'sentence_{index:04d}'
        if cut:
            filename = unit['id'] + '.wav'
            command = [driver.ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                '-i', str(audio), '-ss', str(unit['start_s']), '-t', str(unit['end_s'] - unit['start_s']),
                '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le', str(out / filename)]
            p = subprocess.run(command, capture_output=True)
            if p.returncode:
                raise RuntimeError(p.stderr.decode('utf-8', errors='replace'))
            unit['audio'] = filename
    driver.save_json(out / 'transcript.json', result)
    (out / 'transcript.txt').write_text(result['text'], encoding='utf-8')
    with (out / 'sentences.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['id', 'start_s', 'end_s', 'text', 'boundary_method', 'audio'])
        writer.writeheader()
        writer.writerows(result['units'])
    return {'audio': str(audio), 'output': str(out), 'status': result['status'], 'unit_count': len(result['units'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='单个音频、replies目录或运行目录')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--backend', choices=('whisper_api', 'funasr'), default='whisper_api',
                        help='转录后端：whisper_api（默认）或本地中文 funasr')
    parser.add_argument('--funasr-python', type=Path, help='FunASR 专用 Python 解释器路径')
    parser.add_argument('--offline', action='store_true', help='仅使用本地已缓存的 FunASR 模型')
    parser.add_argument('--basic-request', action='store_true', help='只发示例的 model/file 两个表单字段')
    parser.add_argument('--response-json', type=Path, help='离线处理已保存响应，只用于单个音频')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--no-cut', action='store_true')
    parser.add_argument('--reprocess-batch', action='store_true', help='离线重处理已有ASR批次，不调用API')
    args = parser.parse_args()
    if args.backend == 'funasr' and not args.reprocess_batch and not args.response_json:
        default_py = driver.ROOT / '.venv_funasr' / 'Scripts' / 'python.exe'
        funasr_py = args.funasr_python.resolve() if args.funasr_python else (default_py if default_py.is_file() else Path(sys.executable))
        cmd = [str(funasr_py), '-X', 'utf8', str(driver.ROOT / 'transcribe_funasr.py'), str(args.input)]
        if args.output_dir:
            cmd += ['--output-dir', str(args.output_dir)]
        if args.no_cut:
            cmd.append('--no-cut')
        if args.offline:
            cmd.append('--offline')
        raise SystemExit(subprocess.run(cmd, check=False).returncode)
    cached = None
    if args.reprocess_batch:
        if args.response_json:
            parser.error('--reprocess-batch 与 --response-json 不可同时使用')
        cached = driver.load_json(args.input.resolve() / 'index.json')['files']
        audios = [Path(row['audio']) for row in cached]
    else:
        audios = select_audio(args.input)
    if not audios:
        parser.error('未找到音频')
    if args.response_json and len(audios) != 1:
        parser.error('--response-json 仅用于单个音频')
    driver.load_env(driver.ROOT / '.env')
    key = os.environ.get('TONGJI_ASR_API_KEY', '').strip()
    if not key and not args.response_json and cached is None:
        parser.error('请在 .env 设置 TONGJI_ASR_API_KEY')
    root = args.output_dir or (args.input.resolve().parent if args.input.is_file() else args.input.resolve()) / ('asr_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, audio in enumerate(audios, 1):
        target = root / f'{i:04d}_{audio.stem}'
        try:
            raw_path = Path(cached[i-1]['output']) / 'raw_response.json' if cached is not None else args.response_json
            row = process(audio, target, driver.load_json(raw_path) if raw_path else None,
                          key, args.basic_request, args.timeout, not args.no_cut)
        except Exception as exc:
            row = {'audio': str(audio), 'output': str(target), 'status': 'failed',
                   'error': str(exc).replace(key, '[REDACTED]') if key else str(exc)}
            target.mkdir(exist_ok=True)
            driver.save_json(target / 'error.json', row)
        rows.append(row)
        print(f"{audio.name}: {row['status']}", flush=True)
        driver.save_json(root / 'index.json', {'endpoint': ENDPOINT, 'files': rows})
    print(f'ASR output: {root}')
    if any(row['status'] == 'failed' for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
