"""Standardize a session config or an audio folder, preserving silence and sources."""
import argparse
import hashlib
from pathlib import Path
import re
import driver

AUDIO_SUFFIXES = {'.wav', '.mp3', '.flac', '.ogg', '.opus', '.m4a', '.aac', '.wma'}


def natural_key(path):
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r'(\d+)', path.name)]


def write_standard(config, clips, root, name):
    root = Path(root).resolve()
    if not name or name in ('.', '..') or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError('会话名称必须为合法的单个文件名，不能包含路径分隔符')
    target = root / 'data' / 'standardized' / name
    output = root / f'{name}.standard.json'
    report_path = target / 'standardization_report.json'
    planned = [(target / f'clip_{i:04d}.wav', target / f'clip_{i:04d}.labels.json')
               for i in range(1, len(clips) + 1)]
    for path in [output, report_path, *(p for pair in planned for p in pair)]:
        if path.exists():
            raise FileExistsError(f'拒绝覆盖已有文件: {path}')
    target.mkdir(parents=True, exist_ok=True)
    new_clips, report = [], []
    for clip, (audio, label) in zip(clips, planned):
        with driver.wav_writer(audio, driver.IN_RATE) as writer:
            writer.writeframes(clip['pcm'])
        verified_events = clip.get('events', [])
        driver.save_json(label, {
            'schema_version': '1.0', 'clip_id': clip['id'], 'audio': audio.name,
            'status': 'verified' if verified_events else 'draft',
            'source_audio': clip['path'], 'duration_s': clip['duration_s'],
            'events': verified_events,
            'candidates_not_ground_truth': clip['speech_regions_candidate'],
            'annotation_note': '请听音核对，以文件起点为0秒。events为真实话轮/行为；句中停顿不拆话轮。draft的events必须为空。'})
        new_clips.append({'id': clip['id'], 'audio': audio.relative_to(root).as_posix(),
                          'labels': label.relative_to(root).as_posix(),
                          'after': clip['after'], 'gap_s': clip.get('gap_s', 0)})
        report.append({'clip_id': clip['id'], 'source': clip['path'],
                       'audio': str(audio), 'labels': str(label),
                       'duration_s': clip['duration_s'], 'sample_count': len(clip['pcm']) // 2,
                       'pcm_sha256': hashlib.sha256(clip['pcm']).hexdigest()})
    config = dict(config)
    config['clips'] = new_clips
    driver.save_json(output, config)
    driver.save_json(report_path, {'schema_version': '1.0', 'sample_rate': 16000,
        'channels': 1, 'sample_width_bytes': 2, 'silence_preserved': True,
        'loudness_normalization': False, 'files': report})
    print(f'标准配置: {output}')
    print(f'输入格式: WAV / 16000 Hz / mono / PCM16; 文件数: {len(clips)}')
    for row in report:
        print(f"  {Path(row['source']).name} -> {Path(row['audio']).name}: {row['duration_s']:.3f}s")
    return output


def standardize(config_path):
    config_path = Path(config_path).resolve()
    config = driver.load_json(config_path)
    clips = driver.prepare(config, config_path.parent)
    return write_standard(config, clips, config_path.parent, config_path.stem)


def standardize_directory(input_dir, project_root=None, name=None, template_path=None):
    root = Path(project_root or driver.ROOT).resolve()
    source = Path(input_dir).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    files = sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES),
                   key=natural_key)
    if not files:
        raise ValueError(f'文件夹中没有支持的音频: {source}')
    session_name = name or source.name
    template = Path(template_path) if template_path else root / 'session1.json'
    if template_path and not template.exists():
        raise FileNotFoundError(template)
    config = driver.load_json(template) if template.exists() else {
        'endpoint': 'wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue',
        'model': '1.2.6.1', 'voice': 'zh_female_vv_jupiter_bigtts',
        'frame_ms': 20, 'output_dir': 'outputs', 'quiet_ms': 1000,
        'response_timeout_s': 60, 'max_send_lag_ms': 500,
        'final_tail_s': 2, 'timeout_action': 'stop'}
    config['name'] = session_name
    config.pop('test_mode', None)
    config['clips'] = [{'id': f'clip{i}', 'audio': str(path), 'after': 'response_end', 'events': []}
                       for i, path in enumerate(files, 1)]
    clips = driver.prepare(config, root)
    return write_standard(config, clips, root, session_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--config', type=Path, help='根据已有会话配置标准化')
    source.add_argument('--input-dir', type=Path, help='直接扫描音频文件夹（不递归，文件名自然排序）')
    parser.add_argument('--name', help='文件夹模式的会话名，默认使用文件夹名')
    parser.add_argument('--template', type=Path, help='文件夹模式的 API/会话参数模板')
    args = parser.parse_args()
    if args.input_dir:
        standardize_directory(args.input_dir, name=args.name, template_path=args.template)
    else:
        if args.name or args.template:
            parser.error('--name 和 --template 仅用于 --input-dir 模式')
        standardize(args.config or driver.ROOT / 'session1.json')
