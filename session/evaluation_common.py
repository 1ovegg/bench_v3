import json

from export_replies import load


def load_evaluation_manifest(path, diagnostic):
    manifest = load(path)
    if manifest['schema_version'] != '1.0':
        raise ValueError('不支持的评测输入 schema_version')
    episode = manifest['episode']
    if episode['test_mode']:
        raise ValueError('模拟运行的测试音不能用于语音评测')
    if episode['status'] != 'completed' and not diagnostic:
        raise ValueError('运行未完成。如需分析完整回复，请显式指定 --diagnostic。')
    return manifest


def write_new_json(path, report):
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')
