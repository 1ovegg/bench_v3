"""Validate and bind a preregistered scenario to a capture configuration."""
import hashlib
import json


PROFILE_FIELDS = {'persona_profile': ('identity', 'personality', 'behavior', 'language_style', 'constraints'),
                  'voice_persona_profile': ('stable_attributes', 'flexible_attributes')}


def validate_scenario(scene, clip_ids):
    for field in ('scenario_id', 'background', 'relationship', 'dialogue_goal'):
        value = scene.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'场景缺少 {field}')
    for profile, fields in PROFILE_FIELDS.items():
        if not isinstance(scene.get(profile), dict) or any(not scene[profile].get(field) for field in fields):
            raise ValueError(f'场景缺少完整的 {profile}')
    turns = scene.get('turns', [])
    turn_ids = [turn['turn_id'] for turn in turns]
    if len(turn_ids) < 2 or any(not isinstance(i, str) or not i.strip() for i in turn_ids) or len(set(turn_ids)) != len(turn_ids):
        raise ValueError('联合场景需要至少两个有唯一 ID 的话轮')
    for turn in turns:
        if turn['user_clip_id'] not in clip_ids:
            raise ValueError(f'场景话轮引用了未知录音：{turn["turn_id"]}')
        for field in ('user_text', 'user_emotion', 'expected_intent', 'allowed_variation'):
            if turn.get(field) in (None, '', []):
                raise ValueError(f'场景话轮 {turn["turn_id"]} 缺少 {field}')
        intensity = turn.get('expected_intensity')
        if type(intensity) is not int or not 1 <= intensity <= 5:
            raise ValueError(f'场景话轮 {turn["turn_id"]} 的预期强度需为 1–5 整数')


def bind_scenario(config, path):
    raw = path.read_bytes()
    scene = json.loads(raw.decode('utf-8-sig'))
    validate_scenario(scene, {clip['id'] for clip in config['clips']})
    role = {profile: {key: scene[profile][key] for key in fields} for profile, fields in PROFILE_FIELDS.items()}
    instructions = (config.get('instructions') or '请根据用户实际说出的内容进行对话。').rstrip()
    instructions += '\n始终遵循本次交互的角色和声音设定。\n' + json.dumps(role, ensure_ascii=False)
    return {**config, 'name': scene['scenario_id'], 'instructions': instructions,
            'scenario_sha256': hashlib.sha256(raw).hexdigest()}
