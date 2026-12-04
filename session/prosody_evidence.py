"""Time-resolved evidence for sentence prosody judgments."""
import math
from statistics import median

from extract_acoustics import ACTIVITY_DBFS, FRAME_S, PITCH_FLOOR_HZ


WINDOW_S, STRIDE_S = .5, .25
ENDING_S = .35
BIN_FRAMES = 5
PROSODY_EVIDENCE_VERSION = 'frame_tracks_50ms_v2'
PROSODY_SCORING_VERSION = 'prosody_anchored_v1'

PROSODY_DIMENSIONS = ('pitch', 'stress', 'rhythm', 'pausing', 'final_intonation')
LOCAL_FEATURE_KEYS = ('windows', 'pause_intervals', 'ending_f0')
PROSODY_RUBRICS = {
    'pitch': '句中音高走势是否自然，是否有可听的突跳、平直或不合语义的调型；中文声调与合理强调本身不扣分。',
    'stress': '语境是否需要突出某个信息，实际听感及相邻时段的 F0、RMS 和音节时长是否支持该判断。',
    'rhythm': '语速、音节时长分布与节奏变化是否影响流畅度；有音节对齐时结合 local_acoustics.windows 的 aligned_syllables_per_s 与 acoustic_features.syllable_* 核对局部快慢。',
    'pausing': '停顿的位置和时长是否符合语义分组；试听并结合 local_acoustics.pause_intervals 核对是否落在语义边界。',
    'final_intonation': '句末音调、放慢与收束是否贴合句型；结合 local_acoustics.ending_f0 的起点、峰值与终点核对句末方向。',
}

PROSODY_FEATURE_ENUM_TEXT = '''feature 必须严格从以下完整路径枚举中择一填写，不得自造路径或省略前缀：
- 轨迹类：frame_tracks.pitch_hz、frame_tracks.rms_dbfs
- 局部摘要类：local_acoustics.windows、local_acoustics.pause_intervals、local_acoustics.ending_f0
- 整句统计类：acoustic_features.duration_s、acoustic_features.activity_s、acoustic_features.pause_count、acoustic_features.pauses_s、acoustic_features.pause_duration_s、acoustic_features.pause_ratio、acoustic_features.f0_hz、acoustic_features.rms_dbfs、acoustic_features.orthographic_unit_count、acoustic_features.orthographic_units_per_s、acoustic_features.orthographic_units_per_active_s
- 音节对齐类（按实际提供的字段引用）：acoustic_features.syllable_acoustics、acoustic_features.syllable_count、acoustic_features.syllable_durations_s、acoustic_features.syllable_duration_cv、acoustic_features.syllables_per_s、acoustic_features.syllables_per_aligned_speech_s、acoustic_features.initial_syllable_s、acoustic_features.final_syllable_s、acoustic_features.final_to_previous_median_duration_ratio。逐音节声学条目已包含文本和时间边界；只有时间边界可用时可引用 acoustic_features.syllables。
- 英语词级对齐类（按实际提供的字段引用）：acoustic_features.word_acoustics、acoustic_features.word_count、acoustic_features.word_durations_s、acoustic_features.word_duration_cv、acoustic_features.words_per_s、acoustic_features.words_per_aligned_speech_s、acoustic_features.initial_word_s、acoustic_features.final_word_s。窗口中的 aligned_words_per_s 是词每秒。
注意：ending_f0 和 pause_intervals 属于 local_acoustics，必须写作 local_acoustics.ending_f0 或 local_acoustics.pause_intervals，不可写作 ending_f0、contours.ending_f0 或 acoustic_features.pause_intervals；不可只写 acoustic_features。'''

PROSODY_BASE_GUIDANCE = f'''仅评价目标句句内韵律，结合句型、语义、普通话声调和自然的强调或情绪表达。
每维先听辨现象，再引用局部声学数据，说明听感与特征是否相互支持及对语义或流畅度的影响。
frame_tracks 保存压缩后的局部序列，第 i 个值（从 0 开始）的时间为 first_center_s + i × hop_s；pitch_hz 中 null 表示无可用 F0。
local_acoustics.windows 按短窗列出 F0、RMS 活动。对齐可用时比较相邻窗的 aligned_syllables_per_s 或 aligned_words_per_s，并用对应的音节或词时长核对局部快慢。英语词长受词内音节数量影响，结合发音内容和试听判断。对齐缺失时，精确词界和音节时长留为未知。
对 local_acoustics.pause_intervals 逐条核对是否落在语义边界；用 local_acoustics.ending_f0 的起点、峰值和终点核对句末走势（先升后降时保留两段走势）。
同一现象主要在最相关的维度计分，若影响另一维度须解释独立影响。高分也须提供正向声学证据。
{PROSODY_FEATURE_ENUM_TEXT}'''


PROSODY_SCORE_ANCHORS = '''本任务按以下句内锚点评分。先核查局部，再根据可听影响逐维定分：
- 节奏：有对齐时，找出连续音节明显变快或变慢的候选。用实际音节时长与邻段核对；短窗音节率升降可能来自停顿或窗位置。回听确认是否突兀、挤在一起或拖长。整句流畅不能抵消可定位的局部异常。
- 停顿：核对每段低能量间隔前后的词语和语义关系。能听见的断开若落在紧密词组内部，或打断本应连读的信息，需按影响扣分。合理换气、语义分组和用于强调的停顿可保留高分。
- 音高：核对可疑突跳、平直或突降前后的有声片段，结合普通话声调判断。孤立追踪尖峰和无声区不能单独作为异常。重音需核对重点词与邻近音节的可听对比。句末需核对末尾调型与句型、意图。
- 5 分：回听和相关局部证据支持该维表现自然，已核查其可疑位置。4 分：有轻微但可听、可定位的不顺。3 分：有明确的局部问题并打断自然流畅度，内容仍容易理解。2 分：明显问题较严重、持续或反复。1 分：该维严重破坏整句听感或理解。
- 对任何确认的可听问题，在最相关维度降分，并在 problem_spans 给出时间段、可辨词语和具体问题。理由同时说明邻近对照、听到的影响及相关证据。对同一维度给 5 分时，理由不得同时确认该维有缺陷。语句可听清本身不能证明韵律自然。对齐或听感不足以支撑判断时标记证据不足，不凭单一指标判异常。'''

PROSODY_GUIDANCE = PROSODY_BASE_GUIDANCE + '\n\n' + PROSODY_SCORE_ANCHORS


def compact_prosody_context(container):
    """Omit the timing-only list when the acoustic rows fully preserve it."""
    features = container.get('acoustic_features', {})
    compact = dict(features)
    for timing, acoustics in (('syllables', 'syllable_acoustics'), ('words', 'word_acoustics')):
        items, measured = features.get(timing) or [], features.get(acoustics) or []
        if items and len(items) == len(measured) and all(
            key in row and row[key] == value for item, row in zip(items, measured) for key, value in item.items()
        ):
            del compact[timing]
    return {**container, 'acoustic_features': compact} if compact != features else container


def allowed_feature_paths(container):
    """Return the exact set of valid dotted feature paths present in a prosody context/packet."""
    fields = {f'acoustic_features.{key}' for key in container.get('acoustic_features', {})}
    fields.update(f'frame_tracks.{key}' for key in container.get('frame_tracks', {}))
    local = container.get('local_acoustics', {})
    fields.update(f'local_acoustics.{key}' for key in LOCAL_FEATURE_KEYS if key in local)
    return fields


def slice_track(series, start, end):
    center, hop = series['first_center_s'], series['hop_s']
    if center is None:
        return {'first_center_s': None, 'hop_s': hop, 'values': []}
    first = max(0, math.ceil((start - center) / hop - 1e-9))
    stop = min(len(series['values']), math.ceil((end - center) / hop - 1e-9))
    values = series['values'][first:stop] if stop > first else []
    return {'first_center_s': round(center + first * hop, 4) if values else None, 'hop_s': hop, 'values': values}


def compress_track(series, bin_frames=BIN_FRAMES, decimals=1):
    """Downsample a dense 10 ms track by taking the median over non-overlapping frame bins."""
    center, hop, values = series['first_center_s'], series['hop_s'], series['values']
    new_hop = round(hop * bin_frames, 4)
    if center is None or not values:
        return {'first_center_s': None, 'hop_s': new_hop, 'values': []}
    if len(values) < bin_frames:
        valid = [value for value in values if value is not None]
        mid_center = round(center + ((len(values) - 1) / 2) * hop, 4)
        return {'first_center_s': mid_center, 'hop_s': round(len(values) * hop, 4),
                'values': [round(median(valid), decimals) if valid else None]}
    binned = []
    min_tail = (bin_frames + 1) // 2
    for idx in range(0, len(values), bin_frames):
        chunk = values[idx:idx + bin_frames]
        if len(chunk) < min_tail:
            break
        valid = [value for value in chunk if value is not None]
        binned.append(round(median(valid), decimals) if valid else None)
    new_center = round(center + ((bin_frames - 1) / 2) * hop, 4)
    return {'first_center_s': new_center if binned else None, 'hop_s': new_hop, 'values': binned}


def window_summary(tracks, start, end, syllables, words=None):
    pitch = slice_track(tracks['pitch_hz'], start, end)['values']
    rms = slice_track(tracks['rms_dbfs'], start, end)['values']
    f0 = [value for value in pitch if value is not None]
    row = {
        'start_s': round(start, 4), 'end_s': round(end, 4),
        'f0_median_hz': round(median(f0), 1) if f0 else None,
        'f0_valid_frames': len(f0), 'f0_frames': len(pitch),
        'rms_median_dbfs': round(median(rms), 1) if rms else None,
        'rms_active_frame_fraction': round(sum(value >= ACTIVITY_DBFS for value in rms) / len(rms), 2) if rms else None,
    }
    for label, items in (('syllable', syllables), ('word', words)):
        if items:
            count = sum(start <= (item['start_s'] + item['end_s']) / 2 < end for item in items)
            row[f'aligned_{label}_count'] = count
            row[f'aligned_{label}s_per_s'] = round(count / (end - start), 2)
    return row


def summarize_ending(pitch, start, end):
    tail = slice_track(pitch, max(start, end - ENDING_S), end)
    values = [(round(tail['first_center_s'] + i * tail['hop_s'], 4), round(value, 1))
              for i, value in enumerate(tail['values']) if value is not None]
    if not values:
        return None
    first, last = values[0], values[-1]
    peak = max(values, key=lambda point: point[1])
    return {'start_s': round(max(start, end - ENDING_S), 4), 'end_s': round(end, 4), 'valid_f0_frames': len(values),
            'first_f0_point': first, 'peak_f0_point': peak, 'last_f0_point': last,
            'last_minus_first_hz': round(last[1] - first[1], 1) if len(values) > 1 else None}


def prosody_evidence(tracks, start, end, stats):
    if not all(name in tracks for name in ('pitch_hz', 'rms_dbfs')):
        return {}
    dense, compact = {}, {}
    for name, unit, width in (('pitch_hz', 'Hz', 3 / PITCH_FLOOR_HZ), ('rms_dbfs', 'dBFS', FRAME_S)):
        # Each frame's analysis window must fit in the audio sent to the judge.
        sliced = slice_track(tracks[name], start + width / 2, end - width / 2)
        dense[name] = {**sliced, 'unit': unit, 'analysis_window_s': round(width, 4)}
        compact[name] = {**compress_track(sliced), 'unit': unit, 'analysis_window_s': round(width, 4)}
    count = max(1, math.ceil((end - start - WINDOW_S) / STRIDE_S - 1e-9) + 1)
    windows = []
    for i in range(count):
        left = round(start + i * STRIDE_S, 4)
        right = round(end, 4) if i == count - 1 else round(min(end, left + WINDOW_S), 4)
        windows.append(window_summary(dense, left, right, stats.get('syllables'), stats.get('words')))
    return {
        'frame_tracks': compact,
        'local_acoustics': {
            'window_s': WINDOW_S, 'stride_s': STRIDE_S, 'rms_activity_threshold_dbfs': ACTIVITY_DBFS,
            'windows': windows,
            'pause_intervals': [{'start_s': left, 'end_s': right, 'duration_s': round(right - left, 4)}
                                for left, right in stats.get('pauses_s', [])],
            'ending_f0': summarize_ending(dense['pitch_hz'], start, end),
        },
    }
