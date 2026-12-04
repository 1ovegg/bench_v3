"""Run the benchmark stages on one saved voice capture and compile its report."""
import argparse
from pathlib import Path
import subprocess
import sys

from benchmark_report import build, markdown
from evaluation_common import write_new_json
from export_replies import load
from prepare_judges import RUBRICS, relative_path


ROOT = Path(__file__).resolve().parent
LOCAL_ECAPA_PYTHON = ROOT.parents[1] / 'bench_v1' / '.python' / 'cpython-3.11.17-windows-x86_64-none' / 'python.exe'


def evaluate(args):
    run, out = args.run.resolve(), args.output_dir.resolve()
    summary = load(run / 'summary.json')
    if summary['test_mode']:
        raise ValueError('模拟采集不进入语音 Benchmark 评分')
    if summary['status'] != 'completed' and not args.diagnostic:
        raise ValueError('未完成的采集须显式指定 --diagnostic')
    if args.asr_batch and not (args.asr_batch / 'index.json').is_file():
        raise FileNotFoundError('指定的 ASR 批次缺少 index.json')
    out.mkdir(parents=True, exist_ok=False)
    logs = out / 'logs'
    logs.mkdir()
    stages, files = {}, {}
    diagnostic = ['--diagnostic'] if args.diagnostic else []

    def set_status(stage, status, exists=None, **details):
        stages[stage] = {'status': status, **details}
        if exists is not None:
            files[stage] = relative_path(exists, out)

    def execute(stage, script, options, expected, python=sys.executable):
        logfile = logs / f'{stage}.log'
        print(f'[{stage}] running', flush=True)
        with logfile.open('x', encoding='utf-8') as stream:
            try:
                completed = subprocess.run([str(python), '-B', '-X', 'utf8', str(ROOT / script), *map(str, options)],
                                           stdout=stream, stderr=subprocess.STDOUT, check=False)
                code = completed.returncode
            except OSError as exc:
                stream.write(str(exc) + '\n')
                code = 1
        artifact = expected if expected.is_file() else None
        status = ('completed' if code == 0 else 'partial') if artifact else 'failed'
        set_status(stage, status, artifact, exit_code=code, log=relative_path(logfile, out))
        print(f'[{stage}] {status}', flush=True)
        return artifact

    reply_index = run / 'replies' / 'index.json'
    if reply_index.is_file():
        set_status('reply_export', 'provided', reply_index)
    elif reply_index.parent.exists() and any(reply_index.parent.iterdir()):
        set_status('reply_export', 'failed', reason='replies 目录中已有文件，需确认索引或先运行旧版离线导出')
    else:
        execute('reply_export', 'export_replies.py', [run], reply_index)
    if not reply_index.is_file():
        write_new_json(out / 'workflow_error.json', {'stages': stages, 'files': files})
        return 1

    batch = None
    if args.asr_batch:
        batch = args.asr_batch.resolve()
        set_status('asr', 'provided', batch / 'index.json')
    elif args.transcribe:
        destination = out / 'asr'
        transcribe_opts = [run, '--output-dir', destination, '--backend', args.transcribe_backend]
        if args.transcribe_backend == 'funasr' and not args.download_funasr:
            transcribe_opts.append('--offline')
        index = execute('asr', 'transcribe_replies.py', transcribe_opts, destination / 'index.json')
        batch = index.parent if index else None
    else:
        set_status('asr', 'not_requested')

    if args.alignment:
        aligned = out / 'aligned_transcripts'
        options = [run, '--alignment', args.alignment.resolve(), '--output-dir', aligned]
        if batch:
            options += ['--asr-batch', batch]
        index = execute('alignment', 'import_alignment.py', options, aligned / 'index.json')
        if index is not None:
            batch = index.parent
    elif args.auto_align:
        if not batch:
            set_status('alignment', 'blocked', reason='自动音节强制对齐需要 ASR 转录批次')
        else:
            auto_json = out / 'auto_alignment.json'
            align_options = [run, '--asr-batch', batch, '--output', auto_json]
            if not args.download_aligner:
                align_options.append('--offline')
            generated = execute('syllable_alignment', 'align_syllables.py', align_options, auto_json)
            if generated:
                aligned = out / 'aligned_transcripts'
                index = execute('alignment', 'import_alignment.py',
                                [run, '--alignment', generated, '--asr-batch', batch, '--output-dir', aligned],
                                aligned / 'index.json')
                if index is not None:
                    batch = index.parent
    else:
        set_status('alignment', 'not_requested')

    manifest_path = out / 'evaluation_input.json'
    manifest_options = [run, '--output', manifest_path]
    if batch:
        manifest_options += ['--asr-batch', batch]
    manifest_file = execute('evaluation_input', 'prepare_evaluation.py', manifest_options, manifest_path)
    if not manifest_file:
        write_new_json(out / 'workflow_error.json', {'stages': stages, 'files': files})
        return 1

    artifacts = {}

    def evaluate_stage(name, script, target, extra=(), python=sys.executable):
        path = out / target
        result = execute(name, script, [manifest_path, '--output', path, *diagnostic, *extra], path, python)
        if result:
            artifacts[name] = load(result)
        return result

    timing_options = ['--previous-bench', args.previous_bench.resolve()] if args.previous_bench else []
    evaluate_stage('timing', 'score_timing.py', 'timing.json', timing_options)
    evaluate_stage('naturalness', 'score_naturalness.py', 'naturalness.json', ['--offline'] if not args.download_utmos else [])
    default_speaker = LOCAL_ECAPA_PYTHON if LOCAL_ECAPA_PYTHON.is_file() else sys.executable
    speaker_python = args.speaker_python.resolve() if args.speaker_python else default_speaker
    speaker_options = []
    if args.speaker_baseline:
        speaker_options += ['--baseline', args.speaker_baseline.resolve()]
    if args.speaker_model:
        speaker_options += ['--model-dir', args.speaker_model.resolve()]
    speaker_file = evaluate_stage('speaker_consistency', 'score_speaker.py', 'speaker_consistency.json',
                                  speaker_options, speaker_python)
    acoustic_file = evaluate_stage('acoustics', 'extract_acoustics.py', 'acoustic_features.json')
    judges = None
    if acoustic_file:
        judge_options = ['--acoustics', acoustic_file]
        if speaker_file:
            judge_options += ['--speaker', speaker_file]
        if args.scenario:
            judge_options += ['--scenario', args.scenario.resolve(), '--turn-map', args.turn_map.resolve()]
        judges = evaluate_stage('judge_inputs', 'prepare_judges.py', 'judge_inputs.json', judge_options)
    else:
        set_status('judge_inputs', 'blocked', reason='缺少声学特征文件')

    if not (args.judge_live or args.judge_responses):
        set_status('judge_report', 'not_requested')
    elif not judges:
        set_status('judge_report', 'blocked', reason='缺少评审任务包')
    elif not any(job['status'] == 'ready' and (not args.judge_task or job['task'] in args.judge_task)
                 for job in artifacts['judge_inputs']['jobs']):
        set_status('judge_report', 'not_available', reason='所选评审任务缺少可评证据')
    else:
        destination = out / 'judgments'
        options = [judges, '--output-dir', destination]
        options += ['--live'] if args.judge_live else ['--responses', args.judge_responses.resolve()]
        for kind in args.judge_task:
            options += ['--task', kind]
        report = execute('judge_report', 'run_judges.py', options, destination / 'report.json')
        if report:
            artifacts['judge_report'] = load(report)

    report = build(load(manifest_path), artifacts, stages, files, args.diagnostic)
    write_new_json(out / 'benchmark_report.json', report)
    with (out / 'benchmark_report.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(markdown(report)) + '\n')
    print(f'Benchmark report: {out / "benchmark_report.md"}', flush=True)
    return int(any(stage['status'] in ('failed', 'partial', 'blocked') for stage in stages.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    asr = parser.add_mutually_exclusive_group()
    asr.add_argument('--asr-batch', type=Path)
    asr.add_argument('--transcribe', action='store_true')
    parser.add_argument('--transcribe-backend', choices=('whisper_api', 'funasr'), default='whisper_api')
    parser.add_argument('--download-funasr', action='store_true')
    align = parser.add_mutually_exclusive_group()
    align.add_argument('--alignment', type=Path, help='导入已审订或外部强制对齐的句界和音节')
    align.add_argument('--auto-align', action='store_true', help='使用 MMS_FA + pypinyin 自动进行中文音节强制对齐')
    parser.add_argument('--download-aligner', action='store_true')
    judges = parser.add_mutually_exclusive_group()
    judges.add_argument('--judge-live', action='store_true')
    judges.add_argument('--judge-responses', type=Path)
    parser.add_argument('--judge-task', choices=RUBRICS, action='append', default=[])
    parser.add_argument('--scenario', type=Path)
    parser.add_argument('--turn-map', type=Path)
    parser.add_argument('--previous-bench', type=Path)
    parser.add_argument('--speaker-python', type=Path)
    parser.add_argument('--speaker-baseline', type=Path)
    parser.add_argument('--speaker-model', type=Path)
    parser.add_argument('--download-utmos', action='store_true')
    args = parser.parse_args()
    if bool(args.scenario) != bool(args.turn_map):
        parser.error('--scenario 和 --turn-map 须同时指定')
    if args.judge_task and not (args.judge_live or args.judge_responses):
        parser.error('--judge-task 需要 --judge-live 或 --judge-responses')
    try:
        status = evaluate(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Benchmark 执行失败：{exc}\n')
    if status:
        parser.exit(status, '部分阶段未成功执行，详见报告及各阶段日志。\n')


if __name__ == '__main__':
    main()
