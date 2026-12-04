param(
    [string]$Config = (Join-Path $PSScriptRoot 'session1.json'),
    [string]$Scenario,
    [switch]$Inspect,
    [switch]$Test,
    [switch]$Standardize,
    [string]$ExportReplies,
    [string]$InputDir,
    [string]$SessionName,
    [string]$Transcribe,
    [switch]$AsrBasic,
    [string]$ReprocessAsr,
    [string]$PrepareEvaluation,
    [string]$AsrBatch,
    [string]$EvaluationOutput,
    [string]$ScoreNaturalness,
    [switch]$DiagnosticNaturalness,
    [string]$ScoreSpeaker,
    [switch]$DiagnosticSpeaker,
    [string]$SpeakerPython,
    [string]$ExtractAcoustics,
    [switch]$DiagnosticAcoustics,
    [string]$PrepareJudges,
    [string]$RunJudges,
    [string[]]$JudgeArguments,
    [string]$BenchmarkRun,
    [string[]]$BenchmarkArguments,
    [switch]$CalibrateJudges,
    [string[]]$CalibrationArguments,
    [string]$CompareBenchmark,
    [string]$ComparisonOutputDir
)
$ErrorActionPreference = 'Stop'
$pythonPath = $env:PYTHON_EXE
if (-not $pythonPath) {
    $localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython) { $pythonPath = $localPython }
}
if (-not $pythonPath) {
    $codexPython = Get-ChildItem -Path 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.*\dependencies\python\python.exe' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($codexPython) { $pythonPath = $codexPython.FullName }
}
if (-not $pythonPath) {
    $pythonPath = (Get-Command python -ErrorAction Stop).Source
}
if ($AsrBatch -and -not $PrepareEvaluation) {
    throw '-AsrBatch requires -PrepareEvaluation.'
}
if ($EvaluationOutput -and -not ($PrepareEvaluation -or $ScoreNaturalness -or $ScoreSpeaker -or $ExtractAcoustics -or $PrepareJudges)) {
    throw '-EvaluationOutput requires an evaluation stage.'
}
if ($DiagnosticNaturalness -and -not $ScoreNaturalness) {
    throw '-DiagnosticNaturalness requires -ScoreNaturalness.'
}
if (($DiagnosticSpeaker -or $SpeakerPython) -and -not $ScoreSpeaker) {
    throw '-DiagnosticSpeaker and -SpeakerPython require -ScoreSpeaker.'
}
if ($DiagnosticAcoustics -and -not $ExtractAcoustics) {
    throw '-DiagnosticAcoustics requires -ExtractAcoustics.'
}
if ($JudgeArguments -and -not ($PrepareJudges -or $RunJudges)) {
    throw '-JudgeArguments requires -PrepareJudges or -RunJudges.'
}
if ($BenchmarkArguments -and -not $BenchmarkRun) {
    throw '-BenchmarkArguments requires -BenchmarkRun.'
}
if ($CalibrationArguments -and -not $CalibrateJudges) {
    throw '-CalibrationArguments requires -CalibrateJudges.'
}
if ([bool]$CompareBenchmark -ne [bool]$ComparisonOutputDir) {
    throw 'Use -CompareBenchmark and -ComparisonOutputDir together.'
}
$evaluationStages = @(
    $PrepareEvaluation, $ScoreNaturalness, $ScoreSpeaker, $ExtractAcoustics, $PrepareJudges,
    $RunJudges, $BenchmarkRun, $CalibrateJudges, $CompareBenchmark
) | Where-Object { $_ }
if ($evaluationStages.Count -gt 1) {
    throw 'Run each evaluation stage separately.'
}
if ($CompareBenchmark) {
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'compare_benchmark.py') $CompareBenchmark --output-dir $ComparisonOutputDir
} elseif ($CalibrateJudges) {
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'calibrate_judges.py') @CalibrationArguments
} elseif ($BenchmarkRun) {
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'run_benchmark.py') $BenchmarkRun @BenchmarkArguments
} elseif ($PrepareJudges) {
    $prepareJudgeArgs = @($PrepareJudges) + $JudgeArguments
    if ($EvaluationOutput) { $prepareJudgeArgs += @('--output', $EvaluationOutput) }
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'prepare_judges.py') @prepareJudgeArgs
} elseif ($RunJudges) {
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'run_judges.py') $RunJudges @JudgeArguments
} elseif ($ExtractAcoustics) {
    $acousticArgs = @($ExtractAcoustics)
    if ($DiagnosticAcoustics) { $acousticArgs += '--diagnostic' }
    if ($EvaluationOutput) { $acousticArgs += @('--output', $EvaluationOutput) }
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'extract_acoustics.py') @acousticArgs
} elseif ($ScoreSpeaker) {
    if (-not $SpeakerPython) {
        $speakerRuntime = Join-Path $PSScriptRoot '..\..\bench_v1\.python\cpython-3.11.17-windows-x86_64-none\python.exe'
        $SpeakerPython = if (Test-Path -LiteralPath $speakerRuntime) { $speakerRuntime } else { $pythonPath }
    }
    $speakerArgs = @($ScoreSpeaker)
    if ($DiagnosticSpeaker) { $speakerArgs += '--diagnostic' }
    if ($EvaluationOutput) { $speakerArgs += @('--output', $EvaluationOutput) }
    & $SpeakerPython -B -X utf8 (Join-Path $PSScriptRoot 'score_speaker.py') @speakerArgs
} elseif ($ScoreNaturalness) {
    $naturalnessArgs = @($ScoreNaturalness)
    if ($DiagnosticNaturalness) { $naturalnessArgs += '--diagnostic' }
    if ($EvaluationOutput) { $naturalnessArgs += @('--output', $EvaluationOutput) }
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'score_naturalness.py') @naturalnessArgs
} elseif ($PrepareEvaluation) {
    $evaluationArgs = @($PrepareEvaluation)
    if ($AsrBatch) { $evaluationArgs += @('--asr-batch', $AsrBatch) }
    if ($EvaluationOutput) { $evaluationArgs += @('--output', $EvaluationOutput) }
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'prepare_evaluation.py') @evaluationArgs
} elseif ($ReprocessAsr) {
    & $pythonPath (Join-Path $PSScriptRoot 'transcribe_replies.py') $ReprocessAsr --reprocess-batch
} elseif ($Transcribe) {
    $asrArgs = @($Transcribe)
    if ($AsrBasic) { $asrArgs += '--basic-request' }
    & $pythonPath (Join-Path $PSScriptRoot 'transcribe_replies.py') @asrArgs
} elseif ($ExportReplies) {
    & $pythonPath (Join-Path $PSScriptRoot 'export_replies.py') $ExportReplies
} elseif ($Standardize) {
    if ($InputDir) {
        $standardizeArgs = @('--input-dir', $InputDir)
        if ($SessionName) { $standardizeArgs += @('--name', $SessionName) }
        & $pythonPath (Join-Path $PSScriptRoot 'standardize_inputs.py') @standardizeArgs
    } else {
        & $pythonPath (Join-Path $PSScriptRoot 'standardize_inputs.py') --config $Config
    }
} elseif ($Test) {
    Push-Location $PSScriptRoot
    try { & $pythonPath -m unittest discover -s tests -v }
    finally { Pop-Location }
} else {
    $driverArgs = @('--config', $Config)
    if ($Inspect) { $driverArgs += '--inspect' }
    if ($Scenario) { $driverArgs += @('--scenario', $Scenario) }
    & $pythonPath -X utf8 (Join-Path $PSScriptRoot 'driver.py') @driverArgs
}
exit $LASTEXITCODE
