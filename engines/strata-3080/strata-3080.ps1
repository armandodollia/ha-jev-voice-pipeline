# HomeStrata launcher for RTX 3080 (<worker-3080-ip>)
# Serves CodeAgent-v3 Qwen4-35B-A3B and on-demand Mistral 5 Nano 95B via Niko1221/Strata v0.2.37 on 0.0.0.0:8080
$ErrorActionPreference = 'Stop'

$StrataRoot = 'C:\HomeLLM\strata-v0237\terminal'
$PythonExe  = 'C:\HomeLLM\strata-v0237\terminal\.venv\Scripts\python.exe'
$ConfigPath = 'C:\strata-models\codeagent-v3\strata-3080.json'
$LogDir     = 'C:\HomeLLM\logs'
$ServerLog  = Join-Path $LogDir 'strata-3080-server.log'

New-Item -ItemType Directory -Force $LogDir | Out-Null

# Rotate server log if it exceeds 20 MiB
if ((Test-Path $ServerLog) -and ((Get-Item $ServerLog).Length -gt 20MB)) {
    Move-Item -Force $ServerLog "$ServerLog.1"
}

$ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
Add-Content -Path $ServerLog -Value "==== HomeStrata start $ts ===="

Set-Location $StrataRoot
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'

# Run server.py in the foreground (Task Scheduler handles boot start + RestartOnFailure)
$proc = Start-Process -FilePath $PythonExe -ArgumentList @(
    '-u', '-m', 'serve.server',
    '--engine', 'strata',
    '--config', $ConfigPath,
    '--host', '0.0.0.0',
    '--port', '8080',
    '--no-api-key',
    '--offline'
) -WorkingDirectory $StrataRoot -NoNewWindow -PassThru -Wait `
  -RedirectStandardOutput (Join-Path $LogDir 'strata-3080-stdout.log') `
  -RedirectStandardError  (Join-Path $LogDir 'strata-3080-stderr.log')

$code = $proc.ExitCode
$tsEnd = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
Add-Content -Path $ServerLog -Value "==== HomeStrata exit $tsEnd (code=$code) ====" -Encoding utf8
exit $code
