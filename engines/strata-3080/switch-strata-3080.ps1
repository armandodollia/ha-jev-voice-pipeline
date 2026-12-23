param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('1m', '64k', 'swarm', 'micro', '256k', 'mistral5')]
    [string]$Profile,

    [int]$TimeoutSeconds = 150
)

$ErrorActionPreference = 'Stop'
$sw = [System.Diagnostics.Stopwatch]::StartNew()

$GameWatchState = 'C:\HomeLLM\state\game_watch.json'
if (Test-Path $GameWatchState) {
    try {
        $gw = Get-Content $GameWatchState -Raw | ConvertFrom-Json
        $nowUnix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $age = if ($null -ne $gw.updated_at) { $nowUnix - [long]$gw.updated_at } else { 9999 }
        if ([bool]$gw.gaming -and $age -lt 120) {
            $reason = if ($gw.reason) { $gw.reason } else { 'game detected' }
            Write-Error "GAMING_ACTIVE: $reason"
            exit 2
        }
    } catch {
        # If state file is unreadable/mid-write, fall through
    }
}

$BaseDir    = 'C:\strata-models\codeagent-v3'
$ActiveCfg  = Join-Path $BaseDir 'strata-3080.json'
$SourceCfg  = Join-Path $BaseDir "strata-3080-$Profile.json"
$StatusUrl  = 'http://127.0.0.1:8080/v1/status'
$TaskName   = '\HomeStrata'

switch ($Profile) {
    '1m' {
        $TargetSlots = 1
        $TargetCtx   = 1048576
        $TargetModel = 'qwen4-3080'
    }
    '256k' {
        $TargetSlots = 1
        $TargetCtx   = 262144
        $TargetModel = 'qwen4-3080'
    }
    '64k' {
        $TargetSlots = 2
        $TargetCtx   = 65536
        $TargetModel = 'qwen4-3080'
    }
    'swarm' {
        $TargetSlots = 4
        $TargetCtx   = 32768
        $TargetModel = 'qwen4-3080'
    }
    'micro' {
        $TargetSlots = 8
        $TargetCtx   = 16384
        $TargetModel = 'qwen4-3080'
    }
    'mistral5' {
        $TargetSlots = 1
        $TargetCtx   = 1048576
        $TargetModel = 'mistral5-3080'
    }
    default {
        throw "Unsupported profile: $Profile"
    }
}

if (-not (Test-Path $SourceCfg)) {
    throw "Profile config not found: $SourceCfg"
}

function Get-StrataStatus {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $StatusUrl -TimeoutSec 3
        if ($resp.StatusCode -eq 200) {
            return ($resp.Content | ConvertFrom-Json)
        }
    } catch {
        return $null
    }
    return $null
}

function Test-ProfileActive($st) {
    if ($null -eq $st) { return $false }
    $loaded = [bool]$st.loaded
    $slots  = if ($null -ne $st.concurrency -and $null -ne $st.concurrency.serving) { [int]$st.concurrency.serving } else { 1 }
    $nctx   = if ($null -ne $st.context -and $null -ne $st.context.native) { [int]$st.context.native } elseif ($null -ne $st.cache_max_tokens) { [int]$st.cache_max_tokens } else { 0 }
    $model  = if ($null -ne $st.model) { [string]$st.model } else { '' }
    $modelOk = ($model -eq $TargetModel) -or ($TargetModel -eq 'qwen4-3080' -and $model -eq '')
    return ($loaded -and $modelOk -and $slots -eq $TargetSlots -and $nctx -eq $TargetCtx)
}

function Get-StrataProcesses {
    $procs = @()
    $procs += Get-Process -Name 'strata', 'strata-vision', 'strata-nemochonk' -ErrorAction SilentlyContinue
    $pyProcs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like '*serve.server*' -and $_.CommandLine -like '*strata-3080.json*' }
    foreach ($p in $pyProcs) {
        $gp = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
        if ($gp) { $procs += $gp }
    }
    return $procs
}

# 1. Fast path: already loaded with the requested profile
$cur = Get-StrataStatus
if (Test-ProfileActive $cur) {
    Write-Output ("ALREADY_ACTIVE profile={0} slots_total={1} n_ctx={2} elapsed_s={3:F2}" -f $Profile, $TargetSlots, $TargetCtx, $sw.Elapsed.TotalSeconds)
    exit 0
}

# 2. Copy requested profile config over strata-3080.json
Copy-Item -Path $SourceCfg -Destination $ActiveCfg -Force

# 3. Stop \HomeStrata task and ensure engine/server processes exit cleanly
& schtasks /End /TN $TaskName 2>&1 | Out-Null

$stopDeadline = (Get-Date).AddSeconds(15)
while ((Get-Date) -lt $stopDeadline) {
    $alive = Get-StrataProcesses
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Milliseconds 300
}

$alive = Get-StrataProcesses
if ($alive.Count -gt 0) {
    foreach ($p in $alive) {
        try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
    Start-Sleep -Milliseconds 800
}

# 4. Start \HomeStrata task
& schtasks /Run /TN $TaskName 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "schtasks /Run /TN $TaskName failed with exit code $LASTEXITCODE"
}

# 5. Poll until loaded with matching slots_total and n_ctx
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 750
    $st = Get-StrataStatus
    if (Test-ProfileActive $st) {
        Write-Output ("SWAPPED profile={0} slots_total={1} n_ctx={2} elapsed_s={3:F2}" -f $Profile, $TargetSlots, $TargetCtx, $sw.Elapsed.TotalSeconds)
        exit 0
    }
}

$last = Get-StrataStatus
$lastInfo = if ($last) { "loaded=$($last.loaded) slots=$($last.concurrency.serving) n_ctx=$($last.context.native)" } else { "unreachable" }
throw ("Timed out after {0}s waiting for Strata profile={1} (target slots={2} n_ctx={3}; last={4})" -f $TimeoutSeconds, $Profile, $TargetSlots, $TargetCtx, $lastInfo)
