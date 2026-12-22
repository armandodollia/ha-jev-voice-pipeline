# HomeStrataGameWatch: Lightweight game detector & auto-offloader for RTX 3080 (<worker-3080-ip>)
# Runs as SYSTEM scheduled task \HomeStrataGameWatch (AtStartup, hidden PowerShell loop every 5s).
# Mirrors the desktop's homellm.ps1 game detection (Steam RunningAppID across all user hives,
# Steam/Epic/EA/Ubisoft install paths, optional C:\HomeLLM\games.txt & ignore.txt, plus non-Strata GPU VRAM).
# Writes C:\HomeLLM\state\game_watch.json and serves GET http://+:8089/status for fast LAN checks by HomeLLM Gateway.

$ErrorActionPreference = 'Continue'

$Root          = 'C:\HomeLLM'
$StateDir      = Join-Path $Root 'state'
$LogDir        = Join-Path $Root 'logs'
$StateFile     = Join-Path $StateDir 'game_watch.json'
$LogFile       = Join-Path $LogDir 'game-watch-3080.log'
$ExtraGames    = Join-Path $Root 'games.txt'
$IgnoreFile    = Join-Path $Root 'ignore.txt'
$StatusUrl     = 'http://127.0.0.1:8080/v1/status'
$UnloadUrl     = 'http://127.0.0.1:8080/unload'
$TaskName      = '\HomeStrata'
$MinFreeVram   = 8500
$OtherVramGame = 1500   # MiB used by non-Strata GPU apps triggers offload even if exe isn't in a known game folder
$PollSeconds   = 5
$ResumeDelayS  = 15     # Seconds after game exits before restarting \HomeStrata
$HttpPort      = 8089

New-Item -ItemType Directory -Force $StateDir, $LogDir | Out-Null

function Write-Log($msg) {
    $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $msg
    try {
        if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 5MB)) {
            Move-Item -Force $LogFile "$LogFile.1" -ErrorAction SilentlyContinue
        }
        [IO.File]::AppendAllText($LogFile, "$line`r`n", [Text.UTF8Encoding]::new($false))
    } catch {}
}

function Read-List($path) {
    if (Test-Path $path) {
        Get-Content $path | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ -and -not $_.StartsWith('#') }
    }
}

function Get-GameRoots {
    $roots = @()
    foreach ($hive in Get-ChildItem 'Registry::HKEY_USERS' -ErrorAction SilentlyContinue) {
        $steam = Get-ItemProperty "Registry::$($hive.Name)\Software\Valve\Steam" -ErrorAction SilentlyContinue
        if ($steam.SteamPath) {
            $vdf = Join-Path $steam.SteamPath 'steamapps\libraryfolders.vdf'
            if (Test-Path $vdf) {
                foreach ($m in Select-String -Path $vdf -Pattern '"path"\s+"([^"]+)"') {
                    $roots += ($m.Matches[0].Groups[1].Value -replace '\\\\', '\').TrimEnd('\') + '\steamapps\common'
                }
            }
        }
    }
    $roots += 'C:\Program Files\Epic Games', 'C:\Program Files\EA Games',
              'C:\Program Files (x86)\Ubisoft\Ubisoft Game Launcher\games'
    $roots | Where-Object { Test-Path $_ } | ForEach-Object { $_.TrimEnd('\').ToLower() + '\' } | Select-Object -Unique
}

function Test-SteamGameRunning {
    foreach ($hive in Get-ChildItem 'Registry::HKEY_USERS' -ErrorAction SilentlyContinue) {
        $id = (Get-ItemProperty "Registry::$($hive.Name)\Software\Valve\Steam" -Name RunningAppID -ErrorAction SilentlyContinue).RunningAppID
        if ($id -and $id -ne 0) { return "steam app $id" }
    }
    $null
}

function Find-RunningGame($roots) {
    $steam = Test-SteamGameRunning
    if ($steam) { return $steam }
    $extra  = @(Read-List $ExtraGames)
    $ignore = @(Read-List $IgnoreFile)
    foreach ($p in Get-Process -ErrorAction SilentlyContinue) {
        $exe = "$($p.ProcessName).exe".ToLower()
        if ($ignore -contains $exe) { continue }
        if ($extra -contains $exe) { return $exe }
        $path = try { $p.Path } catch { $null }
        if (-not $path) { continue }
        $path = $path.ToLower()
        foreach ($r in $roots) {
            if ($path.StartsWith($r)) { return $path }
        }
    }
    $null
}

function Get-StrataPids {
    $pids = @{}
    Get-Process -Name 'strata', 'strata-vision', 'strata-nemochonk' -ErrorAction SilentlyContinue | ForEach-Object { $pids[$_.Id] = $true }
    $pids
}

function Get-VramInfo {
    try {
        $raw = (& nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits) | Select-Object -First 1
        if (-not $raw) { return $null }
        $parts = $raw -split ',' | ForEach-Object { [int]($_.Trim()) }
        if ($parts.Count -lt 3) { return $null }
        $total = $parts[0]; $used = $parts[1]; $free = $parts[2]

        # Estimate non-Strata GPU VRAM using Windows GPU Process Memory counters
        $strataPids = Get-StrataPids
        $strataMiB = 0
        try {
            $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
            foreach ($s in $samples) {
                if ($s.InstanceName -match '^pid_(\d+)_' -and $strataPids.ContainsKey([int]$matches[1])) {
                    $strataMiB += [int]($s.CookedValue / 1MB)
                }
            }
        } catch {
            # Fallback: if no strata.exe is running, strataMiB is 0
            if ($strataPids.Count -eq 0) { $strataMiB = 0 } else { $strataMiB = -1 }
        }
        $othersMiB = if ($strataMiB -ge 0) { [math]::Max(0, $used - $strataMiB) } else { 0 }
        return @{
            TotalMiB  = $total
            UsedMiB   = $used
            FreeMiB   = $free
            StrataMiB = $strataMiB
            OthersMiB = $othersMiB
        }
    } catch {
        return $null
    }
}

function Get-StrataLoaded {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $StatusUrl -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $obj = $resp.Content | ConvertFrom-Json
            return [bool]$obj.loaded
        }
    } catch {}
    return $false
}

function Invoke-StrataUnload {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $UnloadUrl -ContentType 'application/json' -Body '{}' -TimeoutSec 10
        Write-Log "POST /unload -> HTTP $($resp.StatusCode) $($resp.Content)"
        return ($resp.StatusCode -eq 200)
    } catch {
        $code = try { [int]$_.Exception.Response.StatusCode } catch { 0 }
        if ($code -eq 409) {
            Write-Log "POST /unload returned 409 busy; retrying with ?wait=10"
            try {
                $resp2 = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$UnloadUrl?wait=10" -ContentType 'application/json' -Body '{}' -TimeoutSec 15
                Write-Log "POST /unload?wait=10 -> HTTP $($resp2.StatusCode) $($resp2.Content)"
                return ($resp2.StatusCode -eq 200)
            } catch {
                Write-Log "POST /unload?wait=10 failed: $_"
            }
        } else {
            Write-Log "POST /unload failed: $_"
        }
        return $false
    }
}

function Stop-HomeStrataTask {
    Write-Log "Stopping $TaskName task to protect gaming session"
    & schtasks /End /TN $TaskName 2>&1 | Out-Null
    Start-Sleep -Seconds 1
    Get-Process -Name 'strata', 'strata-vision', 'strata-nemochonk' -ErrorAction SilentlyContinue | ForEach-Object {
        try { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like '*serve.server*' -and $_.CommandLine -like '*strata-3080.json*' } |
        ForEach-Object {
            try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
        }
}

function Start-HomeStrataTask {
    Write-Log "Starting $TaskName task (gaming ended)"
    & schtasks /Run /TN $TaskName 2>&1 | Out-Null
}

function Test-HomeStrataRunning {
    $t = Get-ScheduledTask -TaskName 'HomeStrata' -ErrorAction SilentlyContinue
    if ($t -and $t.State -eq 'Running') { return $true }
    $py = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like '*serve.server*' -and $_.CommandLine -like '*strata-3080.json*' }
    return ($null -ne $py)
}

# Shared state for the lightweight HTTP status server on :8089
$Shared = [hashtable]::Synchronized(@{
    Json = '{"gaming":false,"vram_blocked":false,"reason":"starting","updated_at":0}'
})

# Start lightweight HTTP listener in a background runspace (no extra processes)
$httpRunspace = $null
$httpPS = $null
try {
    $httpRunspace = [runspacefactory]::CreateRunspace()
    $httpRunspace.Open()
    $httpRunspace.SessionStateProxy.SetVariable('Shared', $Shared)
    $httpRunspace.SessionStateProxy.SetVariable('HttpPort', $HttpPort)
    $httpPS = [powershell]::Create()
    $httpPS.Runspace = $httpRunspace
    [void]$httpPS.AddScript({
        $listener = New-Object System.Net.HttpListener
        $listener.Prefixes.Add("http://+:$HttpPort/")
        $listener.Start()
        while ($listener.IsListening) {
            try {
                $ctx = $listener.GetContext()
                $path = $ctx.Request.Url.AbsolutePath
                if ($path -eq '/status' -or $path -eq '/health' -or $path -eq '/') {
                    $buf = [Text.Encoding]::UTF8.GetBytes($Shared.Json)
                    $ctx.Response.StatusCode = 200
                    $ctx.Response.ContentType = 'application/json; charset=utf-8'
                    $ctx.Response.ContentLength64 = $buf.Length
                    $ctx.Response.OutputStream.Write($buf, 0, $buf.Length)
                } else {
                    $ctx.Response.StatusCode = 404
                }
                $ctx.Response.OutputStream.Close()
            } catch {}
        }
    })
    [void]$httpPS.BeginInvoke()
    Write-Log "HTTP status listener started on http://+:$HttpPort/status"
} catch {
    Write-Log "HTTP listener could not start (continuing with file-only state): $_"
}

function Write-State($gaming, $vramBlocked, $reason, $vram) {
    $nowUnix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $obj = [ordered]@{
        gaming            = [bool]$gaming
        vram_blocked      = [bool]$vramBlocked
        reason            = [string]$reason
        vram_free_mib     = if ($vram) { [int]$vram.FreeMiB } else { $null }
        vram_used_mib     = if ($vram) { [int]$vram.UsedMiB } else { $null }
        vram_total_mib    = if ($vram) { [int]$vram.TotalMiB } else { $null }
        vram_others_mib   = if ($vram) { [int]$vram.OthersMiB } else { $null }
        min_free_vram_mib = $MinFreeVram
        updated_at        = $nowUnix
    }
    $json = $obj | ConvertTo-Json -Compress
    $Shared.Json = $json
    try {
        $tmp = "$StateFile.tmp"
        [IO.File]::WriteAllText($tmp, $json + "`n", [Text.UTF8Encoding]::new($false))
        Move-Item -Force $tmp $StateFile
    } catch {}
}

Write-Log "game-watch-3080 started (poll=${PollSeconds}s, min_free_vram=${MinFreeVram} MiB, resume_delay=${ResumeDelayS}s)"
$roots = Get-GameRoots
Write-Log "game roots: $($roots -join '; ')"
$rootsAge       = Get-Date
$wasGaming      = $false
$stoppedByWatch = $false
$gameEndedAt    = $null

while ($true) {
    try {
        if (((Get-Date) - $rootsAge).TotalMinutes -ge 30) {
            $roots = Get-GameRoots
            $rootsAge = Get-Date
        }

        $game   = Find-RunningGame $roots
        $vram   = Get-VramInfo
        $gaming = $false
        $vramBlocked = $false
        $reason = 'idle'

        if ($game) {
            $gaming = $true
            $reason = "game: $game"
        } elseif ($vram -and $vram.OthersMiB -ge $OtherVramGame) {
            $vramBlocked = $true
            $reason = "non-strata GPU usage $($vram.OthersMiB) MiB"
        } elseif ($vram -and $vram.StrataMiB -eq 0 -and $vram.FreeMiB -lt $MinFreeVram) {
            $vramBlocked = $true
            $reason = "free VRAM $($vram.FreeMiB) MiB < $MinFreeVram MiB"
        }

        Write-State $gaming $vramBlocked $reason $vram

        if ($gaming) {
            $gameEndedAt = $null
            if (-not $wasGaming) {
                Write-Log "Gaming started ($reason) -> offloading Strata"
                if (Get-StrataLoaded) {
                    [void](Invoke-StrataUnload)
                    Start-Sleep -Seconds 2
                }
                if (Test-HomeStrataRunning) {
                    Stop-HomeStrataTask
                    $stoppedByWatch = $true
                }
                $wasGaming = $true
            } else {
                # Keep Strata stopped while gaming so even lightweight games (<1.5 GiB) never get woken on
                if (Test-HomeStrataRunning) {
                    Write-Log "Strata running during active game ($reason) -> unloading and stopping"
                    [void](Invoke-StrataUnload)
                    Stop-HomeStrataTask
                    $stoppedByWatch = $true
                }
            }
        } else {
            if ($wasGaming) {
                if ($null -eq $gameEndedAt) {
                    $gameEndedAt = Get-Date
                    Write-Log "Game exited; waiting ${ResumeDelayS}s before restarting $TaskName"
                } elseif (((Get-Date) - $gameEndedAt).TotalSeconds -ge $ResumeDelayS) {
                    $wasGaming = $false
                    $gameEndedAt = $null
                    if ($stoppedByWatch -and -not (Test-HomeStrataRunning)) {
                        Start-HomeStrataTask
                    }
                    $stoppedByWatch = $false
                }
            } elseif ($vramBlocked -and (Get-StrataLoaded)) {
                Write-Log "VRAM pressure ($reason) -> calling POST /unload"
                [void](Invoke-StrataUnload)
            }
        }
    } catch {
        Write-Log "Loop error: $_"
    }
    Start-Sleep -Seconds $PollSeconds
}
