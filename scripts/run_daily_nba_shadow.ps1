# Daily automated Open / T-30m / T-18m NBA v9.6 slate, shadow CLV & live R2 refresh runner
# Scheduled via Windows Task Scheduler (`hoopverse-nba-shadow-t30`) at 10:25, 10:42, 13:25, 13:42, 18:30, 22:45 AEDT
# (first-party ESPN + stats.nba.com + official NBA injury PDF sync, covering Betfair Open & T-30m/T-18m windows).
# Note: keep ErrorActionPreference = Continue so PowerShell 5.1 never terminates on native stderr warnings;
# check $LASTEXITCODE explicitly after each Python invocation.
$ErrorActionPreference = "Continue"

$repoDir = Split-Path -Parent $PSScriptRoot
$logDir = "C:\dev\local_odds_cache\nba\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$logFile = Join-Path $logDir "shadow_$stamp.log"

$env:PYTHONPATH = "$repoDir\src"
$env:PYTHONUNBUFFERED = "1"
if ($env:PATH -notlike "*C:\Program Files\nodejs*") {
    $env:PATH = "C:\Program Files\nodejs;$env:PATH"
}
$pythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pythonExe) { $pythonExe = "C:\Python313\python.exe" }

& $pythonExe "$repoDir\scripts\export_upcoming_nba.py" --sync --mode confirmed *>&1 | Out-File -FilePath $logFile -Encoding utf8
$ec = $LASTEXITCODE

if ($ec -eq 0) {
    "=== R2 PUBLISH START $(Get-Date -Format 's') ===" | Out-File -FilePath $logFile -Append -Encoding utf8
    & $pythonExe "$repoDir\scripts\publish_r2_basketball.py" --upcoming-only --refresh-futures *>&1 | Out-File -FilePath $logFile -Append -Encoding utf8
    $r2ec = $LASTEXITCODE
    "=== R2 PUBLISH EXIT=$r2ec $(Get-Date -Format 's') ===" | Out-File -FilePath $logFile -Append -Encoding utf8
}
exit $ec
