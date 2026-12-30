# Daily automated T-30m / T-18m NBA v9.0 slate, shadow CLV & live R2 refresh runner
# Scheduled via Windows Task Scheduler (`hoopverse-nba-shadow-t30`) at 10:25, 10:42, 13:25, 13:42 AEDT
# (right inside the NBA T-30m / T-18m confirmed starting-5 + official.nba.com referee window).
$ErrorActionPreference = "Stop"

$repoDir = "C:\dev\hoopverse"
$logDir = "C:\dev\local_odds_cache\nba\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$logFile = Join-Path $logDir "shadow_$stamp.log"

$env:PYTHONPATH = "$repoDir\src"
$pythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pythonExe) { $pythonExe = "C:\Python313\python.exe" }

& $pythonExe "$repoDir\scripts\export_upcoming_nba.py" --sync --mode confirmed 2>&1 | Tee-Object -FilePath $logFile
$ec = $LASTEXITCODE
if ($ec -eq 0) {
    try {
        & $pythonExe "$repoDir\scripts\publish_r2_basketball.py" --upcoming-only --refresh-futures 2>&1 | Tee-Object -FilePath $logFile -Append
    } catch {
        Write-Warning "R2 upcoming basketball publish failed: $_"
    }
}
exit $ec
