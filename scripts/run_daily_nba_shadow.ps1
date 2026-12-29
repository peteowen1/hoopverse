# Daily automated T-30m NBA v8.0 slate & shadow CLV snapshot runner
# Scheduled via Windows Task Scheduler (`hoopverse-nba-shadow-t30`) at 10:30 AM & 1:30 PM AEDT
# (~6:30 PM & 9:30 PM ET, right inside the NBA T-30m confirmed starting-5 window).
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
        & $pythonExe "$repoDir\scripts\publish_r2_basketball.py" --upcoming-only 2>&1 | Tee-Object -FilePath $logFile -Append
    } catch {
        Write-Warning "R2 upcoming basketball publish failed: $_"
    }
}
exit $ec
