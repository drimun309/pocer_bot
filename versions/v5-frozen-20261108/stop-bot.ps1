$ErrorActionPreference = 'Stop'
$processFile = Join-Path $PSScriptRoot '.runtime/process.json'
if (-not (Test-Path -LiteralPath $processFile)) { Write-Output 'No background bot recorded'; exit 0 }
$saved = Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
$botProcess = Get-Process -Id $saved.pid -ErrorAction SilentlyContinue
if (-not $botProcess) { Write-Output 'Bot is already stopped'; exit 0 }
if ($botProcess.ProcessName -ne 'node' -or $botProcess.StartTime.Ticks.ToString() -ne $saved.startedTicks) {
    throw 'The saved PID belongs to another process; nothing was stopped'
}
Stop-Process -Id $botProcess.Id
Write-Output 'Background bot stopped'
