$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot '.runtime'
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$processFile = Join-Path $runtime 'process.json'
if (Test-Path -LiteralPath $processFile) {
    $saved = Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
    $existing = Get-Process -Id $saved.pid -ErrorAction SilentlyContinue
    if ($existing -and $existing.ProcessName -eq 'node' -and $existing.StartTime.Ticks.ToString() -eq $saved.startedTicks) {
        Write-Output "Bot is already running, PID $($saved.pid)"
        exit 0
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.env'))) { throw 'Save BOT_URL and BOT_TOKEN in .env first' }
$nodeExe = (Get-Command node -ErrorAction Stop).Source
$botProcess = Start-Process -FilePath $nodeExe -ArgumentList @('--env-file-if-exists=.env','live-bot.mjs') `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $runtime 'stdout.log') -RedirectStandardError (Join-Path $runtime 'stderr.log')
@{ pid = $botProcess.Id; startedTicks = $botProcess.StartTime.Ticks.ToString() } | ConvertTo-Json | Set-Content -LiteralPath $processFile -Encoding utf8
Write-Output "Experimental GTO bot started, PID $($botProcess.Id). Status: .runtime/status.json"
