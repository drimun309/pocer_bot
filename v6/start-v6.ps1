param([switch]$Trial, [ValidateSet('02','03')][string]$Table)
$ErrorActionPreference = 'Stop'
if ($Trial) {
    $taskTrialFile = if ($Table) { Join-Path $PSScriptRoot ".runtime/table-$Table-trial.json" } else { Join-Path $PSScriptRoot '.runtime/active-trial.json' }
    if (-not (Test-Path -LiteralPath $taskTrialFile)) { throw 'The explicit trial record for this table is missing.' }
    $env:BOT_V6_TRIAL = $taskTrialFile
} else {
$taskRelease = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'models/v6-release.json') -Raw | ConvertFrom-Json
if (-not $taskRelease.private_lab_trial_ready) { throw 'V6 has not passed the strength gate. V5 continues playing separately.' }
    Remove-Item Env:BOT_V6_TRIAL -ErrorAction SilentlyContinue
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.env'))) { throw 'A separate V6 bot token is required in this directory; the V5 token is not copied.' }
$env:BOT_POLICY = 'v6'
# Force Node to load this bot's token/URL from its own .env, never an inherited V5 token.
Remove-Item Env:BOT_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:BOT_URL -ErrorAction SilentlyContinue
& (Join-Path $PSScriptRoot 'start-bot.ps1')
