param([string]$SolverArchive = (Join-Path $env:USERPROFILE 'Downloads\TexasSolver-v0.2.0-Windows.zip'))
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $nodeVersion = [version](& node -p 'process.versions.node')
    if ($LASTEXITCODE -ne 0 -or $nodeVersion -lt [version]'22.22.2') {
        throw 'Node.js 22.22.2 or newer is required for the arena and native TypeScript loader audit'
    }
    $toolsRoot = Join-Path $PSScriptRoot '.tools'
    New-Item -ItemType Directory -Path $toolsRoot -Force | Out-Null
    $uvRoot = Join-Path $toolsRoot 'uv'
    $uvExe = Join-Path $uvRoot 'uv.exe'
    if (-not (Test-Path -LiteralPath $uvExe)) {
        New-Item -ItemType Directory -Path $uvRoot -Force | Out-Null
        $uvZip = Join-Path $uvRoot 'uv.zip'
        Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvZip
        if ((Get-FileHash -LiteralPath $uvZip -Algorithm SHA256).Hash -ne '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021') {
            throw 'uv archive checksum mismatch'
        }
        Expand-Archive -LiteralPath $uvZip -DestinationPath $uvRoot -Force
    }
    $solverRoot = Join-Path $toolsRoot 'texassolver'
    $solverExe = Join-Path $solverRoot 'console_solver.exe'
    if (-not (Test-Path -LiteralPath $solverExe)) {
        if (-not (Test-Path -LiteralPath $SolverArchive)) {
            $SolverArchive = Join-Path $toolsRoot 'TexasSolver-v0.2.0-Windows.zip'
            Invoke-WebRequest -Uri 'https://github.com/bupticybee/TexasSolver/releases/download/v0.2.0/TexasSolver-v0.2.0-Windows.zip' -OutFile $SolverArchive
        }
        if ((Get-FileHash -LiteralPath $SolverArchive -Algorithm SHA256).Hash -ne '0A9122FA0CD9384E6C1CBE0492E8A3B8AC7809890C649E1A53F77A59D6D50A7C') {
            throw 'TexasSolver archive checksum mismatch'
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        New-Item -ItemType Directory -Path $solverRoot -Force | Out-Null
        $archive = [IO.Compression.ZipFile]::OpenRead($SolverArchive)
        try {
            foreach ($entry in $archive.Entries) {
                if ($entry.FullName -notmatch '^TexasSolver-v0\.2\.0-Windows/(console_solver\.exe|[^/]+\.dll|resources/compairer/card5_dic_sorted\.txt)$') { continue }
                $relativePath = $entry.FullName.Substring('TexasSolver-v0.2.0-Windows/'.Length)
                $destination = [IO.Path]::GetFullPath((Join-Path $solverRoot $relativePath))
                if (-not $destination.StartsWith($solverRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
                    throw 'Archive path escapes solver directory'
                }
                New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($destination)) -Force | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destination, $true)
            }
        } finally { $archive.Dispose() }
    }
    if ((Get-FileHash -LiteralPath $solverExe -Algorithm SHA256).Hash -ne '8B74CD6F687387A9EA6C567591642CFE0BFCA88360A1748FF7C7DB769D0C5C1A') {
        throw 'TexasSolver executable checksum mismatch'
    }
    $reference = Join-Path $PSScriptRoot '.reference\room'
    $roomCommit = '1189a3f58af5efa97df68463ad0839231cc88a08'
    if (-not (Test-Path -LiteralPath (Join-Path $reference 'src\poker.js'))) {
        $env:GIT_TERMINAL_PROMPT = '0'
        git clone --depth 1 'https://github.com/soadiv/room.git' $reference
        if ($LASTEXITCODE -ne 0) { throw 'Room clone failed' }
        git -c "safe.directory=$reference" -C $reference fetch --depth 1 origin $roomCommit
        if ($LASTEXITCODE -ne 0) { throw 'Room revision fetch failed' }
        git -c "safe.directory=$reference" -C $reference checkout --detach $roomCommit
        if ($LASTEXITCODE -ne 0) { throw 'Room revision checkout failed' }
    }
    $actualCommit = git -c "safe.directory=$reference" -C $reference rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $roomCommit) { throw 'Unexpected room revision' }
    $blueprint = Join-Path $PSScriptRoot '.reference\gto-blueprint'
    $blueprintCommit = 'e4b8791dc1bbbfcf4c92fff79a83821ee0194fc3'
    if (-not (Test-Path -LiteralPath (Join-Path $blueprint 'blueprint\web\policy.gpobp.gz'))) {
        git clone --depth 1 --filter=blob:none --sparse 'https://github.com/hellomate2/gto-poker-overlay.git' $blueprint
        if ($LASTEXITCODE -ne 0) { throw 'Blueprint source clone failed' }
        git -c "safe.directory=$blueprint" -C $blueprint fetch --depth 1 origin $blueprintCommit
        if ($LASTEXITCODE -ne 0) { throw 'Blueprint revision fetch failed' }
        git -c "safe.directory=$blueprint" -C $blueprint checkout --detach $blueprintCommit
        if ($LASTEXITCODE -ne 0) { throw 'Blueprint revision checkout failed' }
        git -c "safe.directory=$blueprint" -C $blueprint sparse-checkout set src/core/blueprint blueprint/web
        if ($LASTEXITCODE -ne 0) { throw 'Blueprint assets checkout failed' }
    }
    $actualBlueprint = git -c "safe.directory=$blueprint" -C $blueprint rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $actualBlueprint -ne $blueprintCommit) { throw 'Unexpected blueprint revision' }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsRoot 'python'
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.cache\uv'
    & $uvExe python install 3.11.18 --no-bin --no-registry
    if ($LASTEXITCODE -ne 0) { throw 'Project Python installation failed' }
    & $uvExe sync --locked --python 3.11.18
    if ($LASTEXITCODE -ne 0) { throw 'Dependency synchronization failed' }
    & '.\.venv\Scripts\python.exe' preflop.py import
    if ($LASTEXITCODE -ne 0) { throw 'Preflop import/audit failed' }
    & '.\.venv\Scripts\python.exe' tools/export-hu-ranges.py
    if ($LASTEXITCODE -ne 0) { throw 'HU range book export failed' }
    & '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'GTO checks failed' }
    node --test tests/preflop-policy.test.mjs
    if ($LASTEXITCODE -ne 0) { throw 'Preflop room adapter checks failed' }
    Write-Output 'GTO environment ready. See README.md for solve, export, train, and query commands.'
} finally { Pop-Location }
