Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
# Fetch play-by-play CSVs for the 60 games in docs\real_games_manifest.csv (stage 3d-0, item 2b).
# Source 1 only: sealneaward/nba-movement-data, pinned commit 5c9ee6e. See scripts\fetch_pbp.md.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\fetch_pbp.ps1
# Do NOT run the nba_api fallback until this script's result has been reported.

$ErrorActionPreference = 'Stop'

$manifest = 'docs\real_games_manifest.csv'
if (-not (Test-Path -LiteralPath $manifest)) {
    Write-Host "ERROR: $manifest not found in $((Get-Location).Path)." -ForegroundColor Red
    Write-Host "This script must live in <smartcoach-model>\scripts\. Stopping, nothing downloaded." -ForegroundColor Red
    exit 1
}

# Windows PowerShell 5.1 defaults to TLS 1.0, which GitHub refuses.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$dst     = 'data\external\pbp\sealneaward_5c9ee6e'
$base    = 'https://raw.githubusercontent.com/sealneaward/nba-movement-data/5c9ee6e1387e052c19ab2d22e12120c2210cbe54/data/events'
$missing = Join-Path $dst '_missing.txt'
$hashOut = Join-Path $dst '_sha256.csv'
$hashTmp = Join-Path $dst '_sha256.csv.tmp'

New-Item -ItemType Directory -Force -Path $dst | Out-Null
# Start a fresh missing list so reruns do not accumulate old lines.
if (Test-Path -LiteralPath $missing) { Remove-Item -LiteralPath $missing -Force }

$games = @(Import-Csv -LiteralPath $manifest -Encoding UTF8 | ForEach-Object {
    [IO.Path]::GetFileNameWithoutExtension($_.json_file)
})
Write-Host "Games in manifest: $($games.Count)"

$nOk = 0
$nMissing = 0
foreach ($g in $games) {
    $out = Join-Path $dst "$g.csv"
    try {
        Invoke-WebRequest -Uri "$base/$g.csv" -OutFile $out -UseBasicParsing -ErrorAction Stop
        $nOk++
        Write-Host "ok      $g"
    }
    catch {
        $msg = $_.Exception.Message -replace '[\r\n]+', ' '
        if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Force }
        Add-Content -LiteralPath $missing -Value "$g $msg" -Encoding UTF8
        $nMissing++
        Write-Host "MISSING $g  ($msg)" -ForegroundColor Yellow
    }
    Start-Sleep -Milliseconds 300
}

# Hash only the game files: skip _sha256.csv, _missing.txt and the temp file.
$files = @(Get-ChildItem -LiteralPath $dst -File -Filter '*.csv' | Where-Object Name -notlike '_*' | Sort-Object Name)
$files | ForEach-Object {
    $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
    [pscustomobject]@{ file = $_.Name; bytes = $_.Length; sha256 = $h.Hash }
} | Export-Csv -LiteralPath $hashTmp -NoTypeInformation -Encoding UTF8
Move-Item -LiteralPath $hashTmp -Destination $hashOut -Force

Write-Host ''
Write-Host '===== RESULT ====='
Write-Host "Files downloaded : $nOk / $($games.Count)"
Write-Host "Files hashed     : $($files.Count)   (game CSVs in $dst)"
Write-Host "Games missing    : $nMissing"
if ($nMissing -gt 0) {
    Write-Host "Missing list     : $((Resolve-Path -LiteralPath $missing).Path)"
} else {
    Write-Host "Missing list     : none (no _missing.txt written)"
}
Write-Host "SHA256 list      : $((Resolve-Path -LiteralPath $hashOut).Path)"
