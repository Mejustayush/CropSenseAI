<#
.SYNOPSIS
    Start CropSense AI locally: FastAPI backend + Vite frontend.

.DESCRIPTION
    Runs both in one window and shuts both down on Ctrl+C. Nothing is deployed.

    The frontend talks to the backend through Vite's dev proxy, so requests are
    same-origin and CORS never enters the picture during development.

.EXAMPLE
    .\dev.ps1
    .\dev.ps1 -SkipInstall     # skip dependency checks, start faster
#>
param(
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

Write-Host ''
Write-Host 'CropSense AI - local development' -ForegroundColor Cyan
Write-Host ('-' * 60)

# ── Preconditions ────────────────────────────────────────────────────────────
if (-not (Test-Path "$root\backend\models\rabi_gse_v1\manifest.json")) {
    Write-Host 'No model bundle found. Building the placeholder...' -ForegroundColor Yellow
    Push-Location "$root\backend"
    python tools/make_placeholder_bundle.py
    Pop-Location
}

if (-not (Test-Path "$root\backend\.env")) {
    Write-Host 'No backend\.env - copying from .env.example (offline mode).' -ForegroundColor Yellow
    Copy-Item "$root\backend\.env.example" "$root\backend\.env"
}

if (-not $SkipInstall) {
    if (-not (Test-Path "$root\frontend\node_modules")) {
        Write-Host 'Installing frontend dependencies...' -ForegroundColor Yellow
        Push-Location "$root\frontend"; npm install --no-audit --no-fund; Pop-Location
    }
}

# ── Start both ───────────────────────────────────────────────────────────────
Write-Host ''
Write-Host '  backend   http://localhost:8000/docs' -ForegroundColor Green
Write-Host '  frontend  http://localhost:5173' -ForegroundColor Green
Write-Host ''
Write-Host '  Ctrl+C stops both.' -ForegroundColor DarkGray
Write-Host ('-' * 60)
Write-Host ''

$backend = Start-Process -PassThru -NoNewWindow -WorkingDirectory "$root\backend" `
    -FilePath 'python' -ArgumentList '-m', 'uvicorn', 'app.main:app', '--reload', '--port', '8000'

try {
    Push-Location "$root\frontend"
    npm run dev
}
finally {
    Pop-Location
    if ($backend -and -not $backend.HasExited) {
        Write-Host ''
        Write-Host 'Stopping backend...' -ForegroundColor DarkGray
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
