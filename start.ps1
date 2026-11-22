<#
.SYNOPSIS
    One-step launcher for the ClaimPreserve full Docker stack (FastAPI + Next.js).
.PARAMETER Gpu
    Enable NVIDIA CUDA GPU backend build & runtime override via docker-compose.gpu.yml.
.PARAMETER Detach
    Run containers in the background (-d).
#>
param(
    [switch]$Gpu,
    [switch]$Detach
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker CLI was not found on PATH. Install Docker Desktop and retry."
}

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker Desktop daemon is not running. Start Docker Desktop first, then re-run .\start.ps1." -ForegroundColor Yellow
    exit 1
}

$composeArgs = @('compose', '-f', 'docker-compose.yml')
if ($Gpu) {
    $composeArgs += @('-f', 'docker-compose.gpu.yml')
    Write-Host "Starting ClaimPreserve stack with NVIDIA CUDA GPU support..." -ForegroundColor Cyan
} else {
    Write-Host "Starting ClaimPreserve stack (CPU default)..." -ForegroundColor Cyan
}

$composeArgs += @('up', '--build')
if ($Detach) {
    $composeArgs += '-d'
}

Write-Host "Web UI:      http://localhost:3000" -ForegroundColor Green
Write-Host "API Docs:    http://localhost:8000/docs" -ForegroundColor Green
Write-Host "API Health:  http://localhost:8000/api/health" -ForegroundColor Green

& docker @composeArgs
exit $LASTEXITCODE
