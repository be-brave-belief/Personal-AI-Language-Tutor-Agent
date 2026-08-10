[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if (-not (Test-Path -LiteralPath ".env")) {
    throw ".env does not exist. Copy .env.example to .env and configure it first."
}

$arguments = @(
    "run",
    "uvicorn",
    "tutor_agent.main:app",
    "--host",
    "127.0.0.1",
    "--port",
    $Port
)
if ($Reload) {
    $arguments += "--reload"
    Write-Host "Development reload mode enabled." -ForegroundColor Yellow
}
uv @arguments
