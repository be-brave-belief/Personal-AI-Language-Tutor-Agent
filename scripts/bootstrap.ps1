[CmdletBinding()]
param(
    [string]$Model = "qwen3:4b",
    [string]$EmbeddingModel = "nomic-embed-text",
    [string]$VisionModel = "qwen2.5vl:3b",
    [switch]$InstallVisionModel
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item -LiteralPath ".env.example" -Destination ".env"
    Write-Host "Created .env. Add Feishu credentials before real bot integration." -ForegroundColor Yellow
}

uv sync --all-groups

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "Ollama was not found in PATH. Install Ollama, then run this script again."
}

try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3 | Out-Null
} catch {
    Write-Host "Starting local Ollama service..." -ForegroundColor Yellow
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

function Install-OllamaModel([string]$Name) {
    Write-Host "Ensuring Ollama model '$Name' is installed..." -ForegroundColor Cyan
    & ollama pull $Name
    if ($LASTEXITCODE -ne 0) {
        throw "Ollama could not download model '$Name'. Check your network connection, then retry: ollama pull $Name"
    }
}

Install-OllamaModel $Model
Install-OllamaModel $EmbeddingModel
if ($InstallVisionModel) {
    Install-OllamaModel $VisionModel
} else {
    Write-Host "Image OCR is optional. Install its local vision model when needed: ollama pull $VisionModel" -ForegroundColor Yellow
}
Write-Host "Bootstrap complete. Run .\scripts\run.ps1 to start the API." -ForegroundColor Green