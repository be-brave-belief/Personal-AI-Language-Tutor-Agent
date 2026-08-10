[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$ruff = Join-Path $projectRoot ".venv\Scripts\ruff.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment is missing. Run .\scripts\bootstrap.ps1 first."
}
if (-not (Test-Path -LiteralPath $ruff)) {
    throw "Ruff is missing from the project virtual environment. Run uv sync --all-groups."
}

function Invoke-Checked([string]$FilePath, [string[]]$Arguments) {
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $FilePath $($Arguments -join ' ')"
    }
}

Write-Host "Running Ruff..." -ForegroundColor Cyan
Invoke-Checked $ruff @("check", "src", "tests")

Write-Host "Running tests..." -ForegroundColor Cyan
Invoke-Checked $python @("-m", "pytest", "-q")

Write-Host "Compiling source..." -ForegroundColor Cyan
Invoke-Checked $python @("-m", "compileall", "-q", "src")

Write-Host "Verification complete." -ForegroundColor Green
