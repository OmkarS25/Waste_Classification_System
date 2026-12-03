# Starts the FastAPI model service and the Next.js site in two windows.
# Usage:  .\run.ps1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$web = Join-Path $root "web"

Write-Host "Starting EcoLens API on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process -FilePath "python" `
  -ArgumentList "-m", "uvicorn", "api.main:app", "--reload", "--port", "8000" `
  -WorkingDirectory $root

Write-Host "Starting EcoLens web on http://localhost:3000 ..." -ForegroundColor Green
Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory $web

Write-Host ""
Write-Host "API docs:  http://127.0.0.1:8000/docs"
Write-Host "Website:   http://localhost:3000"
