# Builds a standalone folder for a Hugging Face Docker Space.
#
# Usage:
#   .\deploy\hf-space\prepare.ps1
#   cd deploy\hf-space\space
#   huggingface-cli upload <username>/ecolens-api . --repo-type space
#
# The generated `space/` folder is git-ignored and is not part of the main repo.

param(
  [string]$Destination = (Join-Path $PSScriptRoot "space")
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

if (Test-Path $Destination) {
  Remove-Item -Recurse -Force $Destination
}
New-Item -ItemType Directory -Path $Destination | Out-Null

$apiDest = Join-Path $Destination "api"
New-Item -ItemType Directory -Path $apiDest | Out-Null

$apiFiles = @(
  "__init__.py",
  "main.py",
  "model_service.py",
  "waste_data.py",
  "requirements.txt",
  "README.md"
)

foreach ($file in $apiFiles) {
  Copy-Item (Join-Path $repoRoot "api\$file") $apiDest
}

Copy-Item (Join-Path $repoRoot "final_model.h5") $Destination
Copy-Item (Join-Path $repoRoot "visualization") $Destination -Recurse
Copy-Item (Join-Path $PSScriptRoot "Dockerfile") $Destination
Copy-Item (Join-Path $PSScriptRoot "README.md") $Destination

@"
__pycache__/
*.pyc
api/data/
"@ | Set-Content -Path (Join-Path $Destination ".gitignore")

Write-Host ""
Write-Host "Prepared Hugging Face Space at:" -ForegroundColor Green
Write-Host "  $Destination"
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. huggingface-cli login"
Write-Host "  2. huggingface-cli repo create ecolens-api --type space --space_sdk docker"
Write-Host "  3. cd `"$Destination`""
Write-Host "  4. huggingface-cli upload <username>/ecolens-api . --repo-type space"
Write-Host ""
Write-Host "Then set ALLOWED_ORIGINS in the Space settings to your Vercel URL."
