<#
.SYNOPSIS
  One-command runner for the GAME 2048 UI end-to-end tests and screenshots.

.DESCRIPTION
  Copies the Node harness scripts (GAME/tests/ui/*.mjs) into a temp working
  directory outside the repository, installs puppeteer-core there (never inside
  the repo), and runs the requested mode against a real headless Chrome.

.PARAMETER Mode
  e2e         -> full behavioral + a11y + reduced-motion + perf E2E (default)
  screenshots -> regenerate outputs/figures/ui/*.png (mock provider scenes)
  real        -> re-capture desktop-light/dark + auto-mode(+dark) with the real
  unified RL provider via main/play.py (requires outputs/checkpoints/reproduce/*.npz + deep-rl/*/final.pt)

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode screenshots
  powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode real
#>
param(
  [ValidateSet("e2e", "screenshots", "real")]
  [string]$Mode = "e2e"
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$root = (Resolve-Path (Join-Path $here "..\..\..")).Path
$work = Join-Path $env:TEMP "rl2048-ui-harness"
New-Item -ItemType Directory -Force -Path $work | Out-Null

Copy-Item (Join-Path $here "*.mjs") $work -Force

Push-Location $work
try {
  if (-not (Test-Path (Join-Path $work "node_modules\puppeteer-core"))) {
    Write-Host "[harness] installing puppeteer-core into $work (outside the repo)..."
    if (-not (Test-Path (Join-Path $work "package.json"))) { npm init -y 2>&1 | Out-Null }
    npm install puppeteer-core@24 --no-audit --no-fund 2>&1 | Select-Object -Last 2 | ForEach-Object { Write-Host "  $_" }
  }
  $env:GAME_ROOT = $root
  if (-not $env:GAME_PYTHON) { $env:GAME_PYTHON = "D:\ProgramData\miniconda3\envs\rl\python.exe" }
  if (-not $env:CHROME_PATH) { $env:CHROME_PATH = "C:\Program Files\Google\Chrome\Application\chrome.exe" }
  switch ($Mode) {
    "e2e"         { node e2e.mjs }
    "screenshots" { node capture-screenshots.mjs }
    "real"        { node capture-real-provider.mjs }
  }
  $code = $LASTEXITCODE
  if ($code -ne 0) { Write-Host "[harness] $Mode failed with exit code $code" -ForegroundColor Red; exit $code }
  Write-Host "[harness] $Mode completed successfully." -ForegroundColor Green
} finally {
  Pop-Location
}
