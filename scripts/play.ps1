# Start the 2048 glassmorphism web UI with the trained RL models wired in.
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\play.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy")
& $py (Join-Path $Root 'main/play.py') @args
exit $LASTEXITCODE
