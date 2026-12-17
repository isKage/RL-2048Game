# Start the existing 2048 web UI with the Deep RL (FC-CNN) checkpoints wired in.
# Extra dependencies (torch, optional PyYAML) are needed for auto mode:
#   pip install -r requirements.txt -r requirements-deep-rl.txt
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\play_deep_rl.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("torch", "numpy")
& $py (Join-Path $Root 'main/play_deep_rl.py') @args
exit $LASTEXITCODE
