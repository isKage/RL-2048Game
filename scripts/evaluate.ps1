# Evaluate trained checkpoints (e.g. --all --games 1000; --list).
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\evaluate.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "numba")
& $py (Join-Path $Root 'main/evaluate.py') @args
exit $LASTEXITCODE
