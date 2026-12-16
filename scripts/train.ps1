# Train one 2048 n-tuple TD run (see main/train.py --help).
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\train.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "numba")
& $py (Join-Path $Root 'main/train.py') @args
exit $LASTEXITCODE
