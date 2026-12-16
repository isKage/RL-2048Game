# Run / resume the full 30-run x 3-algorithm experiment and aggregate logs.
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\reproduce.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "numba")
& $py (Join-Path $Root 'main/reproduce.py') @args
exit $LASTEXITCODE
