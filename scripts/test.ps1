# Run the project test suite; --quick skips slower CLI tests.
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\test.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "numba", "matplotlib", "pypdfium2", "PIL")
& $py (Join-Path $Root 'main/test.py') @args
exit $LASTEXITCODE
