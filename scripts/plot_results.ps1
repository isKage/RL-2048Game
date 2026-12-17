# Regenerate the learning-curve figures from outputs/logs/reproduce/training/summary.json.
# Activate your environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\plot_results.ps1 --port 8000
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "matplotlib")
& $py (Join-Path $Root 'tests/report/plot_results.py') @args
exit $LASTEXITCODE
