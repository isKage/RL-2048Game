# Build the five-method comparison (2014 Q-learning / TD-state / TD-afterstate
# read-only from the completed reproduction + the two new Deep RL methods):
# merged learning-curve figures, comparison table and full report.
# The 2014 methods are NEVER re-trained here; their data is read only.
#
# Activate the environment first, then run:
#   conda activate rl
#   .\scripts\compare_deep_rl.ps1 --include-existing-2014
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "matplotlib")
& $py -m main.compare_deep_rl @args
exit $LASTEXITCODE
