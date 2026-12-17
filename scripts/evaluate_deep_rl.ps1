# Evaluate the two Deep RL final checkpoints / generate their standalone
# reports and learning-curve figures (does not re-train anything).
#
# Activate the environment first, then run:
#   conda activate rl
#   .\scripts\evaluate_deep_rl.ps1 --all
#   .\scripts\evaluate_deep_rl.ps1 --method fc_cnn_double_dqn
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "matplotlib", "torch")
& $py -m main.evaluate_deep_rl @args
exit $LASTEXITCODE
