# Formal Deep RL training (FC-CNN+TD-afterstate / FC-CNN+Double DQN).
#
# One formal run x 500,000 training games per method, fixed configs under
# configs/deep_rl/.  Never re-trains a completed method and never starts a new
# run over existing checkpoints: an unfinished run is only continued with
# --resume (same seed, counters, optimizer, RNG and buffer).
#
# Activate the environment first, then run, e.g.:
#   conda activate rl
#   .\scripts\train_deep_rl.ps1 all
#   .\scripts\train_deep_rl.ps1 fc_cnn_td_afterstate
#   .\scripts\train_deep_rl.ps1 fc_cnn_double_dqn --resume
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_common.ps1')
$py = Resolve-ProjectPython -Modules @("numpy", "torch", "numba")

$Method = "all"
$Rest = @($args)
if ($Rest.Count -gt 0 -and -not $Rest[0].StartsWith("-")) {
    $Method = $Rest[0]
    if ($Rest.Count -gt 1) { $Rest = $Rest[1..($Rest.Count - 1)] } else { $Rest = @() }
}
if (@("all", "fc_cnn_td_afterstate", "fc_cnn_double_dqn") -notcontains $Method) {
    Write-Host "usage: .\scripts\train_deep_rl.ps1 [all|fc_cnn_td_afterstate|fc_cnn_double_dqn] [--resume] [--quiet]" -ForegroundColor Red
    exit 2
}
& $py -m main.train_deep_rl --method $Method @Rest
exit $LASTEXITCODE
