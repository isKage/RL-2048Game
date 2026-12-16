# Shared helper for scripts/*.ps1 (Windows PowerShell 5.1+ / PowerShell 7+).
#
# Activate your environment FIRST, then run a script:
#   conda activate rl
#   .\scripts\play.ps1 --port 8000
#
# This helper never activates or guesses a conda environment: it picks the
# Python found in the current PATH that can import the required modules.
# Override with:  $env:PYTHON = "C:\path\to\python.exe"

function Resolve-ProjectPython {
    param([string[]]$Modules = @("numpy"))

    $candidates = @()
    if ($env:PYTHON) {
        $candidates += $env:PYTHON
    } else {
        foreach ($name in @("python", "python3")) {
            $cmd = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($cmd -and $cmd.Source -and ($candidates -notcontains $cmd.Source)) {
                $candidates += $cmd.Source
            }
        }
    }

    $tried = @()
    foreach ($cand in $candidates) {
        & $cand -c "import sys" 2>$null
        if ($LASTEXITCODE -ne 0) {
            $tried += "  - $cand : cannot run Python"
            continue
        }
        $missing = @()
        foreach ($m in $Modules) {
            & $cand -c "import importlib,sys; importlib.import_module(sys.argv[1])" $m 2>$null
            if ($LASTEXITCODE -ne 0) { $missing += $m }
        }
        if ($missing.Count -eq 0) { return $cand }
        $tried += "  - $cand : missing modules: $($missing -join ' ')"
    }

    $req = if ($Modules.Count -gt 0) { $Modules -join " " } else { "none" }
    Write-Host "ERROR: no usable Python interpreter found (required modules: $req)." -ForegroundColor Red
    if ($tried.Count -gt 0) {
        Write-Host "Tried:" -ForegroundColor Yellow
        foreach ($line in $tried) { Write-Host $line }
    }
    Write-Host ""
    Write-Host "Activate your environment first, then rerun the command, e.g.:" -ForegroundColor Yellow
    Write-Host "    conda activate rl"
    Write-Host "    python main/play.py --port 8000"
    Write-Host "    .\scripts\play.ps1 --port 8000"
    Write-Host ""
    Write-Host "You can also point to an interpreter explicitly:  `$env:PYTHON = 'C:\path\to\python.exe'"
    exit 127
}