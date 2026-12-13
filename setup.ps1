# One-shot environment setup for SENG 691 Group 3 - CAMEL (Phases 1 to 3), Windows.
# Same five steps as setup.sh; only the venv interpreter path differs.
# Requires: git, and uv (https://docs.astral.sh/uv/) on PATH.
# Windows PowerShell blocks local scripts by default; run this one with
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
# Every package version comes from constraints.txt, so a later clone installs
# the same environment the suites were verified on.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# $ErrorActionPreference does not stop on a failed native command, so check each one.
function Invoke-Step {
    param([string]$Label, [scriptblock]$Command)
    Write-Host $Label
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed (exit code $LASTEXITCODE): $Label" }
}

Invoke-Step "[1/5] Fetching CAMEL source (git submodule, pinned commit)..." { git submodule update --init --depth 1 camel }
Invoke-Step "[2/5] Ensuring Python 3.10 is available (CAMEL CI uses 3.10)..." { uv python install 3.10 }
Invoke-Step "[3/5] Creating virtual environment .venv ..." { uv venv --python 3.10 .venv }
Invoke-Step "[4/5] Installing CAMEL from source in editable mode (versions pinned by constraints.txt)..." { uv pip install --python .venv\Scripts\python.exe -e .\camel -c constraints.txt }
Invoke-Step "[5/5] Installing Gradio (Playground UI and test suites)..." { uv pip install --python .venv\Scripts\python.exe gradio==6.30.0 -c constraints.txt }

Write-Host ""
Write-Host "Done. Next steps (all offline, no API key needed):"
Write-Host "  .venv\Scripts\python.exe demo\check_env.py"
Write-Host "  .venv\Scripts\python.exe demo\playground.py --stub     # the app, on the offline stub model"
Write-Host "  .venv\Scripts\python.exe demo\test_phase3.py           # see README.md for the full test list"
Write-Host "For a real model: Copy-Item .env.example .env, then put your own key in .env"
