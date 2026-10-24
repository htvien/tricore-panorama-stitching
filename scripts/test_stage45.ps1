# Run from any directory: powershell -ExecutionPolicy Bypass -File scripts/test_stage45.ps1
# -Integration also builds V0 and checks all current benchmark pairs + synthetic cases.
param([switch]$Integration)
$ErrorActionPreference = 'Stop'
$repoDir = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoDir
try {
    if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
        throw 'g++ is not in PATH. Use the MinGW compiler or the Linux commands in docs/testing-stage45.md.'
    }
    & g++ -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude -Isrc tests/stage45_test.cpp src/v0_stage4_5.cpp -o stage45_test.exe
    if ($LASTEXITCODE -ne 0) { throw 'Stage 4-5 test compilation failed.' }
    & .\stage45_test.exe
    if ($LASTEXITCODE -ne 0) { throw 'Stage 4-5 tests failed.' }
    if ($Integration) {
        # Shared notebook workflow: fresh build, regression, synthetic and 5-run benchmark.
        & python scripts/midterm_workflow.py
        if ($LASTEXITCODE -ne 0) { throw 'Midterm integration workflow failed; inspect results/logs.' }
    }
} finally {
    Pop-Location
}
