# Chạy từ bất kỳ thư mục nào: powershell -ExecutionPolicy Bypass -File scripts/test_stage45.ps1
# Tham số -Integration cũng sẽ biên dịch V0 và kiểm tra toàn bộ các cặp benchmark hiện tại + các ca synthetic.
param([switch]$Integration)
$ErrorActionPreference = 'Stop'
$repoDir = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoDir
try {
    if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
        throw 'g++ is not in PATH. Use the MinGW compiler or the Linux commands in docs/guides/testing-stage45.md.'
    }
    & g++ -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude -Isrc tests/stage45_test.cpp src/v0_stage4_5.cpp -o stage45_test.exe
    if ($LASTEXITCODE -ne 0) { throw 'Stage 4-5 test compilation failed.' }
    & .\stage45_test.exe
    if ($LASTEXITCODE -ne 0) { throw 'Stage 4-5 tests failed.' }
    if ($Integration) {
        # Quy trình workflow notebook chung: biên dịch mới, hồi quy, synthetic và benchmark 5 lượt đo.
        & python scripts/midterm_workflow.py
        if ($LASTEXITCODE -ne 0) { throw 'Midterm integration workflow failed; inspect results/logs.' }
    }
} finally {
    Pop-Location
}
