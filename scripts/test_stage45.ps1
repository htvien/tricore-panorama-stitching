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
        & g++ -std=c++17 -O2 -Iinclude -Isrc tests/stage45_pipeline_test.cpp src/v0_sequential.cpp src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp src/eval_homography.cpp -o stage45_pipeline_test.exe
        if ($LASTEXITCODE -ne 0) { throw 'Pipeline test compilation failed.' }
        & .\stage45_pipeline_test.exe
        if ($LASTEXITCODE -ne 0) { throw 'Pipeline regression test failed.' }
        & g++ -std=c++17 -O2 -Iinclude -Isrc -x c++ src/main.cu src/stb_impl.cpp src/v0_sequential.cpp src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp src/eval_homography.cpp -o stitch.exe
        if ($LASTEXITCODE -ne 0) { throw 'V0 compilation failed.' }
        New-Item -ItemType Directory -Force results/stitched | Out-Null
        foreach ($site in @('outdoor', 'challenge')) {
            foreach ($width in @(1280, 1920)) {
                & .\stitch.exe "data/benchmark/${site}_left_${width}.jpg" "data/benchmark/${site}_right_${width}.jpg" "results/stitched/${site}_v0_${width}.png" --version 0 --runs 1
                if ($LASTEXITCODE -ne 0) { throw "Pipeline failed: $site at $width pixels." }
            }
        }
        foreach ($name in @('translation', 'projective')) {
            & .\stitch.exe --eval-synthetic data/benchmark/outdoor_left_1280.jpg "tests/data/H_${name}.txt"
            if ($LASTEXITCODE -ne 0) { throw "Synthetic estimation failed: $name." }
        }
    }
} finally {
    Pop-Location
}
