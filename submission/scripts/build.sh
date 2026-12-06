#!/usr/bin/env bash
# File: scripts/build.sh
# Tác giả: Nhóm 17 TriCore
# Mục đích: Biên dịch mã nguồn thành file thực thi 'stitch'

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "${ROOT_DIR}"

echo "====================================================="
echo " TriCore Panorama Stitching - Build Script"
echo "====================================================="

# Đảm bảo các thư viện header của stb đã sẵn sàng
if [ ! -f "include/stb_image.h" ] || [ ! -f "include/stb_image_write.h" ]; then
    echo "[Build] stb headers missing. Downloading..."
    bash scripts/fetch_stb.sh
fi

# Kiểm tra trình biên dịch nvcc trong hệ thống
if ! command -v nvcc &> /dev/null; then
    echo "[Error] 'nvcc' not found in PATH."
    echo "Please ensure CUDA Toolkit is installed and in your environment PATH."
    exit 1
fi

echo "[Compiler Info]"
nvcc --version
echo "-----------------------------------------------------"

echo "[Build] Compiling C++ and CUDA sources..."

SRCS=(
    "src/main.cu"
    "src/stb_impl.cpp"
    "src/verify_dump.cpp"
    "src/v0_sequential.cpp"
    "src/v0_stage1_3.cpp"
    "src/v0_stage4_5.cpp"
    "src/v0_stage6.cpp"
    "src/eval_homography.cpp"
    "src/v1_pipeline.cu"
    "src/v2_pipeline.cu"
    "src/v3_pipeline.cu"
)

NVCC_FLAGS=(
    "-O3"
    "-std=c++17"
    "-Iinclude"
    "-Isrc"
    "--fmad=false"
    "-Wno-deprecated-gpu-targets"
    "-DTRICORE_CUDA_AVAILABLE=1"
)

nvcc "${NVCC_FLAGS[@]}" "${SRCS[@]}" -o stitch

echo "====================================================="
echo " Build successful! Executable created at: ./stitch"
echo "====================================================="
