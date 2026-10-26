#!/usr/bin/env bash
# File: scripts/build.sh
# Tác giả: Nhóm 17 TriCore (Cao Quốc Tuấn, Nguyễn Kim Quốc, Huỳnh Trọng Viên)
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
    bash src/scripts/fetch_stb.sh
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
    "src/v0_sequential.cpp"
    "src/v0_stage1_3.cpp"
    "src/v0_stage4_5.cpp"
    "src/v0_stage6.cpp"
    "src/eval_homography.cpp"
)

NVCC_FLAGS=(
    "-O2"
    "-std=c++17"
    "-Iinclude"
    "-Isrc"
    "-Wno-deprecated-gpu-targets"
)

nvcc "${NVCC_FLAGS[@]}" "${SRCS[@]}" -o stitch

echo "====================================================="
echo " Build successful! Executable created at: ./stitch"
echo "====================================================="
