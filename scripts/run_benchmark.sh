#!/usr/bin/env bash
# File: scripts/run_benchmark.sh
# Tác giả: Nhóm 17 TriCore (Cao Quốc Tuấn, Nguyễn Kim Quốc, Huỳnh Trọng Viên)
# Mục đích: Tập lệnh tự động chạy benchmark qua các bối cảnh và độ phân giải, thu thập số liệu vào results/timing_v0.csv

set -eo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <dataset_dir> [output_csv]"
    echo "Example: $0 data/benchmark results/timing_v0.csv"
    exit 1
fi

DATASET_DIR="$1"
OUTPUT_CSV="${2:-results/timing_v0.csv}"
BIN="./stitch"

if [ ! -x "$BIN" ]; then
    echo "[Error] '$BIN' not found or not executable. Please run scripts/build.sh first."
    exit 1
fi

mkdir -p "$(dirname "$OUTPUT_CSV")"
mkdir -p results/stitched

echo "[Benchmark] Initializing benchmark run for V0 (Sequential CPU)..."
echo "version,width,height,stage1_ms,stage2_ms,stage3_ms,stage4_ms,stage5_ms,stage6_ms,transfer_ms,total_ms" > "$OUTPUT_CSV"

# The current repository has valid benchmark inputs at 1280 and 1920 only.
# Enable 3840 explicitly after adding native-resolution captures:
# INCLUDE_LARGE=1 bash scripts/run_benchmark.sh ...
RESOLUTIONS=(1280 1920)
if [ "${INCLUDE_LARGE:-0}" = "1" ]; then
    RESOLUTIONS+=(3840)
fi

# Tự động tìm kiếm các tập ảnh từ thư mục dữ liệu
# Quy ước tên tệp: <địa_điểm>_left_<độ_rộng>.jpg hoặc .png
shopt -s nullglob
LEFT_FILES=("$DATASET_DIR"/*_left_*.jpg "$DATASET_DIR"/*_left_*.png)

if [ ${#LEFT_FILES[@]} -eq 0 ]; then
    echo "[Warning] No images matching '*_left_*.jpg' or '*_left_*.png' found in $DATASET_DIR."
    echo "[Info] Looking for any left/right image pairs..."
fi

# Trích xuất danh sách tên địa điểm duy nhất
for f in "${LEFT_FILES[@]}"; do
    filename=$(basename "$f")
    # Lấy phần tiền tố đứng trước '_left_'
    site="${filename%%_left_*}"
    if [[ ! " ${SITES[*]} " =~ " ${site} " ]]; then
        SITES+=("$site")
    fi
done

if [ ${#SITES[@]} -eq 0 ]; then
    # Danh sách địa điểm mặc định dự phòng nếu không tìm thấy mẫu tên khớp
    SITES=("site1" "site2" "site3")
fi

echo "[Benchmark] Found test sites: ${SITES[*]}"
echo "[Benchmark] Testing resolutions: ${RESOLUTIONS[*]}"

for site in "${SITES[@]}"; do
    for res in "${RESOLUTIONS[@]}"; do
        # Kiểm tra định dạng tệp ảnh .jpg hoặc .png
        left_img="${DATASET_DIR}/${site}_left_${res}.jpg"
        right_img="${DATASET_DIR}/${site}_right_${res}.jpg"
        if [ ! -f "$left_img" ]; then
            left_img="${DATASET_DIR}/${site}_left_${res}.png"
            right_img="${DATASET_DIR}/${site}_right_${res}.png"
        fi

        if [ -f "$left_img" ] && [ -f "$right_img" ]; then
            out_img="results/stitched/${site}_v0_${res}.jpg"
            echo "-----------------------------------------------------"
            echo "[Benchmarking] Site: $site | Resolution: ${res}px"
            echo "  Left  : $left_img"
            echo "  Right : $right_img"

            # Khởi chạy bộ ghép ảnh và thu thập kết quả đầu ra CSV
            # Bỏ tiền tố "CSV," ở đầu dòng để ghi nối tiếp trực tiếp vào file kết quả CSV
            $BIN "$left_img" "$right_img" "$out_img" --version 0 --runs 5 | while read -r line; do
                if [[ "$line" =~ ^CSV, ]]; then
                    # Cắt bỏ tiền tố "CSV,"
                    echo "${line#CSV,}" >> "$OUTPUT_CSV"
                else
                    echo "$line"
                fi
            done
        else
            echo "[Skip] Missing image pair for ${site} at ${res}px (${left_img})"
        fi
    done
done

echo "====================================================="
echo "[Benchmark Complete] Raw CSV data saved to: $OUTPUT_CSV"
echo "====================================================="
