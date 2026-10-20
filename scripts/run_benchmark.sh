#!/usr/bin/env bash
# File: scripts/run_benchmark.sh
# Authors: TriCore Group 17 (CSC14120 - VNU-HCMUS)
# External sources adapted from: none
# Purpose: Benchmark runner across sites and resolutions collecting metrics into results/timing_v0.csv

set -e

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

RESOLUTIONS=(1280 1920 3840)

# Discover sites from dataset directory
# Expecting filenames pattern: <site>_left_<width>.jpg or .png
shopt -s nullglob
LEFT_FILES=("$DATASET_DIR"/*_left_*.jpg "$DATASET_DIR"/*_left_*.png)

if [ ${#LEFT_FILES[@]} -eq 0 ]; then
    echo "[Warning] No images matching '*_left_*.jpg' or '*_left_*.png' found in $DATASET_DIR."
    echo "[Info] Looking for any left/right image pairs..."
fi

# Extract unique site names
SITES=()
for f in "${LEFT_FILES[@]}"; do
    filename=$(basename "$f")
    # match prefix before '_left_'
    site="${filename%%_left_*}"
    if [[ ! " ${SITES[*]} " =~ " ${site} " ]]; then
        SITES+=("$site")
    fi
done

if [ ${#SITES[@]} -eq 0 ]; then
    # Fallback default sites if pattern extraction finds none
    SITES=("site1" "site2" "site3")
fi

echo "[Benchmark] Found test sites: ${SITES[*]}"
echo "[Benchmark] Testing resolutions: ${RESOLUTIONS[*]}"

for site in "${SITES[@]}"; do
    for res in "${RESOLUTIONS[@]}"; do
        # Check for jpg or png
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

            # Execute stitcher and capture CSV outputs
            # Exclude header "CSV," prefix to cleanly append to results CSV
            $BIN "$left_img" "$right_img" "$out_img" --version 0 --runs 5 | while read -r line; do
                if [[ "$line" =~ ^CSV, ]]; then
                    # Strip leading "CSV,"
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
