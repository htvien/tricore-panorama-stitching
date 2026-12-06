#!/usr/bin/env bash
# File: scripts/fetch_stb.sh
# Tác giả: Nhóm 17 - TriCore
# Mục đích: Tải các thư viện header đơn stb_image.h và stb_image_write.h từ kho lưu trữ chính thức

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INCLUDE_DIR="${SCRIPT_DIR}/../include"

mkdir -p "${INCLUDE_DIR}"

echo "Fetching stb_image.h..."
curl -sSL "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h" -o "${INCLUDE_DIR}/stb_image.h"

echo "Fetching stb_image_write.h..."
curl -sSL "https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h" -o "${INCLUDE_DIR}/stb_image_write.h"

echo "stb headers successfully downloaded into ${INCLUDE_DIR}."
