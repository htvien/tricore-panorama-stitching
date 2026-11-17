# src/ — Thư viện mã nguồn C++/CUDA và Kịch bản kiểm định

Thư mục này chứa toàn bộ mã nguồn tính toán cốt lõi của dự án **TriCore Panorama Stitching** (Nhóm 17 - CSC14120), bao gồm 4 phiên bản kiến trúc từ CPU Baseline (V0) đến các cấp độ tối ưu hóa GPU với CUDA (V1, V2, V3).

---

## 1. Danh mục tập tin chi tiết

```text
src/
├── README.md                      # Tài liệu này
│
├── # ── Điểm nhập và cấu trúc dữ liệu nền tảng ───────────────────
├── main.cu                        # CLI entry point, dispatch table đa phiên bản (V0-V3), timer và xuất CSV
├── common.h                       # Định nghĩa Image, Keypoint, Descriptor (256-bit), Match, Homography, Params, StageTimes
├── versions.h                     # Khai báo nguyên mẫu hàm run_v0, run_v1, run_v2, run_v3
├── stb_impl.cpp                   # Triển khai thư viện STB đọc/ghi tập tin ảnh JPEG/PNG
│
├── # ── Hạ tầng và Nhân tính toán CUDA (GPU) ──────────────────────
├── cuda_utils.cuh                 # Macro kiểm tra lỗi CUDA (CHECK_CUDA_ERROR) và hàm in thông số phần cứng GPU
├── cuda_kernels.cuh               # Toàn bộ CUDA kernels: Grayscale, Gauss Blur, Sobel, Harris, NMS, BRIEF, Hamming, Warp & Blend
├── gpu_timer.cuh                  # Lớp GpuTimer sử dụng CUDA Events độ chính xác phần nghìn mili-giây
├── v1_pipeline.cu                 # V1: Pipeline CUDA cơ bản trên Global Memory (đưa cả 6 giai đoạn lên GPU)
├── v2_pipeline.cu                 # V2: Pipeline tối ưu hóa Tiled Shared Memory + Halo (giảm đọc lặp DRAM ở Stage 1 & 2)
├── v3_pipeline.cu                 # V3: Pipeline bất đồng bộ đa luồng (2 CUDA Streams song song + Pinned Host Memory)
│
├── # ── Phiên bản tham chiếu CPU Tuần tự (V0) ────────────────────
├── v0_stages.h                    # Nguyên mẫu hàm các giai đoạn 1 đến 6 trên CPU
├── v0_sequential.cpp              # Điều phối thực thi tuần tự 6 giai đoạn trên CPU
├── v0_stage1_3.cpp                # CPU: Luminance Grayscale, 5-tap Gauss tách rời, Harris Response, NMS ô lưới, BRIEF 256-bit
├── v0_stage4_5.cpp                # CPU: Đối sánh khoảng cách Hamming, Lowe's Ratio (0.75), Cross-Check, RANSAC 2000 vòng & DLT
├── v0_stage6.cpp                  # CPU: Khung canvas, biến đổi ngược ma trận H (Bilinear Warp) và hòa trộn dải mềm (Feathering)
│
├── # ── Module kiểm định vi phân và kiểm thử tổng hợp ─────────────
├── verify_dump.h/.cpp             # Hàm xuất tạo tác trung gian (Grayscale, Keypoints, Descriptors, Matches, H, Inliers)
├── eval_homography.h/.cpp         # Bộ thẩm định sai số ma trận Homography trên ảnh nhân tạo (Synthetic crop & warp)
│
├── # ── Kịch bản hỗ trợ Python ───────────────────────────────────
├── scripts/
│   ├── verify_versions.py         # Công cụ tự động đối chiếu vi phân tính đúng đắn giữa các phiên bản (V0 vs V1/V2/V3)
│   ├── compare_projections.py     # So sánh trực quan phép chiếu phẳng (planar) và chiếu mặt trụ (cylindrical)
│   └── report_visuals.py          # Vẽ sơ đồ cấu trúc pipeline và hỗ trợ hiển thị gallery trong notebook
│
└── # ── Bộ kiểm thử đơn vị và kiểm thử hồi quy ──────────────────
    └── tests/
        ├── stage13_smoke_test.cpp        # Kiểm tra sơ bộ tính đúng đắn của Stage 1-3
        ├── stage45_test.cpp              # Kiểm thử thuật toán đối sánh Hamming và ước lượng RANSAC
        ├── stage45_pipeline_test.cpp     # Kiểm thử chuỗi liên kết từ matching sang homography
        ├── numerical_regression_test.cpp # Kiểm thử hồi quy số học (so sánh tích chập 2D độc lập, ma trận suy biến)
        ├── cli_regression_test.py        # Kiểm thử tính bền vững của giao diện dòng lệnh CLI
        └── data/
            ├── H_translation.txt         # Ma trận tịnh tiến ground truth kiểm thử synthetic
            └── H_projective.txt          # Ma trận xạ ảnh projective ground truth kiểm thử synthetic
```

---

## 2. Hướng dẫn biên dịch

Thực hiện lệnh biên dịch từ thư mục gốc của repository (`tricore-panorama-stitching`):

### Môi trường có GPU NVIDIA (Linux / Google Colab)
Sử dụng trình biên dịch `nvcc` hỗ trợ chuẩn C++17 và kích hoạt cờ `TRICORE_CUDA_AVAILABLE=1`:

```bash
nvcc -std=c++17 -O3 -Iinclude -Isrc --fmad=false -DTRICORE_CUDA_AVAILABLE=1 \
     src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
     src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
     src/eval_homography.cpp src/verify_dump.cpp \
     src/v1_pipeline.cu src/v2_pipeline.cu src/v3_pipeline.cu \
     -o stitch
```

### Môi trường CPU-Only (Không có card đồ họa NVIDIA)
Sử dụng trình biên dịch C++ chuẩn (`g++`, `clang++`, hoặc `cl.exe`) với cờ `TRICORE_CUDA_AVAILABLE=0`:

```bash
# Trên Linux / macOS (g++ hoặc clang++)
g++ -std=c++17 -O3 -Iinclude -Isrc -DTRICORE_CUDA_AVAILABLE=0 \
    src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
    src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
    src/eval_homography.cpp src/verify_dump.cpp \
    -o stitch

# Trên Windows (MSVC Developer Command Prompt)
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /DTRICORE_CUDA_AVAILABLE=0 /TP ^
   src\main.cu src\stb_impl.cpp src\v0_sequential.cpp ^
   src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp ^
   src\eval_homography.cpp src\verify_dump.cpp /Fepstitch.exe
```

---

## 3. Các cờ tham số dòng lệnh (CLI Reference)

Chương trình cung cấp giao diện dòng lệnh thống nhất cho toàn bộ các phiên bản và chế độ:

```bash
./stitch <ảnh_trái> <ảnh_phải> <ảnh_kết_quả> --version <0|1|2|3> [--runs N] [--projection <planar|cylindrical>] [--focal-px F] [--dump DIR]
```

- `--version <0|1|2|3>`:
  - `0`: CPU Tuần tự Baseline (V0)
  - `1`: CUDA cơ bản Global Memory (V1)
  - `2`: Tiled Shared Memory + Halo (V2)
  - `3`: Asynchronous CUDA Streams + Pinned Memory (V3)
- `--runs <N>`: Số lượt đo lặp lại tính thời gian chính thức (mặc định: `5`). Chương trình luôn tự động thực hiện 1 lượt chạy khởi động (warm-up) trước khi đo.
- `--projection <planar|cylindrical>`: Chế độ chiếu phẳng (mặc định: `planar`) hoặc chiếu mặt trụ (loại bỏ biến dạng góc rộng).
- `--focal-px <F>`: Tiêu cự tính bằng pixel khi chọn `--projection cylindrical` (mặc định bằng chiều rộng ảnh trái).
- `--dump <DIR>`: Xuất các tệp trung gian phục vụ kiểm định vi phân tính đúng đắn giữa các phiên bản (`gray_A.bin`, `keypoints_A.csv`, `descriptors_A.bin`, `matches.csv`, `H.txt`, `inlier_mask.csv`).
- `--eval-synthetic <ảnh> <H_gt_txt> [--max-error-px E] [--save-synthetic DIR]`: Chế độ tự động cắt, warp và kiểm tra độ chính xác tái tạo hình học đối với ground truth đã biết.

---

## 4. Kiểm định vi phân giữa các phiên bản

Để đảm bảo tính nhất quán khoa học và chứng minh các phiên bản GPU (V1, V2, V3) đạt độ chính xác toán học tương đương phiên bản tham chiếu CPU (V0), sử dụng script `verify_versions.py`:

```bash
# Bước 1: Sinh dữ liệu trung gian (dump) từ V0 và V3
./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v0.png --version 0 --runs 1 --dump results/dumps/v0
./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v3.png --version 3 --runs 1 --dump results/dumps/v3

# Bước 2: Chạy đối chiếu vi phân
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v3 --ref-name V0 --test-name V3
```
Script sẽ in báo cáo đối chiếu định lượng từng giai đoạn theo chuẩn **Tier A** (Bit-exact) và **Tier B** (Numerical tolerance).
