# src/ — Mã nguồn và công cụ chạy notebook

Thư mục này chứa toàn bộ mã nguồn C++/CUDA của pipeline và các module Python bắt buộc để chạy `notebook/Group17_Midterm.ipynb`.

## Cấu trúc

```text
src/
├── README.md                  # File này
│
├── # ── Mã nguồn C++/CUDA pipeline ──────────────────────────
├── main.cu                    # Điểm vào CLI, dispatch version
├── common.h                   # Cấu trúc dữ liệu dùng chung
├── versions.h                 # Khai báo hàm theo version
├── v0_stages.h                # Prototype các stage V0
├── v0_sequential.cpp          # V0: dispatch 6 stage tuần tự
├── v0_stage1_3.cpp            # Stage 1–3: xám, Gauss, Harris, BRIEF
├── v0_stage4_5.cpp            # Stage 4–5: matching, RANSAC, DLT
├── v0_stage6.cpp              # Stage 6: warp + blend
├── eval_homography.cpp/.h     # Đánh giá homography tổng hợp
├── stb_impl.cpp               # Khởi tạo STB (header-only)
├── cuda_utils.cuh             # CUDA helper macro
│
├── # ── Python: module notebook dùng ────────────────────────
├── scripts/
│   ├── midterm_workflow.py    # build(), synthetic(), benchmark(), sweep()
│   ├── report_visuals.py      # show_stitch_case(), draw_pipeline(), ...
│   └── compare_projections.py # So sánh phép chiếu planar vs cylindrical
│
└── tests/                     # Bộ test C++ và CLI chạy bởi midterm_workflow
    ├── stage13_smoke_test.cpp
    ├── stage45_test.cpp
    ├── stage45_pipeline_test.cpp
    ├── numerical_regression_test.cpp
    ├── param_sweep.cpp
    ├── cli_regression_test.py
    └── data/
        ├── H_translation.txt  # Ma trận W cho synthetic test (translation)
        └── H_projective.txt   # Ma trận W cho synthetic test (projective)
```

## Biên dịch (từ thư mục gốc repo)

Cần `nvcc` (CUDA 11.8+) hoặc `g++`/`clang++` (C++17), và `include/stb_image.h`:

```bash
# Linux / Colab
nvcc -std=c++17 -O2 -Iinclude -Isrc \
     src/main.cu src/stb_impl.cpp \
     src/v0_sequential.cpp src/v0_stage1_3.cpp \
     src/v0_stage4_5.cpp src/v0_stage6.cpp \
     src/eval_homography.cpp -o stitch

# Windows (MSVC, không có nvcc)
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /TP ^
   src\main.cu src\stb_impl.cpp src\v0_sequential.cpp ^
   src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp ^
   src\eval_homography.cpp /Fepstitch.exe
```

Notebook tự gọi `src/scripts/midterm_workflow.py` để build và benchmark — không cần chạy tay.
