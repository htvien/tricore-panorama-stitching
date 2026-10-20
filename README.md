# TriCore Panorama Stitching (CSC14120 - Parallel Programming)

**VNU-HCM University of Science — Faculty of Information Technology**  
**Group 17 — Team TriCore**

---

## 1. Team Members & Task Allocation

| Student ID | Full Name | Team Role | Assigned Stages | Primary Implementation Scope |
| :--- | :--- | :--- | :--- | :--- |
| `<TODO: ID_A>` | `<TODO: Full Name A>` | Member A | **Stages 1 – 3** | Grayscale, Separable Gaussian Blur, Harris/FAST detector, NMS, BRIEF/ORB descriptor |
| `<TODO: ID_B>` | `<TODO: Full Name B>` | Member B | **Stages 4 – 5** | Hamming distance matching, Lowe's ratio test, cross-check, 4-point DLT, RANSAC Homography |
| `<TODO: ID_C>` | `<TODO: Full Name C>` | Member C | **Stage 6 + Infra** | Canvas size & offset, inverse warping, bilinear interpolation, feathering blending, benchmark harness |

---

## 2. Project Architecture & Isolation Rules

To prevent merge conflicts during development, stage responsibilities are strictly decoupled across separate source files:

```
tricore-panorama-stitching/
├── include/
│   ├── stb_image.h           # Single-header image loader
│   └── stb_image_write.h     # Single-header image writer
├── src/
│   ├── common.h              # Shared structs (Image, Keypoint, Descriptor, Match, Homography, Params, StageTimes)
│   ├── cuda_utils.cuh        # CUDA_CHECK, CudaTimer, GPU query helpers
│   ├── versions.h            # Entrypoint declarations (run_v0, run_v1, run_v2, run_v3)
│   ├── v0_stages.h           # Stage function signatures
│   ├── stb_impl.cpp          # STB compilation unit
│   ├── main.cu               # CLI argument parser, stb I/O, warm-up + N timed runs, CSV output
│   ├── v0_sequential.cpp     # Orchestrator for sequential pipeline with std::chrono timing
│   ├── v0_stage1_3.cpp       # [MEMBER A] Stages 1-3 implementation (grayscale, blur, keypoints, descriptors)
│   ├── v0_stage4_5.cpp       # [MEMBER B] Stages 4-5 implementation (matching, DLT, RANSAC homography)
│   ├── v0_stage6.cpp         # [MEMBER C] Stage 6 implementation (inverse warping & feathering blend)
│   ├── eval_homography.h     # Ground-truth homography error evaluation interface
│   └── eval_homography.cpp   # Reprojection error computation (corner + 10x10 grid)
├── scripts/
│   ├── fetch_stb.sh          # Helper to fetch stb headers
│   ├── build.sh              # NVCC compile script (-O2 -std=c++17)
│   └── run_benchmark.sh      # Automated multi-resolution benchmark runner
├── notebook/
│   └── Group17_Midterm.ipynb # Midterm Jupyter report notebook (Sections 3.1 - 3.7 + Amdahl's Law)
├── Makefile                  # Standard GNU Makefile
└── README.md
```

---

## 3. System Requirements & Setup

- **Compiler**: NVIDIA CUDA Compiler (`nvcc` 11.8+ or 12.x) with C++17 support, or host C++17 compiler (GCC 9+, Clang 10+, MSVC 2019+).
- **Dependencies**: Only `stb_image` and `stb_image_write` (auto-fetched into `include/` via `scripts/fetch_stb.sh`).
- **Python**: Python 3.8+ with `pandas`, `numpy`, `matplotlib` (for notebook analysis).

### Fetch Dependencies
```bash
bash scripts/fetch_stb.sh
```

---

## 4. Compilation Instructions

### Linux / Google Colab / HPC (Recommended)
Using the build script:
```bash
chmod +x scripts/*.sh
bash scripts/build.sh
```

Or using `make`:
```bash
make
```

### Windows (MSVC)
```cmd
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /TP src\main.cu src\stb_impl.cpp src\v0_sequential.cpp src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp src\eval_homography.cpp /Fepstitch.exe
```

---

## 5. Usage & Execution

### Standard Panorama Stitching CLI
```bash
./stitch <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]
```

**Parameters:**
- `<left_image>`: Path to reference image A (RGB).
- `<right_image>`: Path to source image B (RGB) to be warped.
- `<output_image>`: Output image path (`.jpg` or `.png`).
- `--version <V>`: Version selection:
  - `0`: Sequential CPU baseline (single-threaded).
  - `1`: Basic CUDA (Final project milestone).
  - `2`: Shared memory & coalescing (Final project milestone).
- `--runs <N>`: Optional. Number of timed benchmark runs (default: 5). Always preceded by 1 warm-up run.

**Example:**
```bash
./stitch data/benchmark/site1_left_1920.jpg data/benchmark/site1_right_1920.jpg results/stitched/site1_v0_1920.jpg --version 0 --runs 5
```

### Synthetic Homography Evaluation Mode
```bash
./stitch --eval-synthetic <test_image> <H_gt_file>
```

---

## 6. Expected Output Format

The stitcher outputs:
1. Console status and setup verification.
2. One machine-readable CSV line per timed run:
```
CSV,<version>,<width>,<height>,<stage1_ms>,<stage2_ms>,<stage3_ms>,<stage4_ms>,<stage5_ms>,<stage6_ms>,<transfer_ms>,<total_ms>
```
3. Formatted timing breakdown table:
```
=======================================================================
 BENCHMARK RESULTS SUMMARY: V0 (Pure Sequential CPU baseline (single-threaded))
 Input Resolution: 1920x1080 | Runs: 5
-----------------------------------------------------------------------
Stage                         Avg (ms)    Min (ms)    Max (ms) Share (%)
-----------------------------------------------------------------------
Stage 1 (Gray + Blur)           18.421      18.210      18.730     12.3%
Stage 2 (Keypoints)             35.120      34.890      35.450     23.4%
Stage 3 (Descriptors)           15.340      15.110      15.620     10.2%
Stage 4 (Matching)              22.180      22.010      22.450     14.8%
Stage 5 (RANSAC H)               8.920       8.750       9.100      5.9%
Stage 6 (Warp & Blend)          50.150      49.800      50.600     33.4%
Transfers (Host <-> Dev)         0.000       0.000       0.000      0.0%
-----------------------------------------------------------------------
Total Computation              150.131     148.770     151.950    100.0%
=======================================================================
```

---

## 7. Automated Benchmarking
Run the benchmark across multiple sites and resolutions (1280px, 1920px, 3840px):
```bash
bash scripts/run_benchmark.sh data/benchmark results/timing_v0.csv
```
The results are stored directly in `results/timing_v0.csv` ready for import into the Jupyter Notebook `notebook/Group17_Midterm.ipynb`.
