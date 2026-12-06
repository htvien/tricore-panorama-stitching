# TriCore Panorama Stitching
**Môn học:** Lập trình song song
**Đồ án cuối kỳ - Nhóm 17 (TriCore)**

---

## 1. Thành viên nhóm và phân công nhiệm vụ

| MSSV | Họ và tên | Vai trò và giai đoạn đảm nhiệm | Phạm vi triển khai chi tiết |
| :--- | :--- | :--- | :--- |
| `23120347` | **Nguyễn Kim Quốc** | **Giai đoạn 4 - 5 và CUDA Streams** | • Đối sánh vector đặc trưng bằng khoảng cách Hamming kết hợp lệnh `__popcll`.<br>• Lọc tỉ số Lowe (Lowe's ratio test `0.75`) và đối sánh chéo hai chiều (cross-check).<br>• Thuật toán RANSAC ước lượng Homography (2000 vòng lặp, ngưỡng `3.0 px`, DLT chuẩn hóa Hartley giải bằng Jacobi).<br>• Thiết kế cơ chế bất đồng bộ CUDA Streams đa luồng và khóa trang bộ nhớ Host (V3). |
| `23120390` | **Cao Quốc Tuấn** | **Giai đoạn 1 - 3 và Tiled Memory** | • Chuyển ảnh RGB sang mức xám (chuẩn ITU-R BT.601).<br>• Làm mờ Gaussian 2D 5-tap tách rời (separable convolution).<br>• Phát hiện góc Harris và khử cực đại cục bộ (NMS 5x5, chọn Top-$K = 2000$).<br>• Trích xuất vector mô tả nhị phân BRIEF 256-bit.<br>• Thiết kế kernel Shared Memory Tiling kèm vùng biên halo cho Stage 1 và Stage 2 (V2). |
| `23120403` | **Huỳnh Trọng Viên** | **Giai đoạn 6 và kiến trúc CUDA** | • Tính toán hộp bao canvas và ma trận tịnh tiến gốc tọa độ.<br>• Biến đổi ngược (inverse warping) và nội suy song tuyến (bilinear interpolation).<br>• Hòa trộn dải mềm feathering theo khoảng cách tới biên ảnh.<br>• Thiết kế kiến trúc tổng thể V1-V3, CLI dispatcher, quy trình benchmark (240 bản ghi) và profiling với Nsight Systems. |

---

## 2. Tổng quan 4 phiên bản triển khai (V0 $\rightarrow$ V3)

Pipeline ghép ảnh panorama gồm 6 giai đoạn nối tiếp nhau:
$$\text{RGB Input} \xrightarrow{\text{Stage 1}} \text{Gray + Blur} \xrightarrow{\text{Stage 2}} \text{Harris + NMS} \xrightarrow{\text{Stage 3}} \text{BRIEF} \xrightarrow{\text{Stage 4}} \text{Hamming Match} \xrightarrow{\text{Stage 5}} \text{RANSAC H} \xrightarrow{\text{Stage 6}} \text{Warp + Blend} \xrightarrow{} \text{Panorama}$$

Hệ thống được xây dựng qua 4 phiên bản kế thừa liên tiếp, giữ nguyên thuật toán và bộ tham số để so sánh tốc độ công bằng:

| Phiên bản | Tên kỹ thuật | Đặc điểm kiến trúc và kỹ thuật tối ưu | Mục tiêu chính |
| :---: | :--- | :--- | :--- |
| **V0** | **Sequential CPU** | • C++17 đơn luồng thuần túy trên CPU.<br>• Bộ lọc Gauss tách rời 1D, NMS cửa sổ 5x5, DLT chuẩn hóa giải bằng Jacobi không dùng thư viện ngoài.<br>• Làm mốc chuẩn để kiểm tra độ chính xác và tính speedup. | Chuẩn hóa thuật toán và đối chiếu độ chính xác |
| **V1** | **Basic CUDA (Global Memory)** | • Đưa trọn vẹn cả 6 giai đoạn lên GPU (Tesla T4) với các kernel cơ bản dùng Global Memory.<br>• Chọn Top-$K$ điểm đặc trưng tất định bằng khóa 64-bit qua `thrust::sort_by_key`.<br>• Dùng lệnh phần cứng `__popcll` để tính khoảng cách Hamming 256-bit. | Chuyển toàn bộ pipeline sang song song trên GPU |
| **V2** | **Tiled Shared Memory và Halo** | • Áp dụng kỹ thuật tiling 2D với Shared Memory cho Stage 1, Stage 2 và đối sánh đặc trưng Stage 4.<br>• Gauss blur 5-tap: block $16 \times 16$ kèm viền halo 2 pixel ($20 \times 20$ phần tử).<br>• Sobel $3 \times 3$: block $16 \times 16$ kèm viền halo 1 pixel ($18 \times 18$ phần tử).<br>• All-pairs Hamming match: nạp từng khối `MATCH_TILE_SIZE = 256` descriptors vào Shared Memory (giảm 256 lần số lượt đọc DRAM). | Giảm băng thông đọc lặp lại từ Global Memory |
| **V3** | **CUDA Streams và Zero-Copy Pinning** | • Khóa trang trực tiếp không sao chép qua `cudaHostRegister`/`cudaHostUnregister` cho vùng nhớ ảnh đầu vào và đầu ra.<br>• Dùng 2 CUDA Streams độc lập (`streamA`, `streamB`) chạy song song H2D và Stage 1-3 cho ảnh A và B, chỉ đồng bộ một lần trước Stage 4.<br>• Tái sử dụng tài nguyên GPU và streams qua `V3ResourcePool` để giảm chi phí cấp phát lặp lại. | Giảm độ trễ truyền PCIe và tăng khả năng gối đầu giữa truyền dữ liệu với tính toán |

---

## 3. Cấu trúc thư mục dự án

```text
tricore-panorama-stitching/
├── src/                                  # Mã nguồn C++/CUDA và kịch bản kiểm định
│   ├── main.cu                           # Điểm nhập CLI, bảng điều phối phiên bản và xuất CSV
│   ├── common.h                          # Cấu trúc dữ liệu dùng chung (Image, Keypoint, Match, Homography, StageTimes)
│   ├── versions.h                        # Khai báo hàm run_v0, run_v1, run_v2, run_v3
│   ├── cuda_utils.cuh                    # Macro kiểm tra lỗi CUDA và in thông số phần cứng GPU
│   ├── cuda_kernels.cuh                  # Toàn bộ CUDA kernels cho 6 giai đoạn (V1, V2, V3)
│   ├── gpu_timer.cuh                     # Lớp đo thời gian GPU bằng CUDA Events
│   ├── stb_impl.cpp                      # Khởi tạo thư viện STB đọc/ghi ảnh
│   ├── v0_stages.h                       # Khai báo các giai đoạn CPU V0
│   ├── v0_sequential.cpp                 # Điều phối pipeline V0 CPU tuần tự
│   ├── v0_stage1_3.cpp                   # CPU: Grayscale, Gauss blur, Harris, NMS, BRIEF
│   ├── v0_stage4_5.cpp                   # CPU: Hamming match, Lowe's ratio, cross-check, RANSAC/DLT
│   ├── v0_stage6.cpp                     # CPU: Inverse bilinear warp và feathering blend
│   ├── v1_pipeline.cu                    # Pipeline V1: 6 giai đoạn trên GPU (Global Memory)
│   ├── v2_pipeline.cu                    # Pipeline V2: Shared Memory Tiling + Halo
│   ├── v3_pipeline.cu                    # Pipeline V3: 2 CUDA Streams + Zero-Copy Pinning + Resource Pool
│   ├── verify_dump.h/.cpp                # Xuất dữ liệu trung gian (--dump) phục vụ kiểm định
│   ├── eval_homography.h/.cpp            # Đánh giá sai số Homography trên ảnh tổng hợp (synthetic)
│   ├── scripts/
│   │   └── verify_versions.py            # Script đối chiếu kết quả từng giai đoạn giữa V0 và V1/V2/V3
│   └── tests/                            # Kiểm thử đơn vị C++ và kiểm thử hồi quy CLI
├── include/                              # Thư viện header-only (stb_image.h, stb_image_write.h)
├── notebook/
│   └── Group17_FinalTerm.ipynb           # Báo cáo cuối kỳ chính thức (25 cells đầy đủ output trên Colab Tesla T4)
├── Group17_FinalTerm.pdf                 # Bản xuất PDF lưu trữ của báo cáo Notebook
├── Group17_FinalTerm_Slides.pdf          # Slide thuyết trình đồ án cuối kỳ
├── scripts/                              # Script Python điều phối tự động
│   ├── final_workflow.py                 # Quy trình build, smoke test, verify và benchmark 240 lượt đo
│   ├── make_final_notebook.py            # Script hỗ trợ tạo khung notebook
│   ├── package_final.py                  # Script đóng gói tệp nộp Group17_FinalTerm.zip
│   ├── fetch_stb.sh                      # Tải tự động stb_image nếu chưa có
│   └── build.sh                          # Script biên dịch nhanh trên Linux
├── data/
│   ├── benchmark/                        # 24 ảnh chuẩn: 4 bộ ảnh (bedroom, classroom, sky, challenge) x 3 độ phân giải
│   │   └── resize_manifest.csv           # Ghi nhận quá trình crop 16:9 và resize
│   └── synthetic/                        # Ảnh nguồn và ma trận kiểm định tổng hợp
├── results/                              # Kết quả sinh tự động từ thực nghiệm
│   ├── timing_all.csv                    # 240 bản ghi thời gian (V0-V3 x 4 bộ ảnh x 3 cỡ x 5 runs)
│   ├── stitched/                         # Ảnh panorama kết quả
│   ├── dumps/                            # Dữ liệu trung gian của V0, V1, V2, V3
│   └── stitch_profile_v3.nsys-rep        # Tệp profiling từ NVIDIA Nsight Systems
├── Makefile                              # Cấu hình biên dịch cho Linux
├── requirements.txt                      # Các thư viện Python cần thiết
└── README.md                             # Tài liệu hướng dẫn này
```

---

## 4. Yêu cầu môi trường, phần cứng và cài đặt

- **Yêu cầu phần cứng:**
  - **GPU:** Card đồ họa NVIDIA hỗ trợ CUDA có Compute Capability $\ge 7.5$ (ví dụ: Tesla T4, RTX 2060/3060 trở lên).
  - **Bộ nhớ GPU (VRAM):** Tối thiểu **4 GB VRAM** (khuyến nghị $\ge 8\text{ GB}$ khi chạy ảnh 4K $3840 \times 2160$ có kích thước canvas lên tới khoảng 75 Mpx).
  - **RAM hệ thống:** Tối thiểu **8 GB RAM** (khuyến nghị 12-16 GB).
  - **Cấu hình thực nghiệm chính thức (Google Colab):** **NVIDIA Tesla T4** (Compute Capability `7.5`, 40 SMs, `15360 MiB` GDDR6 VRAM, Driver `580.82.07`) kết hợp Intel Xeon CPU @ 2.00GHz.
- **Hệ điều hành:** Linux (Ubuntu 20.04/22.04, Google Colab) hoặc Windows 10/11.
- **Trình biên dịch và thư viện:**
  - `nvcc` đi kèm NVIDIA CUDA Toolkit 11.8 / 12.x / 13.0 chuẩn C++17 (thư viện `Thrust` đã có sẵn trong CUDA Toolkit).
  - GCC 9+ / Clang 10+ / MSVC 2019+ (dùng cho bản CPU-only khi không có GPU).
  - Thư viện đọc/ghi ảnh `stb_image.h` và `stb_image_write.h` (đã có trong `include/`, hoặc tải lại bằng `bash scripts/fetch_stb.sh`).
- **Môi trường Python:** Python 3.8+ (`numpy`, `pandas`, `matplotlib`, `Pillow`) để chạy script benchmark, kiểm định và vẽ biểu đồ:
  ```bash
  python -m pip install -r requirements.txt
  ```

---

## 5. Hướng dẫn biên dịch

### Biên dịch đầy đủ (CUDA V1, V2, V3 và CPU V0)
Chạy lệnh sau tại thư mục gốc của dự án:

```bash
nvcc -std=c++17 -O3 -Iinclude -Isrc --fmad=false -DTRICORE_CUDA_AVAILABLE=1 \
     src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
     src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
     src/eval_homography.cpp src/verify_dump.cpp \
     src/v1_pipeline.cu src/v2_pipeline.cu src/v3_pipeline.cu \
     -o stitch
```

> [!NOTE]
> Cờ `--fmad=false` giữ phép nhân và cộng dấu phẩy động tách biệt như trên CPU x86-64, giúp kiểm định độ khớp giữa V0 và các phiên bản GPU đạt độ chính xác cao nhất.

### Biên dịch nhanh bằng Makefile hoặc script Python
```bash
# Dùng Makefile
make

# Hoặc dùng script điều phối Python
python scripts/final_workflow.py --build-only
```

### Biên dịch chế độ chỉ dùng CPU (khi máy không có GPU NVIDIA)
```bash
# Trên Linux (g++)
g++ -std=c++17 -O3 -Iinclude -Isrc -DTRICORE_CUDA_AVAILABLE=0 \
    src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
    src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
    src/eval_homography.cpp src/verify_dump.cpp \
    -o stitch

# Trên Windows (MSVC Developer Command Prompt)
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /DTRICORE_CUDA_AVAILABLE=0 /TP ^
   src\main.cu src\stb_impl.cpp src\v0_sequential.cpp ^
   src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp ^
   src\eval_homography.cpp src\verify_dump.cpp /Festitch.exe
```

---

## 6. Hướng dẫn thực thi và tùy chọn dòng lệnh (CLI)

### Cú pháp chuẩn
```bash
./stitch <anh_trai> <anh_phai> <anh_ket_qua> --version <0|1|2|3> [--runs N] [--projection <planar|cylindrical>] [--focal-px F] [--dump DIR]
```

### Ý nghĩa các tham số

| Tham số | Mô tả | Mặc định / lựa chọn |
| :--- | :--- | :--- |
| `<anh_trai>` | Đường dẫn ảnh tham chiếu A (hệ tọa độ gốc) | Tập tin `.jpg` hoặc `.png` |
| `<anh_phai>` | Đường dẫn ảnh B (sẽ được uốn sang hệ tọa độ A) | Tập tin `.jpg` hoặc `.png` |
| `<anh_ket_qua>` | Đường dẫn lưu ảnh panorama đầu ra | Tập tin `.jpg` hoặc `.png` |
| `--version <V>` | Phiên bản thuật toán cần chạy | `0`: CPU tuần tự<br>`1`: Basic CUDA (Global Memory)<br>`2`: Shared Memory Tiling<br>`3`: CUDA Streams + Zero-Copy Pinning |
| `--runs <N>` | Số lượt đo thời gian lặp lại (luôn có 1 lượt warm-up trước) | `5` (có thể chọn `1` để chạy nhanh) |
| `--projection` | Mặt chiếu của ảnh đầu ra | `planar` (mặc định) hoặc `cylindrical` |
| `--focal-px <F>` | Tiêu cự theo pixel (chỉ dùng với `cylindrical`) | Mặc định bằng chiều rộng ảnh A ($W_A$) |
| `--dump <DIR>` | Xuất dữ liệu trung gian của từng giai đoạn để kiểm định | Thư mục chỉ định (ví dụ `results/dumps/v1`) |

### Một số ví dụ chạy thực tế

1. **Chạy V3 với 5 lượt đo ở độ phân giải Full HD (1920x1080):**
   ```bash
   ./stitch data/benchmark/bedroom_left_1920.jpg \
            data/benchmark/bedroom_right_1920.jpg \
            results/stitched/bedroom_v3_1920.png \
            --version 3 --runs 5
   ```

2. **Xuất dữ liệu trung gian để kiểm định độ khớp giữa V0 và V3:**
   ```bash
   ./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v0.png --version 0 --runs 1 --dump results/dumps/v0
   ./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v3.png --version 3 --runs 1 --dump results/dumps/v3
   ```

3. **Kiểm tra sai số Homography trên ảnh tổng hợp (synthetic):**
   ```bash
   ./stitch --eval-synthetic data/synthetic/source_1280.jpg src/tests/data/H_projective.txt --max-error-px 3.0 --save-synthetic results/synthetic/projective
   ```

---

## 7. Kiểm định tính nhất quán giữa các phiên bản

Nhóm kiểm tra độ khớp giữa bản CPU (V0) và các bản GPU (V1, V2, V3) theo 2 mức:
- **Tier A (khớp chính xác gần như tuyệt đối):** Max diff $\le 1$ với Grayscale/Blur, trùng $\ge 99.5\%$ keypoints, khớp 100% bit BRIEF, trùng $\ge 98\%$ matches, sai số góc Homography $\le 0.01\text{ px}$ và ảnh panorama đầu ra có `PSNR >= 55 dB`.
- **Tier B (sai số cho phép khi đổi phép tính số học):** Sai số góc Homography $\le 1.0\text{ px}$, inlier overlap $\ge 90\%$ và `PSNR >= 45 dB`.

Chạy kiểm định tự động bằng `src/scripts/verify_versions.py`:

```bash
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v1 --ref-name V0 --test-name V1
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v2 --ref-name V0 --test-name V2
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v3 --ref-name V0 --test-name V3
```

---

## 8. Quy trình benchmark và profiling

### Bộ dữ liệu thực nghiệm
- **Link bộ dữ liệu (Google Drive):** [Group17 Dataset (Google Drive)](https://drive.google.com/drive/folders/1ypQ_O0SqCk4hoQjxOK63bmeni0P43rm8?usp=sharing)
- Thực hiện trên 4 bộ ảnh tự chụp ở các bối cảnh khác nhau:
1. **`bedroom`:** Cảnh phòng ngủ trong nhà, nhiều góc cạnh và vật thể có kết cấu rõ.
2. **`classroom`:** Phòng học E305, nhiều dãy bàn ghế có họa tiết lặp lại.
3. **`sky`:** Cảnh đô thị nhìn từ tầng 11 KTX Khu B, phần bầu trời rộng, chi tiết tập trung ở dãy nhà phía dưới.
4. **`challenge`:** Cảnh sân vườn có tán cây tiền cảnh lay động do gió kết hợp dãy nhà hậu cảnh, tạo ra hiện tượng thị sai để phân tích trường hợp thất bại.

Mỗi cặp ảnh được crop 16:9 và resize về đủ 3 cỡ: **1280x720**, **1920x1080** và **3840x2160**.

### Chạy benchmark tự động (240 bản ghi)
```bash
python scripts/final_workflow.py
```
Script tự động biên dịch `stitch`, chạy các bài kiểm thử hồi quy, đối chiếu độ khớp V0 với V1/V2/V3, thu thập đủ 240 lượt đo ($4 \text{ bộ ảnh} \times 3 \text{ độ phân giải} \times 4 \text{ phiên bản} \times 5 \text{ lượt}$) lưu vào `results/timing_all.csv` và xuất ảnh ghép vào `results/stitched/`.

### Profiling với NVIDIA Nsight Systems
```bash
nsys profile --trace=cuda,nvtx,osrt \
             --output=results/stitch_profile_v3 \
             --force-overwrite=true \
             ./stitch data/benchmark/bedroom_left_1280.jpg \
                      data/benchmark/bedroom_right_1280.jpg \
                      results/stitched/nsys_v3.png \
                      --version 3 --runs 1

nsys stats results/stitch_profile_v3.nsys-rep
```

---

## 9. Phân tích trường hợp thất bại (`challenge`)

Bộ ảnh `challenge` được đưa vào để kiểm tra giới hạn của phép biến đổi Homography 2D:
- **Nguyên nhân hình học:** Homography 3x3 chỉ đúng khi cảnh gần như phẳng hoặc camera xoay thuần túy quanh tâm quang học ($\mathbf{t} = \mathbf{0}$). Ở cặp ảnh `challenge`, camera có dịch chuyển nhẹ kết hợp chênh lệch độ sâu lớn giữa tán cây tiền cảnh ($Z \approx 2\text{ m}$) và tòa nhà hậu cảnh ($Z \approx 50\text{ m}$), gây ra hiện tượng **thị sai chuyển động (motion parallax)**.
- **Ảnh hưởng của môi trường:** Lá cây rung do gió giữa hai lần chụp làm giảm độ tương đồng của patch BRIEF 31x31. Khi hòa trộn tuyến tính (feathering) ở vùng không trùng khít hoàn toàn, ảnh xuất hiện bóng mờ kép (ghosting) ở phần tán cây.

---

## 10. Kết quả đầu ra kỳ vọng và video thuyết trình

### 10.1 Kết quả đầu ra kỳ vọng khi chạy `./stitch`
Chương trình in thông tin GPU, kích thước ảnh, số lượng keypoints/matches/inliers, ma trận `H`, từng dòng `CSV,...`, bảng tổng hợp thời gian từng giai đoạn và lưu ảnh panorama ra đĩa:

```text
=====================================================
 Thiết bị CUDA [0]: Tesla T4
 Khả năng tính toán (Compute Capability) : 7.5
 Số bộ đa xử lý dòng (SMs)               : 40
 Bộ nhớ toàn cục (Global Memory)          : 14912.7 MB
=====================================================
[Setup] Image A (Left)  : 1280x720 (3 ch)
[Setup] Image B (Right) : 1280x720 (3 ch)
[Setup] Benchmark target: Version 3 (V3)
[Setup] Number of runs  : 1 warm-up + 5 timed runs
[Projection] planar
[Geometry] keypoints=2000/2000 matches=105 inliers=62
[Geometry] H (B -> A): 0.35227 -0.0709012 695.825 -0.182347 0.779315 100.011 -0.000474202 -7.33882e-05 1
[Output] Successfully written: 3216x1594
```

**Tóm tắt kết quả benchmark trên NVIDIA Tesla T4 (trung bình 4 bộ ảnh x 5 lượt chạy = 20 runs/cấu hình, trích từ Cell 7 của `notebook/Group17_FinalTerm.ipynb`):**

| Độ phân giải | V0 CPU (ms) | V1 CUDA (ms) | V2 Shared (ms) | V3 Streams (ms) | Speedup V3 vs V0 (Total) | Speedup V3 vs V2 (Total) | Kernel Speedup cao nhất |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small (1280x720)** | 500.894 | 26.111 | 21.616 | **18.448** | **27.15x** | **1.17x** | **42.45x** (V3) |
| **Medium (1920x1080)** | 1049.216 | 60.183 | 58.774 | **50.689** | **20.70x** | **1.16x** | **42.48x** (V2) |
| **Large (3840x2160)** | 3601.045 | 160.079 | 151.525 | **144.385** | **24.94x** | **1.05x** | **76.04x** (V2) |

**Các tệp đầu ra kỳ vọng sau khi chạy đầy đủ:**
- `results/stitched/<site>_v<0|1|2|3>_<1280|1920|3840>.png`: Ảnh panorama sau khi ghép.
- `results/timing_all.csv`: 240 dòng dữ liệu thời gian đo lường.
- `results/dumps/v{0,1,2,3}/`: Dữ liệu trung gian kiểm định (đạt Tier A Parity 100%, `PSNR = inf`, `Max corner error = 0.000000 px`).
- `results/stitch_profile_v{1,2,3}.nsys-rep`: Dữ liệu profiling từ NVIDIA Nsight Systems.

### 10.2 Video thuyết trình (YouTube Unlisted)
- **Link YouTube (Unlisted, 20-30 phút):** [Video thuyết trình đồ án cuối kỳ CSC14120 - Nhóm 17 TriCore](https://youtu.be/dzL_OEtRWUw?si=iVHyPDxDQV65rRBV)
  - *Phần 1 (4-6 phút):* Tổng quan bài toán và phương pháp tiếp cận 6 giai đoạn.
  - *Phần 2 (6-9 phút):* Demo chạy trực tiếp V0, V1, V2, V3 trên Google Colab Tesla T4.
  - *Phần 3 (6-9 phút):* Phân tích kết quả benchmark 240 lượt đo, bảng speedup và profiling Nsight Systems.
  - *Phần 4 (4-6 phút):* Các tối ưu chính (Shared Memory Tiling + Halo, Descriptor Tiling, Zero-Copy Pinning và CUDA Streams) cùng bài học rút ra.

---

## 11. Hướng dẫn chạy báo cáo trên Google Colab

Toàn bộ báo cáo, bảng số liệu, biểu đồ speedup, thư viện ảnh kết quả và profiling được tích hợp trong `notebook/Group17_FinalTerm.ipynb`.

Các bước thực hiện:
1. Mở [Google Colab](https://colab.research.google.com/) và chọn GPU (**Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**).
2. Mở tệp `notebook/Group17_FinalTerm.ipynb` và chọn **Runtime $\rightarrow$ Run all** (Cell 1 tự động tải mã nguồn từ GitHub hoặc cho phép tải lên `Group17_FinalTerm.zip` nếu chạy ngoại tuyến).
3. Quá trình biên dịch `nvcc`, kiểm thử hồi quy, đối chiếu độ khớp, chạy 240 lượt benchmark, vẽ biểu đồ và profiling Nsight Systems sẽ tự chạy hoàn tất trong khoảng 10-12 phút.

---

## 12. Tài liệu tham khảo và khai báo sử dụng công cụ AI

### 12.1 Tài liệu tham khảo
1. **Harris, C., & Stephens, M. (1988).** *A combined corner and edge detector.* Alvey Vision Conference, pp. 147-151.
2. **Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010).** *BRIEF: Binary robust independent elementary features.* ECCV, pp. 778-792.
3. **Fischler, M. A., & Bolles, R. C. (1981).** *Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography.* Communications of the ACM, 24(6), 381-395.
4. **Lowe, D. G. (2004).** *Distinctive image features from scale-invariant keypoints.* IJCV, 60(2), 91-110.
5. **Hartley, R., & Zisserman, A. (2004).** *Multiple view geometry in computer vision* (2nd ed.). Cambridge University Press.
6. **Szeliski, R. (2022).** *Computer vision: algorithms and applications* (2nd ed.). Springer.
7. **NVIDIA Corporation (2024).** *CUDA C++ Programming Guide, Thrust Library và NVIDIA Nsight Systems Documentation.*
8. **Barrett, S. (stb).** *`stb_image.h` và `stb_image_write.h`* (chỉ dùng cho đọc/ghi ảnh ngoài vùng đo thời gian).

### 12.2 Khai báo sử dụng công cụ AI
Trong quá trình thực hiện đồ án, nhóm có sử dụng các công cụ AI (**ChatGPT, Claude, Gemini, GitHub Copilot**) để hỗ trợ:
- Tra cứu kỹ thuật giữ tương đồng số học giữa CPU và GPU (`--fmad=false`, khóa sắp xếp 64-bit Top-$K$ bảo toàn thứ tự phá hòa).
- Gỡ lỗi vùng biên halo trong Shared Memory, đồng bộ hóa CUDA Streams (`cudaHostRegister`, `cudaEventRecord`) và viết các script kiểm thử, đóng gói tự động (`verify_versions.py`, `final_workflow.py`).
- Trình bày tài liệu, bảng Markdown và biểu đồ trong notebook.
- **Cam kết:** Toàn bộ mã nguồn C++/CUDA, dữ liệu ảnh tự chụp và số liệu thực nghiệm trên Google Colab Tesla T4 đều do các thành viên Nhóm 17 trực tiếp kiểm chứng, nắm rõ và chịu trách nhiệm giải trình khi vấn đáp đồ án.
