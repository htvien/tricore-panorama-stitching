# TriCore Panorama Stitching
**Môn học: Lập trình song song (CSC14120)**  
**Đồ án cuối kỳ - Nhóm 17 (TriCore)**

---

## 1. Thành viên nhóm và phân công nhiệm vụ

| MSSV | Họ và Tên | Vai Trò & Giai Đoạn Đảm Nhiệm | Phạm Vi Triển Khai Chi Tiết |
| :--- | :--- | :--- | :--- |
| `23120403` | **Huỳnh Trọng Viên** | **Giai đoạn 6 & Kiến trúc CUDA** | • Tính toán biên canvas và ma trận tịnh tiến offset.<br>• Phép biến đổi ngược (Inverse Warping) và nội suy song tuyến (Bilinear Interpolation).<br>• Hòa trộn feathering dải mềm (Linear Weight Alpha Blending).<br>• Thiết kế kiến trúc tổng thể V1-V3, Dispatcher, hệ thống đo lường hiệu năng (Benchmark 240 bản ghi) và Nsight Systems profiling. |
| `23120390` | **Cao Quốc Tuấn** | **Giai đoạn 1 - 3 & Tiled Memory** | • Chuyển đổi không gian màu sang mức xám (Grayscale Luminance).<br>• Lọc mờ Gaussian 2D 5-tap tách rời (Separable Convolution).<br>• Phát hiện điểm đặc trưng Harris Corner Response & Non-Maximum Suppression (NMS 5×5, $K=2000$).<br>• Trích xuất vector đặc trưng BRIEF-like 256-bit.<br>• Thiết kế nhân CUDA Tiled Shared Memory với vùng biên Halo cho Stage 1 và Stage 2 (V2). |
| `23120347` | **Nguyễn Kim Quốc** | **Giai đoạn 4 - 5 & CUDA Streams** | • Đối sánh vector đặc trưng bằng khoảng cách Hamming kết hợp chỉ lệnh tăng tốc `__popcll`.<br>• Bộ lọc kiểm tra tỉ số Lowe (Lowe's Ratio Test $0.75$) và đối sánh chéo hai chiều (Cross-Consistency Check).<br>• Thuật toán RANSAC ước lượng Homography (2000 vòng lặp, ngưỡng 3.0 px, Direct Linear Transform SVD-free).<br>• Thiết kế cơ chế bất đồng bộ CUDA Streams đa luồng và bộ nhớ ghim Pinned Host Memory (V3). |
| `23120390` | **Cao Quốc Tuấn** | **Giai đoạn 1 - 3 & Tiled Memory** | • Chuyển đổi không gian màu sang mức xám (Grayscale Luminance).<br>• Lọc mờ Gaussian 2D 5-tap tách rời (Separable Convolution).<br>• Phát hiện điểm đặc trưng Harris Corner Response & Non-Maximum Suppression (NMS 5×5, $K=2000$).<br>• Trích xuất vector đặc trưng BRIEF-like 256-bit.<br>• Thiết kế nhân CUDA Tiled Shared Memory với vùng biên Halo cho Stage 1 và Stage 2 (V2). |
| `23120403` | **Huỳnh Trọng Viên** | **Giai đoạn 6 & Kiến trúc CUDA** | • Tính toán biên canvas và ma trận tịnh tiến offset.<br>• Phép biến đổi ngược (Inverse Warping) và nội suy song tuyến (Bilinear Interpolation).<br>• Hòa trộn feathering dải mềm (Linear Weight Alpha Blending).<br>• Thiết kế kiến trúc tổng thể V1-V3, Dispatcher, hệ thống đo lường hiệu năng (Benchmark 240 bản ghi) và Nsight Systems profiling. |

---

## 2. Tổng quan 4 phiên bản triển khai (V0 $\rightarrow$ V3)

Pipeline ghép ảnh Panorama gồm 6 giai đoạn tuần tự:
$$\text{RGB Input} \xrightarrow{\text{Stage 1}} \text{Gray + Blur} \xrightarrow{\text{Stage 2}} \text{Harris + NMS} \xrightarrow{\text{Stage 3}} \text{BRIEF} \xrightarrow{\text{Stage 4}} \text{Hamming Match} \xrightarrow{\text{Stage 5}} \text{RANSAC H} \xrightarrow{\text{Stage 6}} \text{Warp + Blend} \xrightarrow{} \text{Panorama}$$

Hệ thống được phát triển qua 4 tầng kiến trúc tối ưu hóa liên tục:

| Phiên Bản | Tên Gọi Kỹ Thuật | Đặc Điểm Kiến Trúc & Kỹ Thuật Tối Ưu Hóa | Mục Tiêu & Phạm Vi |
| :---: | :--- | :--- | :--- |
| **V0** | **Sequential CPU** | • C++17 thuần túy, đơn luồng.<br>• Bộ lọc Gauss tách rời 1D, NMS ô lưới, DLT giải ma trận giải tích không dùng thư viện ngoài.<br>• Làm mốc chuẩn tham chiếu tuyệt đối (Ground Truth Baseline). | Chuẩn hóa thuật toán & kiểm định tính đúng đắn |
| **V1** | **Basic CUDA (Global Memory)** | • Đưa trọn vẹn cả 6 giai đoạn tính toán lên GPU (Tesla T4).<br>• Truy xuất bộ nhớ Global Memory.<br>• Tăng tốc tìm kiếm Top-$K$ keypoints bằng `thrust::sort_by_key`.<br>• Tận dụng instruction intrinsic `__popcll` cho phép tính Hamming distance 256-bit trong 4 chu kỳ lệnh. | Tối ưu hóa mức độ song song cấp độ khối/luồng cơ bản |
| **V2** | **Tiled Shared Memory & Halo** | • Áp dụng kỹ thuật Tiling 2D cho các stencil không gian (Stage 1 và Stage 2) và Tiled Descriptor Matching (Stage 4).<br>• Gauss Blur 5-tap: khối $16 \times 16$ với dải viền Halo 2-px ($20 \times 20$ phần tử nạp đồng thời).<br>• Sobel $3 \times 3$: khối $16 \times 16$ với dải viền Halo 1-px ($18 \times 18$ phần tử).<br>• All-Pairs Hamming Match: nạp khối `MATCH_TILE_SIZE = 256` descriptors vào Shared Memory (cắt giảm 256 lần số lượt đọc DRAM). | Giảm thiểu băng thông bộ nhớ và hiện tượng thắt nút DRAM |
| **V3** | **Asynchronous CUDA Streams & Zero-Copy Pinning** | • Khóa trang trực tiếp không sao chép (Zero-Copy Pinning qua `cudaHostRegister`/`cudaHostUnregister`) cho vùng nhớ ảnh đầu vào/ra.<br>• Sử dụng 2 CUDA Streams độc lập (`streamA`, `streamB`) xử lý đồng thời H2D + Stage 1-3 của ảnh A và B (bỏ barrier trung gian, chỉ đồng bộ 1 lần trước Stage 4).<br>• Tái sử dụng tài nguyên GPU & Streams (`V3ResourcePool`) để triệt tiêu overhead cấp phát lặp lại. | Giảm thiểu độ trễ giao tiếp PCIe, tối đa hóa overlap H2D/Compute và tối ưu hóa tài nguyên phần cứng |

---

## 3. Cấu trúc thư mục dự án

```text
tricore-panorama-stitching/
├── src/                                  # Toàn bộ mã nguồn C++/CUDA và kịch bản lõi
│   ├── main.cu                           # Điểm nhập chương trình, phân tích CLI, dispatch table
│   ├── common.h                          # Cấu trúc dữ liệu dùng chung (Image, Keypoint, Match, Homography, StageTimes)
│   ├── versions.h                        # Nguyên mẫu hàm run_v0, run_v1, run_v2, run_v3
│   ├── cuda_utils.cuh                    # Macro kiểm tra lỗi CUDA (CHECK_CUDA_ERROR) & in thông tin phần cứng
│   ├── cuda_kernels.cuh                  # Định nghĩa và triển khai toàn bộ CUDA kernels cho 6 stages
│   ├── gpu_timer.cuh                     # Lớp đo đạc thời gian GPU bằng CUDA Events độ chính xác cao
│   ├── stb_impl.cpp                      # Triển khai thư viện STB đọc/ghi ảnh
│   ├── v0_stages.h                       # Nguyên mẫu các stage CPU V0
│   ├── v0_sequential.cpp                 # Điều phối pipeline V0 CPU tuần tự
│   ├── v0_stage1_3.cpp                   # C++ Stage 1 (Gray/Blur), Stage 2 (Harris/NMS), Stage 3 (BRIEF)
│   ├── v0_stage4_5.cpp                   # C++ Stage 4 (Hamming Match/Lowe), Stage 5 (RANSAC/DLT)
│   ├── v0_stage6.cpp                     # C++ Stage 6 (Inverse Bilinear Warp & Linear Feathering)
│   ├── v1_pipeline.cu                    # Pipeline V1: Toàn bộ 6 giai đoạn chạy trên Global Memory
│   ├── v2_pipeline.cu                    # Pipeline V2: Khối tính toán Tiled Shared Memory + Halo
│   ├── v3_pipeline.cu                    # Pipeline V3: 2 CUDA Streams bất đồng bộ + Pinned Memory
│   ├── verify_dump.h/.cpp                # Hàm trích xuất tạo tác trung gian phục vụ kiểm định vi phân
│   ├── eval_homography.h/.cpp            # Bộ thẩm định sai số Homography trên ảnh tổng hợp (Synthetic)
│   ├── scripts/
│   │   ├── verify_versions.py            # Script kiểm định vi phân tính đúng đắn giữa các phiên bản
│   │   ├── compare_projections.py        # So sánh phép chiếu phẳng (planar) vs mặt trụ (cylindrical)
│   │   └── report_visuals.py             # Công cụ trực quan hóa sơ đồ và kết quả
│   └── tests/                            # Các bài kiểm thử đơn vị C++ và kiểm thử hồi quy CLI
├── include/                              # Thư viện header-only bên thứ ba (stb_image.h, stb_image_write.h)
├── notebook/
│   ├── Group17_FinalTerm.ipynb           # BÁO CÁO THỰC NGHIỆM CHÍNH (24 cells hoàn chỉnh trên GPU Colab)
│   └── Group17_Midterm.ipynb             # Báo cáo giữa kỳ (lưu trữ đối chiếu)
├── scripts/                              # Kịch bản Python điều phối quy trình tự động
│   ├── final_workflow.py                 # Quy trình tổng thể: build, smoke test, verify và benchmark 240 records
│   ├── make_final_notebook.py            # Kịch bản sinh notebook hoàn chỉnh
│   ├── package_final.py                  # Kịch bản đóng gói nộp bài Group17_FinalTerm.zip
│   ├── fetch_stb.sh                      # Tải tự động stb_image nếu chưa có
│   └── build.sh                          # Script biên dịch nhanh trên môi trường Linux
├── data/
│   ├── benchmark/                        # 24 ảnh chuẩn: 4 bộ ảnh (bedroom, classroom, sky, challenge) x 3 độ phân giải
│   │   └── resize_manifest.csv           # Manifest ghi nhận quy trình tiền xử lý crop và resize
│   └── synthetic/                        # Ảnh nguồn và ma trận kiểm định tổng hợp
├── results/                              # Kết quả sinh tự động từ quá trình thực nghiệm
│   ├── timing_all.csv                    # Dữ liệu đo 240 lần chạy (V0-V3 x 4 bộ x 3 cỡ x 5 runs)
│   ├── stitched/                         # Ảnh Panorama kết quả
│   ├── dumps/                            # Tạo tác trung gian của các phiên bản (V0, V1, V2, V3)
│   └── stitch_profile_v3.nsys-rep        # File profiling timeline từ NVIDIA Nsight Systems
├── Makefile                              # Cấu hình biên dịch Makefile cho Linux
├── requirements.txt                      # Các thư viện phụ thuộc Python
└── README.md                             # Tài liệu hướng dẫn này
```

---

## 4. Yêu cầu môi trường & Cài đặt

- **Phần cứng**: GPU NVIDIA có Compute Capability $\ge 7.5$ (khuyến nghị Tesla T4, RTX 3060 hoặc tương đương).
- **Hệ điều hành**: Linux (Ubuntu 20.04/22.04, Google Colab) hoặc Windows 10/11.
- **Trình biên dịch**: 
  - `nvcc` đi kèm NVIDIA CUDA Toolkit 11.8+ hoặc 12.x với chuẩn C++17.
  - GCC 9+ / Clang 10+ / MSVC 2019+ (cho chế độ CPU fallback khi không có CUDA).
- **Môi trường Python**: Python 3.8+ phục vụ điều phối và vẽ đồ thị phân tích:
  ```bash
  python -m pip install -r requirements.txt
  ```

---

## 5. Hướng dẫn biên dịch

### Biên dịch toàn bộ phiên bản (CUDA V1, V2, V3 + CPU V0)

Thực hiện lệnh `nvcc` từ thư mục gốc của dự án:

```bash
nvcc -std=c++17 -O3 -Iinclude -Isrc --fmad=false -DTRICORE_CUDA_AVAILABLE=1 \
     src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
     src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
     src/eval_homography.cpp src/verify_dump.cpp \
     src/v1_pipeline.cu src/v2_pipeline.cu src/v3_pipeline.cu \
     -o stitch
```

> [!NOTE]
> Cờ `--fmad=false` được áp dụng nhằm đồng bộ độ chính xác số học dấu phẩy động giữa các phép nhân-cộng trên CPU và GPU, hỗ trợ việc đối chiếu kiểm định vi phân đạt độ chuẩn xác cao nhất.

### Biên dịch tự động bằng script hoặc Makefile
```bash
# Sử dụng Makefile
make

# Hoặc sử dụng script điều phối Python
python scripts/final_workflow.py --build-only
```

### Biên dịch dự phòng (CPU-Only Fallback khi không có GPU)
Nếu chạy trên máy tính không trang bị card đồ họa NVIDIA hoặc thiếu CUDA Toolkit:
```bash
# Trên Linux (g++)
g++ -std=c++17 -O3 -Iinclude -Isrc -DTRICORE_CUDA_AVAILABLE=0 \
    src/main.cu src/stb_impl.cpp src/v0_sequential.cpp \
    src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp \
    src/eval_homography.cpp src/verify_dump.cpp \
    -o stitch

# Trên Windows (MSVC qua Developer Command Prompt)
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /DTRICORE_CUDA_AVAILABLE=0 /TP ^
   src\main.cu src\stb_impl.cpp src\v0_sequential.cpp ^
   src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp ^
   src\eval_homography.cpp src\verify_dump.cpp /Fepstitch.exe
```

---

## 6. Hướng dẫn thực thi & Tùy chọn CLI

### Cú pháp dòng lệnh chuẩn
```bash
./stitch <ảnh_trái> <ảnh_phải> <ảnh_kết_quả> --version <0|1|2|3> [--runs N] [--projection <planar|cylindrical>] [--focal-px F] [--dump DIR]
```

### Bảng giải thích chi tiết các tham số

| Tham số | Ý nghĩa kỹ thuật | Giá trị mặc định / Lựa chọn |
| :--- | :--- | :--- |
| `<ảnh_trái>` | Đường dẫn ảnh tham chiếu A (ảnh tĩnh mốc tọa độ) | Tập tin `.jpg` hoặc `.png` |
| `<ảnh_phải>` | Đường dẫn ảnh nguồn B (ảnh cần biến đổi hình học sang A) | Tập tin `.jpg` hoặc `.png` |
| `<ảnh_kết_quả>` | Đường dẫn lưu ảnh Panorama toàn cảnh sau khi ghép | Tập tin `.jpg` hoặc `.png` |
| `--version <V>` | Chỉ định phiên bản thuật toán thực thi | `0`: CPU Baseline<br>`1`: Basic CUDA (Global)<br>`2`: Tiled Shared Memory<br>`3`: Async Streams + Pinned Memory |
| `--runs <N>` | Số lần đo benchmark lặp lại (luôn chạy 1 lần warm-up trước) | `5` (có thể chọn `1` khi kiểm tra nhanh) |
| `--projection` | Bề mặt dựng ảnh chiếu | `planar` (chiếu phẳng mặc định) hoặc `cylindrical` (chiếu mặt trụ) |
| `--focal-px <F>` | Tiêu cự tính bằng đơn vị pixel (chỉ dùng với `cylindrical`) | Mặc định bằng chiều rộng ảnh A ($W_A$) |
| `--dump <DIR>` | Xuất toàn bộ dữ liệu trung gian phục vụ kiểm định vi phân | Thư mục chỉ định (ví dụ: `results/dumps/v1`) |

### Ví dụ thực thi thực tế

1. **Chạy V3 với 5 lần đo trên độ phân giải Full HD (1920×1080)**:
   ```bash
   ./stitch data/benchmark/bedroom_left_1920.jpg \
            data/benchmark/bedroom_right_1920.jpg \
            results/stitched/bedroom_v3_1920.png \
            --version 3 --runs 5
   ```

2. **Chạy trích xuất dữ liệu trung gian (Artifact Dump) phục vụ kiểm định**:
   ```bash
   # Tạo reference dump từ V0
   ./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v0.png --version 0 --runs 1 --dump results/dumps/v0

   # Tạo test dump từ V3
   ./stitch data/benchmark/bedroom_left_1280.jpg data/benchmark/bedroom_right_1280.jpg results/stitched/demo_v3.png --version 3 --runs 1 --dump results/dumps/v3
   ```

3. **Chế độ kiểm tra sai số Homography trên ảnh tổng hợp (Synthetic Evaluation)**:
   ```bash
   ./stitch --eval-synthetic data/synthetic/source_1280.jpg src/tests/data/H_projective.txt --max-error-px 3.0 --save-synthetic results/synthetic/projective
   ```

---

## 7. Kiểm định tính đúng đắn vi phân (Verification & Parity)

Nhóm áp dụng tiêu chuẩn kiểm tra vi phân nghiêm ngặt gồm 2 bậc:
- **Tier A (Strict Bit-Exact Parity)**: Sai số tuyệt đối bằng 0 hoặc đạt giới hạn số học lý tưởng (PSNR = $\infty$, Max Difference = 0 đối với Grayscale, Blur, BRIEF descriptors; Reprojection Corner Error $\le 0.01$ px với Homography).
- **Tier B (Numerical / Algorithmic Parity)**: Sai số chấp nhận được do tính không kết hợp (non-associativity) của phép cộng dấu phẩy động song song hoặc tính ngẫu nhiên của RANSAC (Inlier overlap $\ge 90\%$, Corner Error $\le 1.0$ px).

### Thực thi kiểm định vi phân giữa các phiên bản

Sử dụng công cụ `src/scripts/verify_versions.py` để đối chiếu từng giai đoạn:

```bash
# Đối chiếu V0 (CPU) và V1 (Basic CUDA)
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v1 --ref-name V0 --test-name V1

# Đối chiếu V0 (CPU) và V2 (Shared Memory)
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v2 --ref-name V0 --test-name V2

# Đối chiếu V0 (CPU) và V3 (CUDA Streams)
python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v3 --ref-name V0 --test-name V3
```

Bảng kiểm tra tự động xác nhận toàn diện:
1. *Stage 1 (Grayscale & Gauss Blur)*: Kiểm tra kích thước và sai số pixel tối đa (Max Diff $\le 1$ trên thang 255).
2. *Stage 2 (Harris & NMS Keypoints)*: Độ chồng lấp tọa độ keypoints ($\ge 98\%$).
3. *Stage 3 (BRIEF Descriptors)*: Tỉ lệ khớp bit mô tả ($\ge 98\%$).
4. *Stage 4 (Hamming Matches)*: Tỉ lệ trùng lặp cặp đối sánh sau Lowe's ratio test ($\ge 98\%$).
5. *Stage 5 (Homography H & RANSAC Inliers)*: Sai số góc chiếu lại (Corner Error $\le 0.01$ px) và tỉ lệ inliers trùng khớp ($\ge 90\%$).

---

## 8. Quy trình Benchmark & Đánh giá hiệu năng

### Bộ dữ liệu thực nghiệm
Thực hiện trên 4 bộ ảnh đại diện cho các điều kiện quang học và độ phức tạp hình học khác nhau:
1. **`bedroom`**: Cảnh trong nhà cự ly gần, nhiều góc tường và vật thể có kết cấu bề mặt rõ nét.
2. **`classroom`**: Phòng học rộng lớn, nhiều bàn ghế với các cạnh thẳng có tính chu kỳ, đòi hỏi độ tin cậy RANSAC cao.
3. **`sky`**: Cảnh đô thị chụp từ trên cao, bầu trời đồng nhất chiếm diện tích lớn, kết cấu tập trung ở đường chân trời.
4. **`challenge`**: Cảnh sân vườn có gió chuyển động, độ sâu trường ảnh chênh lệch lớn ($\Delta Z / Z \gg 0$) gây ra hiện tượng thị sai (Motion Parallax) dùng để phân tích giới hạn thuật toán.

Mỗi bộ ảnh được chuẩn hóa tại 3 độ phân giải: **720p (1280×720)**, **1080p (1920×1080)**, và **4K (3840×2160)**.

### Tự động hóa Benchmark toàn diện (240 bản ghi)
Chạy script tích hợp điều phối toàn bộ quy trình:
```bash
python scripts/final_workflow.py
```
Script sẽ tự động:
1. Kiểm tra môi trường và biên dịch binary `stitch` bằng `nvcc`.
2. Chạy bài kiểm tra sơ bộ (Smoke Test) và trích xuất dump kiểm định vi phân V0 $\leftrightarrow$ V1, V2, V3.
3. Thu thập đủ **240 bản ghi thời gian** ($4 \text{ bộ ảnh} \times 3 \text{ độ phân giải} \times 4 \text{ phiên bản} \times 5 \text{ lượt đo}$) ghi vào `results/timing_all.csv`.
4. Xuất ảnh toàn cảnh kiểm chứng vào thư mục `results/stitched/`.

### Profiling dòng thời gian GPU với NVIDIA Nsight Systems
Để minh chứng trực quan việc gối đầu luồng dữ liệu (overlap PCIe H2D và Kernel execution) trong **Version 3**, quy trình profiling được kích hoạt bằng lệnh:

```bash
nsys profile --trace=cuda,nvtx,osrt \
             --output=results/stitch_profile_v3 \
             --force-overwrite=true \
             ./stitch data/benchmark/bedroom_left_1280.jpg \
                      data/benchmark/bedroom_right_1280.jpg \
                      results/stitched/nsys_v3.png \
                      --version 3 --runs 1

# Trích xuất thống kê định lượng
nsys stats results/stitch_profile_v3.nsys-rep
```
Bản ghi profiling xác nhận:
- Sự tồn tại đồng thời của hai luồng `streamA` và `streamB` trên timeline.
- Lệnh nạp bộ nhớ `cudaMemcpyAsync` từ Host ghim (`cudaHostAlloc`) diễn ra song song với các phép toán tính toán Grayscale/Gaussian Blur.

---

## 9. Phân tích trường hợp ngoại lệ (Failure Case Analysis)

Trong quá trình thực nghiệm, bộ ảnh **`challenge`** cố ý được đưa vào để đánh giá độ bền vững và giới hạn vật lý của mô hình hình học:
- **Nguyên nhân toán học**: Phép chiếu phẳng qua ma trận Homography 2D ($H \in \mathbb{R}^{3 \times 3}$) giả định cảnh quan sát là một mặt phẳng quang học duy nhất ($P \approx \pi$) hoặc tâm quang học của máy ảnh chỉ xoay thuần túy quanh trục quay quang học ($C_A = C_B$).
- **Hiện tượng thực tế**: Cặp ảnh `challenge` có sự dịch chuyển tịnh tiến camera thực tế ($\mathbf{t} \ne \mathbf{0}$) kết hợp với các rặng cây tiền cảnh ($Z_{\text{gần}} \approx 2\text{m}$) và tòa nhà hậu cảnh ($Z_{\text{xa}} \approx 50\text{m}$). Sự biến thiên độ sâu tương đối $\frac{\Delta Z}{Z} \gg 0$ gây ra hiện tượng **thị sai chuyển động (Motion Parallax)** và bóng ma kép (Ghosting Artifacts). Ngoài ra, cành cây đung đưa do gió vi phạm giả thiết vật thể rắn (Rigid Scene Assumption).
- **Cách xử lý trong hệ thống**: Hệ thống phát hiện số lượng inliers suy giảm hoặc sai số góc chiếu lại gia tăng, từ đó ghi nhận cảnh báo chẩn đoán trong nhật ký thực thi mà không gây đổ vỡ chương trình.

---

## 10. Kết quả Đầu ra Kỳ vọng (Expected Outputs) & Video Thuyết trình

### 10.1 Kết quả đầu ra kỳ vọng khi chạy lệnh `./stitch`
Khi thực thi lệnh ghép ảnh chuẩn, chương trình in ra thông tin thiết bị GPU, kích thước ảnh đầu vào, thông số hình học (`[Geometry] keypoints`, `matches`, `inliers`, ma trận `H`), các dòng dữ liệu `CSV,...` cho từng lượt chạy, bảng tóm tắt thời gian từng giai đoạn (`Avg`, `Min`, `Max`, `Share (%)`, `Total Kernel`, `H2D`, `D2H`, `End-to-End Total`) và lưu ảnh Panorama ra đĩa:

```text
=====================================================
 Thiết bị CUDA [0]: Tesla T4
 Khả năng tính toán (Compute Capability) : 7.5
 Số bộ đa xử lý dòng (SMs)               : 40
 Bộ nhớ toàn cục (Global Memory)          : 14912.7 MB
=====================================================
[Setup] Image A (Left)  : 1280x720 (3 ch)
[Setup] Image B (Right) : 1280x720 (3 ch)
[Setup] Benchmark target: Version 2 (V2)
[Setup] Number of runs  : 1 warm-up + 5 timed runs
[Projection] planar
[Geometry] keypoints=2000/2000 matches=105 inliers=62
[Geometry] H (B -> A): 0.35227 -0.0709012 695.825 -0.182347 0.779315 100.011 -0.000474202 -7.33882e-05 1
CSV,2,1280,720,0.3600,1.9800,0.5600,1.1200,1.9500,5.4400,7.5500,19.7500,1.1500,6.4000,11.4100,Tesla T4
[Output] Successfully written: 3216x1594
```

**Tóm tắt Tốc độ Tăng tốc (Speedup) đạt được trên NVIDIA Tesla T4 GPU:**
- **Small ($1280\times 720$):** V0 CPU = $500.89\text{ ms} \to$ V3 GPU = **$18.45\text{ ms}$** (**End-to-End Speedup = $27.15\times$**, **Kernel Speedup = $42.45\times$**).
- **Medium ($1920\times 1080$):** V0 CPU = $1049.22\text{ ms} \to$ V3 GPU = **$50.69\text{ ms}$** (**End-to-End Speedup = $20.70\times$**, **Kernel Speedup = $40.11\times$**).
- **Large ($3840\times 2160$):** V0 CPU = $3601.05\text{ ms} \to$ V3 GPU = **$144.39\text{ ms}$** (**End-to-End Speedup = $24.94\times$**, **Kernel Speedup = $62.12\times$**).

### 10.2 Liên kết Video Thuyết trình (Presentation Video - YouTube Unlisted)
- **Link YouTube (Unlisted, 20-30 phút):** [Video Thuyết Trình Đồ Án Cuối Kỳ CSC14120 - Nhóm 17 TriCore](https://youtu.be/placeholder)
  - *Phần 1 (4-6 phút):* Tổng quan bài toán ghép ảnh Panorama và phương pháp tiếp cận 6 giai đoạn.
  - *Phần 2 (6-9 phút):* Demo trực tiếp biên dịch và chạy thực nghiệm V0, V1, V2, V3 trên Google Colab Tesla T4 GPU.
  - *Phần 3 (6-9 phút):* Phân tích kết quả benchmark 240 lượt đo, bảng Speedup và timeline NVIDIA Nsight Systems.
  - *Phần 4 (4-6 phút):* Các kỹ thuật tối ưu cốt lõi (Shared Memory Tiling + Halo, Descriptor Tiling, Pinned Memory & CUDA Streams) và bài học kinh nghiệm.

---

## 11. Hướng dẫn chạy Báo cáo trên Google Colab

Toàn bộ báo cáo, biểu đồ phân tích Speedup, bảng số liệu thống kê (Mean, Std, Median, Min, Max), so sánh phép chiếu và Nsight profiling đã được tích hợp trong notebook:
`notebook/Group17_FinalTerm.ipynb`.

### Các bước thực hiện:
1. Mở [Google Colab](https://colab.research.google.com/) và kết nối với môi trường GPU (ví dụ: **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**).
2. Tải lên tệp nén **`Group17_FinalTerm.zip`** (được tạo từ `scripts/package_final.py`).
3. Mở notebook `Group17_FinalTerm.ipynb` và chọn **Runtime $\rightarrow$ Run all**.
4. Toàn bộ quy trình giải nén, biên dịch `nvcc`, smoke test, kiểm định vi phân, chạy 240 benchmark, vẽ biểu đồ phân tích và Nsight Systems sẽ tự động thực thi hoàn chỉnh trong khoảng 10-12 phút.

---

## 12. Tài liệu tham khảo học thuật & Khai báo sử dụng công cụ AI

1. **Harris, C., & Stephens, M. (1988)**. *A combined corner and edge detector*. In Alvey Vision Conference (Vol. 15, No. 50, pp. 10-5244).
2. **Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010)**. *BRIEF: Binary robust independent elementary features*. In European Conference on Computer Vision (pp. 778-792). Springer, Berlin, Heidelberg.
3. **Fischler, M. A., & Bolles, R. C. (1981)**. *Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography*. Communications of the ACM, 24(6), 381-395.
4. **Lowe, D. G. (2004)**. *Distinctive image features from scale-invariant keypoints*. International Journal of Computer Vision, 60(2), 91-110.
5. **Hartley, R., & Zisserman, A. (2004)**. *Multiple view geometry in computer vision*. Cambridge University Press.
6. **Szeliski, R. (2022)**. *Computer vision: algorithms and applications*. Springer Nature.
7. **NVIDIA Corporation (2024)**. *CUDA C++ Programming Guide & NVIDIA Nsight Systems Documentation*.
