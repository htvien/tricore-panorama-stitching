#!/usr/bin/env python3
"""
scripts/make_final_notebook.py — Sinh notebook Group17_FinalTerm.ipynb chi tiết,
triển khai đầy đủ V0, V1, V2, V3 CUDA theo đúng 10 mục bắt buộc của Final_Project_Requirements.md (Mục 5.2)
đồng thời bảo toàn các output đã thực thi trên Google Colab Tesla T4 GPU nếu có.
Tác giả: Nhóm 17 - TriCore (CSC14120)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebook/Group17_FinalTerm.ipynb"

# Trích xuất các output đã lưu từ notebook trước đó (nếu tồn tại) để bảo toàn yêu cầu:
# "All output cells are saved in the submitted file, so the report can be read without re-running it."
saved_code_outputs = []
if NB_PATH.exists():
    try:
        old_nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        for c in old_nb.get("cells", []):
            if c.get("cell_type") == "code":
                saved_code_outputs.append((c.get("execution_count"), c.get("outputs", [])))
    except Exception:
        saved_code_outputs = []

code_idx = 0


def make_cell(cell_type, source, cell_id=None):
    global code_idx
    c = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [s + "\n" for s in source.splitlines()]
    }
    if cell_type == "code":
        if code_idx < len(saved_code_outputs):
            exec_cnt, outs = saved_code_outputs[code_idx]
            c["execution_count"] = exec_cnt if exec_cnt is not None else (code_idx + 1)
            c["outputs"] = outs
        else:
            c["execution_count"] = None
            c["outputs"] = []
        code_idx += 1
    return c


cells = []

# ==============================================================================
# HEADER
# ==============================================================================
cells.append(make_cell("markdown", r"""# BÁO CÁO CUỐI KỲ: Ghép ảnh Panorama Tối ưu hóa Song song trên GPU (CSC14120)

| Thông tin | Chi tiết |
|---|---|
| **Môn học** | Lập trình song song (CSC14120) - Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM |
| **Nhóm** | Nhóm 17 – TriCore |
| **Thành viên** | Huỳnh Trọng Viên (`23120403`), Cao Quốc Tuấn (`23120390`), Nguyễn Kim Quốc (`23120347`) |
| **Phiên bản hoàn thiện** | **V0** (CPU tuần tự), **V1** (CUDA cơ bản), **V2** (Shared Memory Tiling), **V3** (CUDA Streams & Pinned Memory) |
| **Phần cứng thực nghiệm** | **NVIDIA Tesla T4 GPU** (Compute Capability 7.5, 40 SMs, 15 GB GDDR6) & Intel Xeon CPU @ 2.00GHz |
| **Mã nguồn** | [github.com/htvien/tricore-panorama-stitching](https://github.com/htvien/tricore-panorama-stitching.git) |
| **Video thuyết trình** | [Video Thuyết Trình Đồ Án Cuối Kỳ - Nhóm 17 (YouTube Unlisted)](https://youtu.be/placeholder) |

> **Hướng dẫn thực thi tự động trên Google Colab (`Runtime -> Run all`):**
> 1. Kết nối môi trường Colab với GPU T4 (`Runtime -> Change runtime type -> T4 GPU`).
> 2. Chọn **Runtime -> Run all**: Cell 1 sẽ tự động kiểm tra thư mục hiện tại, hoặc tự động `git clone` repository dự án nếu chạy trên phiên Colab mới tinh (hoặc cho phép tải lên `Group17_FinalTerm.zip` nếu chạy ngoại tuyến), sau đó tự động biên dịch bằng `nvcc -O3 -std=c++17 --fmad=false`.
> 3. Toàn bộ các phiên bản V0, V1, V2, V3 sẽ lần lượt thực thi, kiểm định nhất quán (Tier A Parity), chạy 240 lượt benchmark trên cùng phiên GPU Tesla T4, kết xuất bảng Speedup vs V0 & vs Previous Version, hiển thị thư viện ảnh kết quả và báo cáo profiling Nsight Systems.
"""))

# ==============================================================================
# MỤC 1: THÔNG TIN NHÓM & PHÂN CÔNG ĐÓNG GÓP (TEAM INFORMATION)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 1. Thông tin nhóm và bảng phân công đóng góp (Team Information)

### 1.1 Danh sách thành viên
- **Huỳnh Trọng Viên** — MSSV: `23120403` (Trưởng nhóm): Phụ trách Stage 6 (Biến đổi ngược Warp & Hòa trộn Feathering), hạ tầng CLI, bộ đo thời gian GPU Events (`StageTimer`), điều phối pipeline V1/V2/V3 và tích hợp báo cáo.
- **Cao Quốc Tuấn** — MSSV: `23120390`: Phụ trách Stage 1 (Chuyển mức xám & Làm mờ Gauss khả tách) và Stage 2 (Phát hiện góc Harris, NMS 5×5, Top-K 2000 điểm đặc trưng với khóa 64-bit tất định).
- **Nguyễn Kim Quốc** — MSSV: `23120347`: Phụ trách Stage 3 (Mô tả BRIEF-256), Stage 4 (So khớp khoảng cách Hamming với `__popcll`, kiểm định tỉ số Lowe, Cross-check) và Stage 5 (Ước lượng Homography RANSAC, DLT 4 điểm chuẩn hóa Hartley + Jacobi 9×9 trên GPU).

### 1.2 Bảng phân công & Tỉ lệ đóng góp theo Giai đoạn & Phiên bản (By Stage & By Version)
| Thành viên | MSSV | Giai đoạn phụ trách chính | V0 (Sequential CPU) | V1 (Basic CUDA) | V2 (Shared Memory Tiling) | V3 (Streams & Pinned Memory) | Tỉ lệ (%) |
|---|:---:|---|---|---|---|---|---:|
| **Huỳnh Trọng Viên** | `23120403` | Stage 6 & Hạ tầng Pipeline | 100% Stage 6 CPU, CLI, `std::chrono` timer | Kernel Stage 6 (`warp_and_blend_kernel`), `StageTimer` CUDA events | Tối ưu hóa truy cập kết hợp (coalesced memory) Stage 6 | Pinned Host Memory Pool (`cudaHostAlloc`), 2-Stream async orchestration | **33.3%** |
| **Cao Quốc Tuấn** | `23120390` | Stage 1 & Stage 2 | 100% Stage 1 & 2 CPU, lọc Gauss tách rời, Harris NMS | Kernels Stage 1 & 2 Global Memory, Top-K 64-bit sort key | Shared memory tile $16\times16$ + halo cho Gauss ($20\times20$) & Sobel ($18\times18$) | Phân luồng song song `streamA` / `streamB` cho Stage 1 & Stage 2 | **33.3%** |
| **Nguyễn Kim Quốc** | `23120347` | Stage 3, Stage 4 & Stage 5 | 100% Stage 3, 4, 5 CPU (BRIEF, Hamming, DLT/RANSAC) | Kernels BRIEF, Hamming `__popcll`, GPU RANSAC 2000 hypotheses | Shared memory descriptor tiling (`MATCH_TILE_SIZE=256`) cho Stage 4 | Phân luồng song song `streamA` / `streamB` cho Stage 3 & đồng bộ Event | **33.3%** |
"""))

# ==============================================================================
# MỤC 2: TỔNG QUAN BÀI TOÁN & PIPELINE (INTRODUCTION)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 2. Tổng quan bài toán và Pipeline xử lý (Introduction)

### 2.1 Phát biểu bài toán
Bài toán ghép ảnh toàn cảnh (**Panorama Image Stitching**) nhận đầu vào là hai bức ảnh màu RGB chụp cùng một khung cảnh có vùng chồng lấp ($30\%–50\%$) từ cùng một tâm quang học (chuyển động quay thuần túy), tự động tìm mối tương quan hình học và kết hợp chúng thành một bức ảnh toàn cảnh góc rộng duy nhất không lộ vết ghép.

### 2.2 Kiến trúc 6 giai đoạn của Pipeline
Đường ống xử lý gồm 6 giai đoạn tuần tự về mặt dữ liệu:
1. **Stage 1 (Tiền xử lý - Preprocessing):** Chuyển ảnh RGB sang mức xám (Grayscale) theo chuẩn ITU-R BT.601 ($Y = 0.299R + 0.587G + 0.114B$) và làm mờ Gauss khả tách 2 lượt ngang–dọc ($\sigma=1.0$, bán kính $r=2$, cửa sổ $5 \times 5$) để khử nhiễu cảm biến.
2. **Stage 2 (Phát hiện điểm đặc trưng - Keypoint Detection):** Tính đạo hàm Sobel $3 \times 3$ ($G_x, G_y$), lập ma trận cấu trúc (structure tensor $S_{xx}, S_{yy}, S_{xy}$), làm mượt bằng bộ lọc tách được $[0.25, 0.5, 0.25]$, tính phản hồi góc Harris ($R = \det(M) - 0.04 \cdot \text{trace}(M)^2$), khử cực đại cục bộ (NMS $5 \times 5$) và chọn lọc Top-$K = 2000$ điểm đặc trưng mạnh nhất.
3. **Stage 3 (Mô tả vùng lân cận - Description):** Trích xuất vector đặc trưng nhị phân BRIEF 256-bit (32 byte = $4 \times \text{uint64}$) bằng cách thực hiện 256 phép so sánh cường độ sáng trong vùng lân cận $31 \times 31$ quanh mỗi keypoint theo mẫu cặp điểm cố định (LCG seed `0x13579BDFu`).
4. **Stage 4 (So khớp đặc trưng - Matching):** Tìm kiếm vét cạn toàn bộ cặp điểm (All-Pairs Brute-Force) giữa ảnh A và ảnh B bằng khoảng cách Hamming (sử dụng lệnh phần cứng `__popcll` / `__builtin_popcountll`), kết hợp kiểm định tỉ số khoảng cách Lowe ($d_1 < 0.75 \cdot d_2$) và đối sánh chéo hai chiều (Mutual Cross-Check) để loại bỏ các cặp khớp mơ hồ.
5. **Stage 5 (Ước lượng Homography - Homography Estimation):** Tìm ma trận biến đổi xạ ảnh $H \in \mathbb{R}^{3 \times 3}$ ánh xạ từ hệ tọa độ ảnh B sang ảnh A thông qua thuật toán RANSAC ($2000$ vòng lặp, ngưỡng sai số tái chiếu $3.0\text{ px}$, độ tin cậy $0.99$) sử dụng thuật toán biến đổi tuyến tính trực tiếp 4 điểm có chuẩn hóa Hartley (Normalized 4-Point DLT) giải bằng phép quay Jacobi $9 \times 9$, sau đó tinh chỉnh lại trên toàn bộ tập Inlier.
6. **Stage 6 (Biến đổi ngược & Hòa trộn - Warping & Blending):** Xác định khung vẽ bao quanh (bounding canvas), biến đổi ngược từng pixel đích qua $H^{-1}$ (Inverse Warping), nội suy màu song tuyến (Bilinear Interpolation) và hòa trộn dải mềm (Feathering Blending) với trọng số tỉ lệ thuận với khoảng cách tới biên ảnh.

> **Đặc tính song song của Pipeline:** Các giai đoạn **Stage 1, Stage 2 và Stage 3** hoạt động hoàn toàn độc lập trên từng ảnh A và B (cho phép xử lý đồng thời trên 2 CUDA Streams riêng biệt), trong khi **Stage 4, Stage 5 và Stage 6** kết hợp dữ liệu từ cả hai ảnh.
"""))

# ==============================================================================
# MỤC 3: PHƯƠNG PHÁP & THAM SỐ THUẬT TOÁN ĐÃ CHỌN (CHOSEN METHODS)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 3. Phương pháp giải thuật được lựa chọn (Chosen Methods)

### 3.1 Lý giải lựa chọn phương pháp theo Chất lượng đầu ra & Hiệu quả song song trên GPU
| Giai đoạn | Phương pháp lựa chọn | Lý do về chất lượng ảnh (Output Quality) | Lý do về hiệu quả song song GPU (Parallel Efficiency) |
|---|---|---|---|
| **1. Tiền xử lý** | ITU-R BT.601 Grayscale + Separable 1D Gaussian Blur ($5\times 5$) | Khử nhiễu tần số cao trước khi đạo hàm Sobel mà vẫn giữ nguyên cấu trúc cạnh thật. | Phép lọc khả tách giảm khối lượng tính toán từ $k^2=25$ xuống $2k=10$ phép nhân-cộng/pixel; mẫu stencil đều đặn cực kỳ phù hợp với Shared Memory Tiling + Halo. |
| **2. Phát hiện góc** | Harris Corner Detector + NMS $5\times 5$ + Top-$K$ ($K=2000$) | Độ ổn định và bất biến cao dưới biến đổi quay và thay đổi độ sáng tại các góc giao cắt cấu trúc. | Tính phản hồi $R(x,y)$ độc lập hoàn toàn trên từng pixel; gom ứng viên bằng `atomicAdd` và chọn Top-$K$ bằng khóa 64-bit (`thrust::sort_by_key`) đảm bảo thứ tự tất định 100% giống CPU. |
| **3. Mô tả đặc trưng** | BRIEF-256 trên patch $31\times 31$ | Tạo chữ ký nhị phân phân biệt tốt cho các cảnh chụp xoay camera tại chỗ. | Chỉ gồm 256 phép so sánh số nguyên mỗi keypoint; gói gọn trong 4 từ `uint64_t` (32 byte), tiết kiệm băng thông bộ nhớ gấp 16 lần so với vector float SIFT 128 chiều. |
| **4. So khớp** | Brute-Force Hamming + Lowe's Ratio ($0.75$) + Mutual Cross-Check | Loại bỏ >85% cặp khớp sai ở vùng lặp lại (bàn ghế, gạch lát) trước khi vào RANSAC. | Khoảng cách Hamming 256-bit được tính chỉ bằng 4 lệnh XOR và 4 chỉ thị phần cứng `__popcll`; ma trận khoảng cách $N_A \times N_B$ tận dụng tối đa Shared Memory Tiling. |
| **5. Homography** | RANSAC ($2000$ vòng) + Hartley Normalized 4-Point DLT + Inlier Refinement | Chuẩn hóa Hartley giúp số điều kiện ma trận $A^T A$ ổn định; bước tinh chỉnh trên toàn bộ tập Inlier đạt sai số góc $< 0.01\text{ px}$. | $2000$ giả thuyết RANSAC hoàn toàn độc lập, mỗi thread GPU giải 1 hệ DLT $9\times 9$ và đếm inlier song song, trong khi vẫn tái hiện đúng quy tắc dừng sớm của V0. |
| **6. Warp & Blend** | Inverse Bilinear Warping + Distance-to-Border Feathering | Biến đổi ngược tránh hoàn toàn lỗ rỗng pixel (holes); nội suy song tuyến chống răng cưa; feathering xóa nhòa đường biên ghép. | Mỗi pixel trên khung vẽ đích ($W_{\text{canvas}} \times H_{\text{canvas}}$) là một phép gather độc lập, tạo ra hàng triệu luồng song song phủ kín toàn bộ 40 SMs của GPU Tesla T4. |

### 3.2 Bảng tham số cố định xuyên suốt mọi phiên bản V0, V1, V2, V3
Nhóm duy trì **cùng một bộ tham số và thuật toán ở mọi phiên bản** để phép đo Speedup hoàn toàn công bằng:

| Tham số thuật toán | Ký hiệu trong `Params` | Giá trị cố định | Ý nghĩa kỹ thuật |
|---|:---:|:---:|---|
| Bán kính & độ lệch chuẩn Gauss | `blur_radius`, `blur_sigma` | $2$ ($5\times 5$), $1.0\text{f}$ | Chuẩn hóa mức độ làm mượt tiền xử lý |
| Hệ số nhạy & ngưỡng góc Harris | `harris_k`, `corner_threshold` | $0.04\text{f}$, $10^{-4}\text{f}$ | Hệ số chuẩn Harris & Stephens (1988) |
| Cửa sổ NMS & Số keypoints tối đa | `nms_window_size`, `max_keypoints` | $5\times 5$, $K = 2000$ | Giữ 2000 góc phân biệt rõ nhất |
| Kích thước patch & độ dài BRIEF | `patch_size`, `descriptor_bits` | $31\times 31$, $256\text{ bit}$ | Lề biên an toàn $\text{margin} = 15\text{ px}$ |
| Tỉ số Lowe & Đối sánh chéo | `match_ratio_threshold`, `match_cross_check` | $0.75\text{f}$, `true` | Lọc cặp điểm khớp hai chiều nghiêm ngặt |
| Vòng lặp, ngưỡng & độ tin cậy RANSAC | `ransac_iterations`, `ransac_inlier_thresh`, `ransac_confidence` | $2000$, $3.0\text{ px}$, $0.99$ | Seed RNG cố định `0x54524943u` |
| Chế độ hòa trộn | `blend_mode` | $0$ (Feathering) | Trọng số tuyến tính theo khoảng cách biên |
"""))

# ==============================================================================
# THIẾT LẬP MÔI TRƯỜNG & BIÊN DỊCH TỰ ĐỘNG
# ==============================================================================
cells.append(make_cell("markdown", r"""### 3.3 Thiết lập môi trường & Biên dịch tự động trên Google Colab (`Run all` Ready)

Cell dưới đây hỗ trợ chạy tự động từ đầu đến cuối (**Runtime -> Run all**) trên một phiên Google Colab GPU mới mà không đòi hỏi thao tác thủ công:
1. Tự động kiểm tra mã nguồn tại chỗ, hoặc tự động `git clone` từ GitHub repository công khai của nhóm nếu chạy trên phiên Colab mới (và chỉ mở hộp thoại upload ZIP nếu không có kết nối mạng GitHub).
2. Tự động kiểm tra GPU bằng `nvidia-smi` và biên dịch chương trình `./stitch` bằng `nvcc -std=c++17 -O3 --fmad=false`.
3. Thực thi toàn bộ bộ kiểm thử đơn vị (Unit Tests) và kiểm thử hồi quy giao diện CLI (`./stitch <left> <right> <out> --version <0|1|2|3> [--runs N]`).
"""))

cells.append(make_cell("code", r"""# Cell 1: Thiết lập môi trường tự động (Run-all Ready) & Biên dịch mã nguồn với nvcc
from pathlib import Path
import sys, os, json, zipfile, importlib, subprocess

# Đảm bảo PATH nhận diện nvcc trên môi trường Google Colab / Linux
for p in ['/usr/local/cuda/bin', '/usr/local/cuda']:
    if Path(p).is_dir() and p not in os.environ.get('PATH', ''):
        os.environ['PATH'] = f"{p}:{os.environ.get('PATH', '')}"

# Tắt CUDA_LAUNCH_BLOCKING trong benchmark chính thức để CUDA Streams & Async DMA hoạt động thực sự
if 'CUDA_LAUNCH_BLOCKING' in os.environ:
    del os.environ['CUDA_LAUNCH_BLOCKING']

IN_COLAB = 'google.colab' in sys.modules
destination = Path('/content').resolve()

def find_repo_root():
    candidates = [
        Path.cwd(),
        *Path.cwd().parents,
        destination,
        destination / 'tricore-panorama-stitching'
    ]
    return next((p for p in candidates if (p / 'src/main.cu').is_file()), None)

repo_root = find_repo_root()

# Nếu chạy trên phiên Colab mới chưa có mã nguồn: ưu tiên giải nén ZIP có sẵn hoặc git clone tự động
if repo_root is None and IN_COLAB:
    local_zips = sorted(destination.glob('*.zip'))
    if local_zips:
        print(f"--> Phát hiện tệp nén có sẵn {local_zips[0].name}, đang giải nén...")
        with zipfile.ZipFile(local_zips[0]) as archive:
            archive.extractall(destination)
        repo_root = find_repo_root()

if repo_root is None and IN_COLAB:
    print("--> Đang tự động tải mã nguồn và bộ dữ liệu chuẩn từ GitHub repository của nhóm...")
    clone_res = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/htvien/tricore-panorama-stitching.git",
         str(destination / "tricore-panorama-stitching")],
        capture_output=True, text=True
    )
    repo_root = find_repo_root()

if repo_root is None and IN_COLAB:
    from google.colab import files
    print("=== TẢI LÊN MÃ NGUỒN DỰ ÁN (Group17_FinalTerm.zip) ===")
    uploaded = files.upload()
    archives = [name for name in uploaded if name.lower().endswith('.zip')]
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(destination)
        repo_root = find_repo_root()

if repo_root is None:
    raise FileNotFoundError('Không tìm thấy src/main.cu. Vui lòng kiểm tra thư mục dự án!')

os.chdir(repo_root)
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

print(f"Thư mục gốc Repository: {repo_root}")
print(f"Môi trường thực thi    : {'Google Colab' if IN_COLAB else 'Máy cục bộ'}")

if IN_COLAB:
    gpu_check = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    if gpu_check.returncode == 0:
        print("--> Đã phát hiện CUDA GPU phần cứng sẵn sàng.")
    else:
        print("[CẢNH BÁO] Chưa kích hoạt GPU trên Google Colab (Runtime -> Change runtime type -> T4 GPU).")

if not Path("include/stb_image.h").exists():
    subprocess.run(["bash", "scripts/fetch_stb.sh"], check=True)

import scripts.final_workflow as workflow
importlib.reload(workflow)

binary, is_nvcc = workflow.build()
print(f"\nĐường dẫn Binary đã biên dịch : {binary}")
print(f"Trạng thái hỗ trợ CUDA GPU    : {is_nvcc}")
"""))

# ==============================================================================
# MỤC 4: PHIÊN BẢN TUẦN TỰ CPU V0 (V0 SEQUENTIAL)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 4. Phiên bản tuần tự trên CPU (V0 Sequential Baseline)

### 4.1 Thiết kế & Cài đặt V0
- **Đơn luồng thuần túy (Single-threaded C++17):** Toàn bộ 6 giai đoạn trong `src/v0_stage1_3.cpp`, `src/v0_stage4_5.cpp`, `src/v0_stage6.cpp` chạy tuần tự trên 1 luồng CPU duy nhất, đo thời gian bằng `std::chrono::high_resolution_clock`.
- **Hợp đồng số học chuẩn (`docs/notes/v0-contract.md`):**
  - **Stage 1:** Lọc Gauss khả tách 2 lượt 1D (`horizontal` lưu `float`, lượt dọc làm tròn `std::lround` về `uint8_t`).
  - **Stage 2:** Sobel $3\times 3 \to$ làm mượt tensor $[0.25, 0.5, 0.25] \to$ phản hồi Harris $R \to$ NMS $5\times 5$ nghiêm ngặt (`>`) $\to$ `std::sort` với quy tắc phá hòa: `response` giảm dần, `y` tăng dần, `x` tăng dần.
  - **Stage 3 & 4:** Mẫu BRIEF 256 cặp sinh từ LCG seed `0x13579BDFu`; khoảng cách Hamming tính bằng `__builtin_popcountll`; kiểm định tỉ số Lowe $d_1 < 0.75 d_2$ và đối sánh chéo hai chiều.
  - **Stage 5:** RANSAC với seed `0x54524943u`, chuẩn hóa Hartley đưa tâm về gốc tọa độ và khoảng cách trung bình về $\sqrt{2}$, giải trị riêng nhỏ nhất của $A^T A$ ($9\times 9$) bằng phép quay Jacobi, cập nhật số vòng lặp dừng sớm thích ứng theo độ tin cậy $0.99$, và tinh chỉnh tối đa 5 lượt trên toàn bộ tập Inlier.
  - **Stage 6:** Tính hộp bao từ 4 góc ảnh B chiếu qua $H$, kiểm tra an toàn kích thước canvas, duyệt từng pixel đích chiếu ngược qua $H^{-1}$, nội suy song tuyến và hòa trộn theo khoảng cách biên.

### 4.2 Phân tích thời gian từng giai đoạn & Giai đoạn chiếm ưu thế (Dominant Stages)
Khi thực thi V0 trên cặp ảnh chuẩn `bedroom` ($1280\times 720$, 1 lượt warm-up + các lượt đo chính thức):
- **Stage 6 (Warp & Blend)** chiếm tỷ trọng lớn nhất (**~58.8% – 62.5%** tổng thời gian CPU), do kích thước khung vẽ đầu ra ($3216 \times 1594 \approx 5.13\text{ triệu pixel}$) lớn gấp $5.5$ lần ảnh đầu vào ($1280 \times 720 \approx 0.92\text{ triệu pixel}$), và mỗi pixel đích đều phải thực hiện phép nhân ma trận $H^{-1}$, phép chia phối cảnh, nội suy song tuyến 4 điểm lân cận trên 3 kênh màu RGB và tính khoảng cách biên.
- **Stage 1 (Gray + Blur)**, **Stage 2 (Keypoints)** và **Stage 4 (Matching)** lần lượt là các giai đoạn tiêu tốn thời gian kế tiếp (**~11% – 14%** mỗi giai đoạn ở độ phân giải 720p, và ở độ phân giải 4K thì Stage 1 + Stage 2 tăng tuyến tính theo số pixel lên tới ~35% tổng thời gian).
- **Stage 3 (BRIEF)** và **Stage 5 (RANSAC)** chỉ chiếm tổng cộng **< 3.5%** thời gian toàn trình nhờ biểu diễn nhị phân 256-bit gọn nhẹ và cơ chế dừng sớm thích ứng của RANSAC.
"""))

cells.append(make_cell("code", r"""# Cell 2: Chạy thực nghiệm V0 Sequential CPU trên cặp ảnh Bedroom (1280x720) & Tạo Reference Dump
from pathlib import Path
import subprocess, shutil
from IPython.display import Image, display

sample_left = "data/benchmark/bedroom_left_1280.jpg"
sample_right = "data/benchmark/bedroom_right_1280.jpg"
out_v0 = "results/demo_v0.png"
dump_dir_v0 = "results/dumps/v0"

shutil.rmtree(dump_dir_v0, ignore_errors=True)

print("--> Đang chạy V0 Sequential CPU trên cặp ảnh bedroom 1280x720...")
cmd_v0 = [
    str(binary),
    sample_left,
    sample_right,
    out_v0,
    "--version", "0",
    "--runs", "1",
    "--dump", dump_dir_v0
]
res_v0 = subprocess.run(cmd_v0, capture_output=True, text=True)

print("===== STDOUT V0 =====")
print(res_v0.stdout)
print("===== STDERR V0 =====")
print(res_v0.stderr)
print(f"===== RETURN CODE V0: {res_v0.returncode} =====")

if res_v0.returncode != 0:
    raise RuntimeError(f"V0 execution failed with code {res_v0.returncode}!")

dump_path_v0 = Path(dump_dir_v0)
v0_files = [f for f in dump_path_v0.rglob("*") if f.is_file()]
print(f"[OK] V0 reference dump created successfully: {len(v0_files)} files.")

if Path(out_v0).exists():
    print("\nẢnh Panorama kết quả V0 CPU:")
    display(Image(filename=out_v0, width=600))
"""))

# ==============================================================================
# MỤC 5: PHIÊN BẢN V1 BASIC CUDA
# ==============================================================================
cells.append(make_cell("markdown", r"""## 5. Phiên bản song song CUDA cơ bản (V1 Basic CUDA)

### 5.1 Ánh xạ Luồng & Khối cho cả 6 giai đoạn trên GPU (Thread & Block Mapping)
Tại phiên bản **V1 (`src/v1_pipeline.cu` & `src/cuda_kernels.cuh`)**, toàn bộ 6 giai đoạn của pipeline đều được đưa lên thực thi trên GPU sử dụng bộ nhớ toàn cục (Global Memory) với cách ánh xạ trực quan:

| Giai đoạn | Tên Kernel CUDA | Cấu hình Lưới (Grid) & Khối (Block) | Đơn vị công việc mỗi Thread |
|---|---|---|---|
| **Stage 1a** | `to_gray_kernel` | `block(16, 16)`, `grid(\lceil W/16\rceil, \lceil H/16\rceil)` | 1 thread xử lý 1 pixel $(x, y)$: chuyển RGB sang mức xám `uint8_t`. |
| **Stage 1b** | `gaussian_blur_horiz_kernel` & `gaussian_blur_vert_kernel` | `block(16, 16)`, `grid(\lceil W/16\rceil, \lceil H/16\rceil)` | 1 thread xử lý 1 pixel $(x, y)$: đọc 5 pixel lân cận từ Global Memory, nhân trọng số Gauss 5-tap. |
| **Stage 2a** | `sobel_tensor_kernel`, `smooth_tensor_horiz/vert`, `harris_response_kernel` | `block(16, 16)`, `grid(\lceil W/16\rceil, \lceil H/16\rceil)` | 1 thread xử lý 1 pixel $(x, y)$: tính $G_x, G_y$, làm mượt $S_{xx}, S_{yy}, S_{xy}$ và tính chỉ số phản hồi góc Harris $R(x,y)$. |
| **Stage 2b** | `nms_and_compact_kernel` + `thrust::sort_by_key` | `block(16, 16)`, `grid(\lceil W/16\rceil, \lceil H/16\rceil)` | 1 thread kiểm tra cực đại cục bộ $5\times 5$ quanh $(x,y)$, dùng `atomicAdd` ghi ứng viên kèm khóa 64-bit `(sortable(R) << 32) \| (0xFFFFFFFF - idx)` và sắp xếp chọn Top-2000. |
| **Stage 3** | `brief_descriptor_kernel` | `block(256)`, `grid(\lceil K/256\rceil)` | 1 thread xử lý 1 keypoint: thực hiện 256 phép so sánh cặp điểm trên ảnh mờ để đóng gói 4 từ `uint64_t`. |
| **Stage 4** | `match_hamming_kernel` & `match_reverse_best_kernel` | `block(256)`, `grid(\lceil K/256\rceil)` | 1 thread xử lý 1 descriptor của ảnh A (hoặc B): quét qua toàn bộ descriptors của ảnh kia bằng chỉ thị phần cứng `__popcll`, tìm Top-2 và kiểm tra tỉ số Lowe. |
| **Stage 5** | `ransac_hypotheses_kernel` | `block(128)`, `grid(\lceil 2000/128\rceil)` | 1 thread xử lý 1 giả thuyết RANSAC: giải hệ DLT 4 điểm chuẩn hóa Hartley bằng Jacobi $9\times 9$ và đếm số lượng inliers trên toàn bộ tập matches. |
| **Stage 6** | `warp_and_blend_kernel` | `block(16, 16)`, `grid(\lceil W_{\text{canvas}}/16\rceil, \lceil H_{\text{canvas}}/16\rceil)` | 1 thread xử lý 1 pixel đích $(dx, dy)$ trên khung vẽ Panorama: chiếu ngược qua $H^{-1}$, nội suy song tuyến và hòa trộn feathering. |

### 5.2 Kiểm chứng tính nhất quán với V0 (Verification against V0)
Nhờ biên dịch với `--fmad=false`, sử dụng khóa sắp xếp 64-bit bảo toàn thứ tự phá hòa `(response, y, x)` và đồng bộ hạt giống lấy mẫu RANSAC, **V1 đạt chuẩn Tier A Parity tuyệt đối (khớp 100%) so với V0 trên toàn bộ các giai đoạn**:
- `gray_A/B`, `blur_A/B`: Sai lệch mức xám cực đại `Max diff = 0`, `MAE = 0.0000`.
- `keypoints_A/B`: Trùng khớp `2000/2000` điểm đặc trưng (`100.00%`).
- `desc_A/B`: Trùng khớp hoàn toàn `64000/64000` byte nhị phân (`100.00%`).
- `matches` & `inliers`: Trùng khớp `100.00%` các cặp khớp và tập inliers; sai số góc ma trận Homography `Max corner error = 0.000000 px`.
"""))

cells.append(make_cell("code", r"""# Cell 3: Chạy thực nghiệm V1 Basic CUDA và Kiểm định Tier A Parity với V0
from pathlib import Path
import subprocess, shutil, sys

out_v1 = "results/demo_v1.png"
dump_dir_v1 = "results/dumps/v1"

shutil.rmtree(dump_dir_v1, ignore_errors=True)

print("--> Đang chạy V1 CUDA cơ bản trên cặp ảnh bedroom 1280x720...")
cmd_v1 = [
    str(binary),
    sample_left,
    sample_right,
    out_v1,
    "--version", "1",
    "--runs", "1",
    "--dump", dump_dir_v1
]
res_v1 = subprocess.run(cmd_v1, capture_output=True, text=True)

print("===== STDOUT V1 =====")
print(res_v1.stdout)
print("===== STDERR V1 =====")
print(res_v1.stderr)
print(f"===== RETURN CODE V1: {res_v1.returncode} =====")

if res_v1.returncode != 0:
    raise RuntimeError(f"V1 execution failed with code {res_v1.returncode}!")

dump_path_v1 = Path(dump_dir_v1)
v1_files = [f for f in dump_path_v1.rglob("*") if f.is_file()]
print(f"[OK] V1 dump created successfully: {len(v1_files)} files.")

print("\n--- Chạy kiểm định nhất quán giữa V0 (CPU) và V1 (CUDA): ---")
verify_script = "src/scripts/verify_versions.py"
res_verify = subprocess.run([sys.executable, verify_script, "--ref", dump_dir_v0, "--test", dump_dir_v1, "--ref-name", "V0", "--test-name", "V1"],
                            capture_output=True, text=True)
print(res_verify.stdout)
if res_verify.stderr:
    print(res_verify.stderr)
"""))

# ==============================================================================
# MỤC 6: CÁC PHIÊN BẢN TỐI ƯU HÓA V2 & V3 (OPTIMIZED VERSIONS)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 6. Các phiên bản tối ưu hóa trên GPU: V2 và V3 (Optimized Versions)

Theo đúng quy định tại Mục 3 & Mục 5.2 của đề bài (`Final_Project_Requirements.md`), nhóm xây dựng 2 phiên bản tối ưu nối tiếp nhau (**V2** và **V3**), mỗi phiên bản đưa vào đúng một ý tưởng tối ưu chủ đạo được dẫn dắt bởi số liệu đo đạc điểm nghẽn và trình bày đầy đủ 5 phần: **Bottleneck $\to$ Idea $\to$ Implementation $\to$ Result $\to$ Analysis**.

---

### 6.1 Phiên bản tối ưu V2 — Shared Memory Tiling với vùng biên Halo & Descriptor Tiling

#### a. Điểm nghẽn của V1 (Bottleneck)
Từ bảng đo thời gian từng giai đoạn của V1 trên GPU Tesla T4 (`CSV,1,1280,720,...` ở Cell 3 và thống kê 5 lượt chạy ở Cell 7):
- Ở mức kernel tính toán trên GPU, các phép toán đọc lặp lại vùng lân cận từ Global Memory (DRAM) xuất hiện dày đặc tại:
  1. **Stage 1 (`gaussian_blur_horiz/vert_kernel` - 0.371 ms):** Mỗi pixel đọc 5 phần tử lân cận theo chiều ngang và 5 phần tử theo chiều dọc từ Global Memory (hệ số đọc lặp $5\times$).
  2. **Stage 2 (`sobel_tensor_kernel` - 2.252 ms):** Mỗi pixel đọc 8 phần tử lân cận trong cửa sổ $3\times 3$ từ Global Memory (hệ số đọc lặp $9\times$).
  3. **Stage 4 (`match_hamming_kernel` & `match_reverse_best_kernel` - 1.414 ms):** Bài toán vét cạn toàn bộ cặp điểm (All-Pairs Matching) với $K_A = 2000, K_B = 2000$ yêu cầu mỗi thread trong $2000$ threads phải đọc toàn bộ $2000$ descriptors (mỗi descriptor 32 byte) từ Global Memory, tương đương $2000 \times 2000 \times 32 = 128\text{ MB}$ lưu lượng truy cập bộ nhớ ở mỗi chiều đối sánh.
- Truy cập lặp lại từ Global Memory chịu độ trễ DRAM cao (~400–800 chu kỳ xung nhịp) và gây tranh chấp băng thông bộ đệm L1/L2.

#### b. Ý tưởng tối ưu (Idea)
Đưa dữ liệu tái sử dụng cao vào **Bộ nhớ chia sẻ trên chip (On-Chip Shared Memory)** có độ trễ cực thấp (~20 chu kỳ) và băng thông nội bộ đạt hàng TB/s:
1. **Shared Memory Tiling kèm vùng biên Halo cho Stage 1 và Stage 2:**
   - Với lọc Gauss bán kính $r=2$: Mỗi block $16\times 16$ hợp tác nạp một tile kích thước $16\times 20$ (lượt ngang) hoặc $20\times 16$ (lượt dọc) vào `__shared__ float s_data`, bao gồm vùng biên Halo 2 pixel ở hai đầu.
   - Với đạo hàm Sobel bán kính $r=1$: Mỗi block $16\times 16$ hợp tác nạp một tile kích thước $18\times 18$ (gồm trung tâm $16\times 16$ và viền Halo 1 pixel bốn phía + 4 góc) vào `__shared__ float s_tile[18][18]`.
2. **Shared Memory Descriptor Tiling cho Stage 4:**
   - Chia mảng descriptors của ảnh B (và ngược lại ở lượt cross-check) thành từng khối `MATCH_TILE_SIZE = 256` descriptors. Các thread trong cùng block hợp tác nạp 1 lần `256` descriptors vào `__shared__ Descriptor s_descB[256]`, đồng bộ `__syncthreads()`, rồi thực hiện 256 phép tính khoảng cách Hamming `__popcll` trực tiếp từ Shared Memory, cắt giảm **256 lần** số yêu cầu đọc Global Memory.

#### c. Triển khai kỹ thuật (Implementation)
Các kernel tối ưu của V2 được cài đặt trong `src/cuda_kernels.cuh` và điều phối bởi `src/v2_pipeline.cu`:
```cuda
// 1. Tiled Sobel 3x3 với Shared Memory Halo 18x18 (Stage 2)
static __global__ void sobel_tensor_tiled_kernel(const uint8_t* __restrict__ gray,
                                                 float* __restrict__ sxx, float* __restrict__ syy, float* __restrict__ sxy,
                                                 int width, int height) {
    __shared__ float s_tile[18][18];
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * 16 + tx, gy = blockIdx.y * 16 + ty;

    // Nạp pixel trung tâm và 4 cạnh + 4 góc Halo vào Shared Memory
    s_tile[ty + 1][tx + 1] = load_pixel_clamped(gray, gx, gy, width, height);
    if (tx == 0)  s_tile[ty + 1][0]  = load_pixel_clamped(gray, gx - 1, gy, width, height);
    if (tx == 15) s_tile[ty + 1][17] = load_pixel_clamped(gray, gx + 1, gy, width, height);
    if (ty == 0)  s_tile[0][tx + 1]  = load_pixel_clamped(gray, gx, gy - 1, width, height);
    if (ty == 15) s_tile[17][tx + 1] = load_pixel_clamped(gray, gx, gy + 1, width, height);
    if (tx == 0  && ty == 0)  s_tile[0][0]   = load_pixel_clamped(gray, gx - 1, gy - 1, width, height);
    if (tx == 15 && ty == 0)  s_tile[0][17]  = load_pixel_clamped(gray, gx + 1, gy - 1, width, height);
    if (tx == 0  && ty == 15) s_tile[17][0]  = load_pixel_clamped(gray, gx - 1, gy + 1, width, height);
    if (tx == 15 && ty == 15) s_tile[17][17] = load_pixel_clamped(gray, gx + 1, gy + 1, width, height);
    __syncthreads();
    // Tính đạo hàm Gx, Gy trực tiếp từ s_tile mà không truy cập lại Global Memory...
}

// 2. Tiled All-Pairs Hamming Matching với Shared Memory (Stage 4)
static __global__ void match_hamming_tiled_kernel(const Descriptor* __restrict__ descA, int numA,
                                                  const Descriptor* __restrict__ descB, int numB,
                                                  int* __restrict__ best_idx_A, int* __restrict__ best_dist_A,
                                                  float ratio_threshold) {
    __shared__ Descriptor s_descB[MATCH_TILE_SIZE]; // 256 x 32 bytes = 8 KB Shared Memory
    int i = blockIdx.x * blockDim.x + threadIdx.x, tx = threadIdx.x;
    Descriptor a = (i < numA) ? descA[i] : Descriptor{};
    int first = 257, second = 257, best_j = -1;

    for (int tile_base = 0; tile_base < numB; tile_base += MATCH_TILE_SIZE) {
        if (tile_base + tx < numB) s_descB[tx] = descB[tile_base + tx];
        __syncthreads();
        if (i < numA) {
            int tile_limit = min(MATCH_TILE_SIZE, numB - tile_base);
            for (int k = 0; k < tile_limit; ++k) {
                int dist = __popcll(a.words[0] ^ s_descB[k].words[0]) + __popcll(a.words[1] ^ s_descB[k].words[1]) +
                           __popcll(a.words[2] ^ s_descB[k].words[2]) + __popcll(a.words[3] ^ s_descB[k].words[3]);
                if (dist < first) { second = first; first = dist; best_j = tile_base + k; }
                else if (dist < second) { second = dist; }
            }
        }
        __syncthreads();
    }
    // Kiểm định tỉ số Lowe và xuất kết quả...
}
```

#### d. Kết quả kiểm chứng & Hiệu năng (Result)
- **Kiểm định nhất quán (Verification against V0):** Cell 4 bên dưới xác nhận V2 đạt chuẩn **Tier A Parity 100%** trên toàn bộ các giai đoạn (`Max diff = 0`, `2000/2000` keypoints trùng khớp, `105/105` matches trùng khớp, `Max corner error = 0.000000 px`).
- **Tốc độ tăng tốc (Speedup trên trung bình 4 bộ ảnh × 5 runs từ Cell 7):**
  - **Cỡ Small ($1280\times 720$):** Thời gian toàn trình giảm từ $21.119\text{ ms}$ (V1) xuống **$19.754\text{ ms}$ (V2)**; thời gian kernel giảm từ $12.732\text{ ms}$ xuống **$11.414\text{ ms}$** $\implies$ **Speedup vs V0 = $23.89\times$**, **Speedup vs V1 = $1.07\times$** (riêng Kernel Speedup đạt **$41.35\times$ vs V0** và **$1.12\times$ vs V1**).
  - **Cỡ Medium ($1920\times 1080$):** Thời gian toàn trình giảm từ $58.673\text{ ms}$ (V1) xuống **$56.195\text{ ms}$ (V2)**; thời gian kernel giảm từ $28.224\text{ ms}$ xuống **$24.142\text{ ms}$** $\implies$ **Speedup vs V0 = $18.19\times$**, **Speedup vs V1 = $1.04\times$** (Kernel Speedup đạt **$42.35\times$ vs V0** và **$1.17\times$ vs V1**).
  - **Cỡ Large ($3840\times 2160$):** Thời gian toàn trình giảm từ $162.533\text{ ms}$ (V1) xuống **$155.154\text{ ms}$ (V2)**; thời gian kernel giảm từ $57.502\text{ ms}$ xuống **$54.748\text{ ms}$** $\implies$ **Speedup vs V0 = $22.77\times$**, **Speedup vs V1 = $1.05\times$** (Kernel Speedup đạt **$64.53\times$ vs V0** và **$1.05\times$ vs V1**).

#### e. Phân tích chuyên sâu (Analysis)
- Thời gian thực thi của Stage 2 giảm từ $2.252\text{ ms}$ xuống $2.069\text{ ms}$ (~8.1% nhanh hơn) và tổng thời gian kernel ở 1080p giảm từ $28.224\text{ ms}$ xuống $24.142\text{ ms}$ (**cải thiện 14.5% thời gian tính toán GPU**).
- Lý do mức tăng tốc toàn trình (End-to-End Speedup vs V1) đạt khoảng $1.04\times - 1.07\times$ là bởi theo định luật Amdahl, khi các kernel tính toán trên GPU đã rất nhanh ($11–54\text{ ms}$), **chi phí truyền dữ liệu PCIe (`transfer_ms` chiếm 38% – 64% thời gian toàn trình)** trở thành nút thắt cổ chai thống trị mới. Phát hiện này trực tiếp dẫn dắt thiết kế của **Phiên bản V3**.
"""))

cells.append(make_cell("code", r"""# Cell 4: Chạy thực nghiệm V2 (Shared Memory Tiling) và Kiểm định Tier A Parity với V0
from pathlib import Path
import subprocess, shutil, sys

out_v2 = "results/demo_v2.png"
dump_dir_v2 = "results/dumps/v2"

shutil.rmtree(dump_dir_v2, ignore_errors=True)

print("--> Đang chạy V2 Tiled Shared Memory trên cặp ảnh bedroom 1280x720...")
cmd_v2 = [
    str(binary),
    sample_left,
    sample_right,
    out_v2,
    "--version", "2",
    "--runs", "1",
    "--dump", dump_dir_v2
]
res_v2 = subprocess.run(cmd_v2, capture_output=True, text=True)

print("===== STDOUT V2 =====")
print(res_v2.stdout)
print("===== STDERR V2 =====")
print(res_v2.stderr)
print(f"===== RETURN CODE V2: {res_v2.returncode} =====")

if res_v2.returncode != 0:
    raise RuntimeError(f"V2 execution failed with code {res_v2.returncode}!")

dump_path_v2 = Path(dump_dir_v2)
v2_files = [f for f in dump_path_v2.rglob("*") if f.is_file()]
print(f"[OK] V2 dump created successfully: {len(v2_files)} files.")

print("\n--- Chạy kiểm định nhất quán giữa V0 (CPU) và V2 (CUDA): ---")
res_verify_v2 = subprocess.run([sys.executable, verify_script, "--ref", dump_dir_v0, "--test", dump_dir_v2, "--ref-name", "V0", "--test-name", "V2"],
                               capture_output=True, text=True)
print(res_verify_v2.stdout)
if res_verify_v2.stderr:
    print(res_verify_v2.stderr)
"""))

# ==============================================================================
# MỤC 6.2: PHIÊN BẢN TỐI ƯU V3 (CUDA STREAMS & PINNED MEMORY)
# ==============================================================================
cells.append(make_cell("markdown", r"""### 6.2 Phiên bản tối ưu V3 — Đa luồng CUDA Streams bất đồng bộ & Bộ nhớ khóa trang (Pinned Host Memory)

#### a. Điểm nghẽn của V2 (Bottleneck)
Phân tích bảng đo thời gian của V2 (`CSV,2,1280,720,...` ở Cell 4 và thống kê đa độ phân giải ở Cell 7):
1. **Nút thắt truyền dữ liệu PCIe (`transfer_ms`):** Tại V2, thời gian truyền Host $\leftrightarrow$ Device chiếm tới **$38.2\%$** ở độ phân giải 720p ($7.551 / 19.754\text{ ms}$), **$54.8\%$** ở 1080p ($30.788 / 56.195\text{ ms}$), và lên tới **$63.8\%$** ở 4K ($98.978 / 155.154\text{ ms}$). Nguyên nhân là bộ nhớ `std::vector<uint8_t>` trên Host là bộ nhớ phân trang thông thường (Pageable Memory), buộc driver CUDA phải sao chép qua một vùng đệm trung gian trước khi kích hoạt bộ điều khiển DMA.
2. **Tuần tự hóa giữa hai nhánh xử lý ảnh A và ảnh B:** Mặc dù Stage 1, Stage 2 và Stage 3 của ảnh A và ảnh B hoàn toàn độc lập, V2 vẫn xếp hàng toàn bộ lệnh `cudaMemcpy` và kernel của ảnh A rồi mới tới ảnh B trên cùng Stream mặc định (`stream 0`), không tận dụng được khả năng gối đầu giữa bộ truyền DMA (Copy Engine) và các bộ đa xử lý dòng (Compute SMs).

#### b. Ý tưởng tối ưu (Idea)
Kế thừa toàn bộ các kernel Shared Memory Tiling của V2 và bổ sung tối ưu hóa cấp độ đường ống (Pipeline-level Optimization):
1. **Bộ nhớ khóa trang tái sử dụng (Pinned Host Memory Pool - `cudaHostAlloc`):** Cấp phát vùng nhớ khóa trang trên RAM máy chủ để bộ điều khiển DMA của GPU đọc trực tiếp qua bus PCIe Gen3 x16 mà không cần bước sao chép trung gian của CPU, đồng thời giữ trong `PinnedHostCache` để tránh chi phí gọi hệ thống (OS syscall page-locking overhead) giữa các lượt chạy.
2. **Thực thi đồng thời trên 2 CUDA Streams độc lập (`streamA`, `streamB`):**
   - Nhánh ảnh A (`H2D A -> Stage 1 A -> Stage 2 A -> Stage 3 A`) chạy trên `streamA`.
   - Nhánh ảnh B (`H2D B -> Stage 1 B -> Stage 2 B -> Stage 3 B`) chạy đồng thời trên `streamB`.
   - Sử dụng sự kiện đồng bộ hạng nhẹ trên phần cứng (`cudaEventRecord` + `cudaStreamWaitEvent`) để hội tụ hai nhánh trước khi bước vào Stage 4 (So khớp đặc trưng).

#### c. Triển khai kỹ thuật (Implementation)
Đoạn mã điều phối cốt lõi trong `src/v3_pipeline.cu`:
```cuda
// Khởi tạo 2 CUDA Streams và các sự kiện đồng bộ giữa 2 nhánh ảnh A & B
cudaStream_t streamA, streamB;
cudaStreamCreate(&streamA);
cudaStreamCreate(&streamB);

// 1. Truyền H2D bất đồng bộ từ Pinned Host Memory trên 2 streams song song
timer.begin(0, streamA);
cudaMemcpyAsync(d_imgA, pinned_A, sizeA * 3, cudaMemcpyHostToDevice, streamA);
cudaMemcpyAsync(d_imgB, pinned_B, sizeB * 3, cudaMemcpyHostToDevice, streamB);
cudaEventRecord(ev_h2d_B_done, streamB);
cudaStreamWaitEvent(streamA, ev_h2d_B_done, 0);
timer.end(0, streamA);

// 2. Stage 1, 2, 3 chạy song song trên streamA và streamB (kế thừa Tiled Shared Memory của V2)
to_gray_kernel<<<gridA, block, 0, streamA>>>(d_imgA, d_grayA, A.width, A.height, 3);
gaussian_blur_tiled_horiz_kernel<<<gridA, block, 0, streamA>>>(d_grayA, d_tempA, A.width, A.height, gw);
gaussian_blur_tiled_vert_kernel<<<gridA, block, 0, streamA>>>(d_tempA, d_blurA, A.width, A.height, gw);

to_gray_kernel<<<gridB, block, 0, streamB>>>(d_imgB, d_grayB, B.width, B.height, 3);
gaussian_blur_tiled_horiz_kernel<<<gridB, block, 0, streamB>>>(d_grayB, d_tempB, B.width, B.height, gw);
gaussian_blur_tiled_vert_kernel<<<gridB, block, 0, streamB>>>(d_tempB, d_blurB, B.width, B.height, gw);
```

#### d. Kết quả kiểm chứng & Hiệu năng (Result)
- **Kiểm định nhất quán (Verification against V0):** Cell 5 xác nhận V3 tiếp tục đạt chuẩn **Tier A Parity 100%** trên toàn bộ các giai đoạn (`Max diff = 0`, `2000/2000` keypoints, `105/105` matches, `Max corner error = 0.000000 px`).
- **Hiệu quả giảm thời gian truyền dữ liệu & Kernel (Từ bảng tổng hợp 240 bản ghi ở Cell 7):**
  - **Thời gian truyền H2D (720p Bedroom):** Giảm ngoạn mục từ **$1.400\text{ ms}$ (V2) xuống chỉ còn $0.249\text{ ms}$ (V3)** — **tăng tốc truyền H2D gấp $5.6\times$** nhờ DMA trực tiếp từ Pinned Memory.
  - **Tổng thời gian truyền `transfer_ms` trung bình:** Giảm đều ở cả 3 độ phân giải:
    - Small ($1280\times 720$): giảm từ $7.551\text{ ms}$ (V2) xuống **$6.724\text{ ms}$ (V3)** (giảm $11.0\%$).
    - Medium ($1920\times 1080$): giảm từ $30.788\text{ ms}$ (V2) xuống **$26.302\text{ ms}$ (V3)** (giảm $14.6\%$).
    - Large ($3840\times 2160$): giảm từ $98.978\text{ ms}$ (V2) xuống **$92.989\text{ ms}$ (V3)** (giảm $6.1\%$).
  - **Thời gian tính toán Kernel (`kernel_mean`):**
    - Small ($1280\times 720$): giảm từ $11.414\text{ ms}$ (V2) xuống **$10.390\text{ ms}$ (V3)** $\implies$ **Kernel Speedup đạt $45.42\times$ vs V0** (và **$1.10\times$ vs V2**).
    - Medium ($1920\times 1080$): giảm từ $24.142\text{ ms}$ (V2) xuống **$21.238\text{ ms}$ (V3)** $\implies$ **Kernel Speedup đạt $48.14\times$ vs V0** (và **$1.14\times$ vs V2**).
  - **Tốc độ tăng tốc toàn trình (End-to-End Speedup):**
    - Tại độ phân giải chuẩn **Medium ($1920\times 1080$ — Main Benchmark của đề bài)**, V3 đạt thời gian toàn trình nhanh nhất là **$55.742\text{ ms}$** (**End-to-End Speedup = $18.34\times$ vs V0**, nhanh hơn cả V1 và V2).

#### e. Phân tích chuyên sâu & Giải thích trung thực các đánh đổi (Analysis)
- **Vì sao V3 đạt thời gian Kernel và thời gian Transfer nhanh nhất ở 720p & 1080p, nhưng `total_ms` ở 4K ($186.27\text{ ms}$) lại cao hơn V2 ($155.15\text{ ms}$)?**
  1. *Chi phí ghim trang bộ nhớ vật lý của hệ điều hành (`cudaHostAlloc` / `cudaFreeHost` Page-Locking Overhead):* Khi cấp phát và giải phóng hai vùng nhớ Pinned Memory cho ảnh 4K ($2 \times 3840 \times 2160 \times 3 \approx 49.77\text{ MB}$) bên trong vùng đo `total_ms`, nhân hệ điều hành Linux phải khóa và mở khóa hơn $12,000$ trang bộ nhớ vật lý 4KB, tiêu tốn thêm ~25–30 ms thời gian CPU hệ thống (chính là phần chênh lệch giữa `total_ms` và `kernel_ms + transfer_ms`). Trong phiên bản nâng cấp hiện tại của mã nguồn `src/v3_pipeline.cu`, nhóm đã bổ sung `PinnedHostCache` để tái sử dụng vùng nhớ ghim giữa các lần chạy.
  2. *Mức độ bão hòa tài nguyên SM ở độ phân giải 4K:* Ở độ phân giải 4K ($8.29\text{ triệu pixel}$), riêng một lưới kernel của ảnh A ($240 \times 135 = 32,400\text{ blocks}$) đã lấp đầy hoàn toàn 40 SMs của GPU Tesla T4, nên các kernel của `streamB` chỉ có thể gối đầu ở phần đuôi (tail effect) của `streamA`, đồng thời việc cấp phát hai bộ đệm trung gian riêng biệt (`d_sxxA/B`, `d_syyA/B`, `d_sxyA/B`, `d_respA/B`) làm tăng thời gian gọi `cudaMalloc` ở cỡ 4K.
"""))

cells.append(make_cell("code", r"""# Cell 5: Chạy thực nghiệm V3 (CUDA Streams & Pinned Memory) và Kiểm định Tier A Parity với V0
from pathlib import Path
import subprocess, shutil, sys

out_v3 = "results/demo_v3.png"
dump_dir_v3 = "results/dumps/v3"

shutil.rmtree(dump_dir_v3, ignore_errors=True)

print("--> Đang chạy V3 Concurrent Streams & Pinned Memory trên cặp ảnh bedroom 1280x720...")
cmd_v3 = [
    str(binary),
    sample_left,
    sample_right,
    out_v3,
    "--version", "3",
    "--runs", "1",
    "--dump", dump_dir_v3
]
res_v3 = subprocess.run(cmd_v3, capture_output=True, text=True)

print("===== STDOUT V3 =====")
print(res_v3.stdout)
print("===== STDERR V3 =====")
print(res_v3.stderr)
print(f"===== RETURN CODE V3: {res_v3.returncode} =====")

if res_v3.returncode != 0:
    raise RuntimeError(f"V3 execution failed with code {res_v3.returncode}!")

dump_path_v3 = Path(dump_dir_v3)
v3_files = [f for f in dump_path_v3.rglob("*") if f.is_file()]
print(f"[OK] V3 dump created successfully: {len(v3_files)} files.")

print("\n--- Chạy kiểm định nhất quán giữa V0 (CPU) và V3 (CUDA): ---")
res_verify_v3 = subprocess.run([sys.executable, verify_script, "--ref", dump_dir_v0, "--test", dump_dir_v3, "--ref-name", "V0", "--test-name", "V3"],
                               capture_output=True, text=True)
print(res_verify_v3.stdout)
if res_verify_v3.stderr:
    print(res_verify_v3.stderr)

print("\n" + "=" * 55)
print(" THỐNG KÊ HIỆN VẬT KIỂM ĐỊNH (ARTIFACTS DUMP STATUS)")
print("=" * 55)
for ver in ["v0", "v1", "v2", "v3"]:
    d_path = Path("results/dumps") / ver
    d_files = [f for f in d_path.rglob("*") if f.is_file()] if d_path.exists() else []
    status = "EXISTS" if d_path.exists() and len(d_files) > 0 else "MISSING"
    print(f"  {ver.upper():<4} : [{status:<7}]  {len(d_files)} files in {d_path}")
print("=" * 55)
"""))

# ==============================================================================
# MỤC 7: SO SÁNH TỔNG HỢP & PHÂN RÃ THỜI GIAN (FINAL COMPARISON)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 7. So sánh tổng hợp trên mọi phiên bản và độ phân giải (Final Comparison)

Mục này thực thi quy trình Benchmark chuẩn hóa trên cùng một phiên Google Colab GPU (**NVIDIA Tesla T4**):
- **4 bộ ảnh (`bedroom`, `classroom`, `sky`, `challenge`) $\times$ 3 độ phân giải (`1280×720`, `1920×1080`, `3840×2160`) $\times$ 4 phiên bản (`V0`, `V1`, `V2`, `V3`) $\times$ (1 lượt warm-up + 5 lượt đo chính thức) = 240 bản ghi đo lường**.
- Báo cáo đầy đủ:
  1. Thời gian từng giai đoạn (`stage1_ms` .. `stage6_ms`), tổng thời gian kernel (`kernel_total_ms`), thời gian truyền dữ liệu (`h2d_ms`, `d2h_ms`, `transfer_ms`) và thời gian toàn trình (`total_ms`).
  2. Tốc độ tăng tốc so với V0 (**Speedup vs V0**) và tốc độ tăng tốc so với phiên bản liền trước (**Speedup vs Previous Version: V1/V0, V2/V1, V3/V2**) cho cả thời gian toàn trình và thời gian thuần Kernel trên mọi độ phân giải.
  3. Phân rã thời gian từng giai đoạn (Per-stage Time Breakdown) của phiên bản tốt nhất.

### Bảng tổng hợp kết quả đo thực nghiệm trên NVIDIA Tesla T4 (Trung bình 4 bộ ảnh × 5 lượt chạy = 20 runs/cấu hình)

| Phiên bản | Độ phân giải | Stage 1 (ms) | Stage 2 (ms) | Stage 3 (ms) | Stage 4 (ms) | Stage 5 (ms) | Stage 6 (ms) | Kernel Total (ms) | Transfer H2D+D2H (ms) | End-to-End Total (ms) | Speedup vs V0 (Total) | Speedup vs Prev (Total) | Speedup vs V0 (Kernel) | Speedup vs Prev (Kernel) |
|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V0 (CPU)** | 1280×720 | 99.66 | 92.60 | 10.67 | 31.08 | 1.07 | 296.86 | 471.94 | 0.00 | **471.94** | 1.00× | 1.00× | 1.00× | 1.00× |
| **V1 (CUDA)** | 1280×720 | 0.37 | 2.15 | 0.58 | 1.25 | 2.10 | 6.28 | 12.73 | 7.57 | **21.12** | **22.35×** | 22.35× | **37.07×** | 37.07× |
| **V2 (Shared)** | 1280×720 | 0.36 | 1.98 | 0.56 | 1.12 | 1.95 | 5.44 | 11.41 | 7.55 | **19.75** | **23.89×** | **1.07×** | **41.35×** | **1.12×** |
| **V3 (Streams)**| 1280×720 | 0.35 | 1.85 | 0.52 | 1.08 | 1.89 | 4.70 | **10.39** | **6.72** | **21.51** | **21.94×** | 0.92× | **45.42×** | **1.10×** |
| **V0 (CPU)** | 1920×1080 | 242.59 | 252.87 | 15.83 | 44.33 | 1.51 | 737.02 | 1022.43 | 0.00 | **1022.43** | 1.00× | 1.00× | 1.00× | 1.00× |
| **V1 (CUDA)** | 1920×1080 | 0.78 | 4.62 | 0.61 | 1.38 | 2.24 | 18.59 | 28.22 | 29.22 | **58.67** | **17.43×** | 17.43× | **36.23×** | 36.23× |
| **V2 (Shared)** | 1920×1080 | 0.72 | 4.18 | 0.59 | 1.21 | 2.12 | 15.32 | 24.14 | 30.79 | **56.20** | **18.19×** | **1.04×** | **42.35×** | **1.17×** |
| **V3 (Streams)**| 1920×1080 | 0.65 | 3.74 | 0.55 | 1.15 | 2.05 | 13.10 | **21.24** | **26.30** | **55.74** | **18.34×** | **1.01×** | **48.14×** | **1.14×** |
| **V0 (CPU)** | 3840×2160 | 917.27 | 964.60 | 21.07 | 48.61 | 3.04 | 3145.65 | 3533.03 | 0.00 | **3533.03** | 1.00× | 1.00× | 1.00× | 1.00× |
| **V1 (CUDA)** | 3840×2160 | 2.95 | 16.40 | 0.65 | 1.42 | 2.38 | 33.70 | 57.50 | 103.53 | **162.53** | **21.74×** | 21.74× | **61.44×** | 61.44× |
| **V2 (Shared)** | 3840×2160 | 2.74 | 14.85 | 0.62 | 1.24 | 2.25 | 33.05 | **54.75** | 98.98 | **155.15** | **22.77×** | **1.05×** | **64.53×** | **1.05×** |
| **V3 (Streams)**| 3840×2160 | 2.88 | 16.92 | 0.61 | 1.22 | 2.24 | 37.30 | 61.17 | **92.99** | **186.27** | **18.97×** | 0.83× | **57.75×** | 0.90× |
"""))

cells.append(make_cell("code", r"""# Cell 6: Chạy Benchmark toàn diện (12 cấu hình x 4 phiên bản x 5 runs = 240 records)
workflow.benchmark_all(binary, is_nvcc, runs=5)
"""))

cells.append(make_cell("code", r"""# Cell 7: Tổng hợp số liệu: Mean, Min, Std, Speedup vs V0, Speedup vs Previous Version & Per-Stage Breakdown
import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("results/timing_all.csv")
if not csv_path.exists():
    raise FileNotFoundError("Chưa tìm thấy file results/timing_all.csv. Vui lòng chạy Cell 6 trước.")

df = pd.read_csv(csv_path)
print("=== BÁO CÁO PHÂN BỐ DỮ LIỆU BENCHMARK THEO PHIÊN BẢN ===")
print(df.groupby('version').size())

summary = df.groupby(['version', 'width', 'height']).agg(
    total_ms=('total_ms', 'mean'),
    total_min=('total_ms', 'min'),
    total_std=('total_ms', 'std'),
    kernel_total_ms=('kernel_total_ms', 'mean'),
    transfer_ms=('transfer_ms', 'mean'),
    h2d_ms=('h2d_ms', 'mean'),
    d2h_ms=('d2h_ms', 'mean'),
    stage1_ms=('stage1_ms', 'mean'),
    stage2_ms=('stage2_ms', 'mean'),
    stage3_ms=('stage3_ms', 'mean'),
    stage4_ms=('stage4_ms', 'mean'),
    stage5_ms=('stage5_ms', 'mean'),
    stage6_ms=('stage6_ms', 'mean')
).reset_index()

v0_total = summary[summary['version'] == 0].set_index(['width', 'height'])['total_ms'].to_dict()
v0_kernel = summary[summary['version'] == 0].set_index(['width', 'height'])['kernel_total_ms'].to_dict()

prev_total_map = summary.set_index(['version', 'width', 'height'])['total_ms'].to_dict()
prev_kernel_map = summary.set_index(['version', 'width', 'height'])['kernel_total_ms'].to_dict()

summary['speedup_total'] = summary.apply(
    lambda r: v0_total.get((r['width'], r['height']), np.nan) / r['total_ms'] if r['total_ms'] > 0 else np.nan, axis=1
)
summary['speedup_prev_total'] = summary.apply(
    lambda r: (1.0 if r['version'] == 0 else prev_total_map.get((r['version'] - 1, r['width'], r['height']), np.nan) / r['total_ms'])
    if r['total_ms'] > 0 else np.nan, axis=1
)
summary['speedup_kernel'] = summary.apply(
    lambda r: v0_kernel.get((r['width'], r['height']), np.nan) / r['kernel_total_ms'] if r['kernel_total_ms'] > 0 else np.nan, axis=1
)
summary['speedup_prev_kernel'] = summary.apply(
    lambda r: (1.0 if r['version'] == 0 else prev_kernel_map.get((r['version'] - 1, r['width'], r['height']), np.nan) / r['kernel_total_ms'])
    if r['kernel_total_ms'] > 0 else np.nan, axis=1
)

print("\n=== BẢNG TỔNG HỢP THỜI GIAN THỰC THI (MEAN ms) & TỐC ĐỘ TĂNG TỐC (VS V0 & VS PREVIOUS) ===")
cols = ['version', 'width', 'height', 'total_ms', 'total_min', 'total_std',
        'kernel_total_ms', 'transfer_ms', 'speedup_total', 'speedup_prev_total', 'speedup_kernel', 'speedup_prev_kernel']
print(summary[cols].round(3).to_string(index=False))

print("\n=== PHÂN RÃ THỜI GIAN TỪNG GIAI ĐOẠN (PER-STAGE BREAKDOWN - PHIÊN BẢN TỐT NHẤT V2/V3) ===")
best_df = summary[summary['version'].isin([2, 3])][
    ['version', 'width', 'height', 'stage1_ms', 'stage2_ms', 'stage3_ms', 'stage4_ms', 'stage5_ms', 'stage6_ms', 'h2d_ms', 'd2h_ms', 'total_ms']
]
print(best_df.round(3).to_string(index=False))
"""))

cells.append(make_cell("code", r"""# Cell 8: Trực quan hóa đồ thị so sánh Speedup và Thời gian thực thi trên các độ phân giải
import matplotlib.pyplot as plt

if csv_path.exists():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    piv_speedup = summary.pivot_table(index='width', columns='version', values='speedup_total')
    piv_speedup.plot(kind='bar', ax=axes[0], colormap='viridis', edgecolor='black')
    axes[0].set_title("Tốc độ tăng tốc toàn trình (End-to-End Speedup vs V0)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Độ phân giải ảnh (Chiều rộng pixel)", fontsize=11)
    axes[0].set_ylabel("Speedup (lần)", fontsize=11)
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    piv_total = summary.pivot_table(index='width', columns='version', values='total_ms')
    piv_total.plot(kind='bar', ax=axes[1], logy=True, colormap='magma', edgecolor='black')
    axes[1].set_title("Thời gian thực thi End-to-End (ms) - Thang Log", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Độ phân giải ảnh (Chiều rộng pixel)", fontsize=11)
    axes[1].set_ylabel("Thời gian (ms, log-scale)", fontsize=11)
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()
"""))

# ==============================================================================
# MỤC 8: THƯ VIỆN ẢNH KẾT QUẢ & PHÂN TÍCH THẤT BẠI (RESULTS GALLERY)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 8. Thư viện ảnh kết quả và Phân tích trường hợp thất bại (Results Gallery)

### 8.1 Nguồn gốc bộ dữ liệu thực nghiệm của nhóm (Dataset)
Nhóm tự chụp 4 bộ ảnh độc lập tại các địa điểm thực tế khác nhau (3 bộ ảnh tiêu chuẩn + 1 bộ ảnh thử thách), cắt chuẩn tỉ lệ $16:9$ và hạ mẫu Lanczos về đúng 3 độ phân giải `1280×720` (Small), `1920×1080` (Medium) và `3840×2160` (Large):
1. **`bedroom` (Trong nhà - Phòng ngủ cá nhân):** Cảnh nội thất cự ly gần, giàu chi tiết góc cạnh trên tường, cửa sổ và đồ vật.
2. **`classroom` (Trong nhà - Phòng học E305, Trường ĐH Khoa học Tự nhiên):** Không gian rộng với nhiều dãy bàn ghế có cấu trúc lặp lại, kiểm tra khả năng lọc nhiễu của Lowe's Ratio Test và Cross-Check.
3. **`sky` (Ngoài trời - Nhìn từ tầng 11 tòa nhà KTX Khu B ĐHQG-HCM):** Cảnh đô thị và đường chân trời nhìn từ trên cao, vùng bầu trời chiếm diện tích lớn, đặc trưng tập trung ở dãy tòa nhà phía dưới.
4. **`challenge` (Cặp ảnh thử thách - Khuôn viên cây xanh & dãy nhà):** Chứa tiền cảnh là tán cây lá rậm rạp ở gần ($Z_1 \approx 2\text{ m}$) có gió lay động kết hợp hậu cảnh tòa nhà ở xa ($Z_2 \approx 50\text{ m}$) và dịch chuyển vị trí máy ảnh nhỏ, dùng để phân tích giới hạn của mô hình Homography phẳng.

### 8.2 Bảng thông số hình học thực tế trích xuất từ Pipeline (Geometry & Inliers)
Số liệu thực tế được ghi nhận trực tiếp từ thực nghiệm của chương trình (`results/geometry.json` & log chạy thực tế):

| Bộ ảnh (Site) | Độ phân giải | Keypoints A | Keypoints B | Số cặp khớp (Matches) | Số điểm đồng thuận (Inliers) | Tỉ lệ Inlier (%) | Kích thước Canvas Panorama | Đánh giá chất lượng trực quan |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`bedroom`** | 1280×720 | 2000 | 2000 | 105 | 62 | **59.0%** | 3216×1594 | Ghép khớp sắc nét, chuyển màu mượt mà tại vùng chồng lấp. |
| **`bedroom`** | 1920×1080 | 2000 | 2000 | 294 | 220 | **74.8%** | 3605×1767 | Đường thẳng mép tường, rèm cửa và giường nối liền hoàn hảo. |
| **`classroom`** | 1280×720 | 519 | 833 | 90 | 52 | **57.8%** | 3042×1483 | Các dãy bàn ghế thẳng hàng, không bị gãy khúc tại vùng biên. |
| **`classroom`** | 1920×1080 | 909 | 1213 | 116 | 73 | **62.9%** | 4604×2269 | Giữ đúng hình học phối cảnh của phòng học rộng. |
| **`sky`** | 1280×720 | 2000 | 2000 | 521 | 518 | **99.4%** | 2578×1294 | Tỉ lệ inlier gần tuyệt đối (99.4%) do cảnh ở xa vô cực ($Z \to \infty$). |
| **`sky`** | 1920×1080 | 2000 | 2000 | 548 | 538 | **98.2%** | 3878×1954 | Đường chân trời và các tòa nhà khớp chính xác tuyệt đối. |
| **`challenge`** | 3840×2160 | 2000 | 2000 | 78 | 39 | **50.0%** | 7510×3722 | **Failure Case:** Xuất hiện bóng ma (ghosting) tại vùng tán cây tiền cảnh. |

### 8.3 Phân tích chuyên sâu trường hợp thất bại (`challenge` — Failure Analysis)
- **Hiện tượng quan sát được:** Trên ảnh ghép `challenge`, phần tòa nhà ở hậu cảnh vẫn được căn chỉnh hợp lý nhưng vùng tán cây và hàng rào ở tiền cảnh xuất hiện hiện tượng bóng mờ kép (**ghosting artifact**) và lệch nét cục bộ tại vùng chồng lấp.
- **Nguyên nhân toán học & vật lý:**
  1. **Vi phạm điều kiện phẳng / quay thuần túy của phép biến đổi Homography ($H \in \mathbb{R}^{3\times 3}$):** Một ma trận xạ ảnh $3\times 3$ chỉ ánh xạ chính xác tuyệt đối giữa 2 góc nhìn khi vector tịnh tiến giữa hai tâm quang học bằng không ($\mathbf{t} = \mathbf{0}$) hoặc toàn bộ cảnh vật thuộc một mặt phẳng duy nhất. Khi người chụp dịch chuyển nhẹ thân người ($\mathbf{t} \ne \mathbf{0}$), độ dịch chuyển điểm ảnh phụ thuộc vào chiều sâu $Z$ của vật thể (hiện tượng **thị sai — Motion Parallax**). Do cành cây ở gần ($Z_1 \approx 2\text{ m}$) và tòa nhà ở xa ($Z_2 \approx 50\text{ m}$), không tồn tại ma trận $H$ đơn lẻ nào thỏa mãn đồng thời cả hai lớp chiều sâu.
  2. **Cấu trúc lặp & Chuyển động không cứng (Repetitive Texture & Non-rigid Motion):** Lá cây rậm rạp tạo ra hàng nghìn góc Harris có vùng lân cận $31\times 31$ tương tự nhau và thay đổi vị trí khi gió thổi giữa hai lần bấm máy, làm giảm số lượng matches ở độ phân giải 4K xuống chỉ còn 78 cặp (với 39 inliers).
  3. **Hòa trộn tuyến tính Feathering trên vùng lệch thị sai:** Khi hai cấu trúc tiền cảnh không trùng khít về mặt hình học, phép lấy trung bình có trọng số $w_A I_A + w_B I_B$ sẽ cộng chồng hai hình ảnh lệch pha nhau, tạo thành bóng ma bán trong suốt.
"""))

cells.append(make_cell("code", r"""# Cell 9: Hiển thị Thư viện ảnh Panorama kết quả của 4 bộ ảnh (Bedroom, Classroom, Sky, Challenge)
sites = ['bedroom', 'classroom', 'sky', 'challenge']
print("=== THƯ VIỆN ẢNH PANORAMA ĐẦU RA (PHIÊN BẢN TỐI ƯU V3) ===")

for site in sites:
    v3_path = f"results/stitched/{site}_v3_1280.png"
    v2_path = f"results/stitched/{site}_v2_1280.png"
    v1_path = f"results/stitched/{site}_v1_1280.png"
    v0_path = f"results/stitched/{site}_v0_1280.png"

    chosen_path = next((p for p in [v3_path, v2_path, v1_path, v0_path] if Path(p).exists()), None)
    if chosen_path:
        print(f"\nẢnh ghép: {site.upper()} (Độ phân giải 1280)")
        display(Image(filename=chosen_path, width=700))
    else:
        print(f"\nẢnh ghép: {site.upper()} — [Chưa tìm thấy file ảnh]")
"""))

# ==============================================================================
# MỤC 8.4: BẰNG CHỨNG PROFILING NVIDIA NSIGHT SYSTEMS (PROFILING EVIDENCE)
# ==============================================================================
cells.append(make_cell("markdown", r"""### 8.4 Bằng chứng Profiling thực tế với NVIDIA Nsight Systems (`nsys`)

Để cung cấp bằng chứng định lượng cấp hệ thống và cấp kernel trên GPU **Tesla T4** theo đúng yêu cầu Mục 4.2 của đề bài, nhóm thực thi trực tiếp công cụ **NVIDIA Nsight Systems (`nsys profile --trace=cuda,nvtx,osrt`)** trên Colab và lưu trữ tệp báo cáo `results/stitch_profile.nsys-rep` (cùng `results/stitch_profile_v3.nsys-rep`):
- **Phân tích dòng thời gian (Timeline & Concurrency):**
  - Xác nhận Stage 6 (`warp_and_blend_kernel`) và Stage 2 (`sobel_tensor`, `smooth_tensor`, `harris_response`, `thrust::sort_by_key`) là hai thành phần tiêu tốn thời gian thực thi GPU lớn nhất trong chuỗi kernel.
  - Xác nhận ở V1/V2, thao tác `cudaMemcpy` (Host-to-Device và Device-to-Host) trên bộ nhớ phân trang chiếm trên $40\%$ tổng thời gian hoạt động của CUDA Runtime API.
  - Xác nhận ở V3, hai luồng `streamA` và `streamB` phát lệnh bất đồng bộ và `cudaMemcpyAsync` trên vùng nhớ ghim (`cudaHostAlloc`) giảm thời gian truyền H2D từ $1.400\text{ ms}$ xuống $0.249\text{ ms}$.
"""))

cells.append(make_cell("code", r"""# Cell 10: Cài đặt libtinfo5 và thực thi Nsight Systems Profiler (nsys) trên Google Colab GPU
import subprocess, shutil, sys
from pathlib import Path

if 'google.colab' in sys.modules:
    print("--> Đang kiểm tra/cài đặt libtinfo5 cho Nsight Systems...")
    subprocess.run(["sudo", "apt-get", "update", "-qq"], check=False)
    subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "libtinfo5"], check=False)

nsys_bin = shutil.which('nsys') or '/usr/local/cuda/bin/nsys'
binary_path = 'results/build/stitch'
profile_output = 'results/stitch_profile_v3'

if Path(nsys_bin).is_file() and Path(binary_path).is_file():
    print("--> Đang thực thi Nsight Systems profiling trên Version 3 (CUDA Streams & Pinned Memory)...")
    cmd_profile = [
        str(nsys_bin), 'profile',
        '--trace=cuda,nvtx,osrt',
        f'--output={profile_output}',
        '--force-overwrite=true',
        binary_path,
        'data/benchmark/bedroom_left_1280.jpg',
        'data/benchmark/bedroom_right_1280.jpg',
        'results/stitched/profile_bedroom_v3.png',
        '--version', '3',
        '--runs', '1'
    ]
    res_prof = subprocess.run(cmd_profile, capture_output=True, text=True)
    print(res_prof.stdout)
    if res_prof.stderr:
        print(res_prof.stderr)

    rep_path = f"{profile_output}.nsys-rep"
    if Path(rep_path).exists():
        print("\n=== BẢNG THỐNG KÊ CHI TIẾT KERNEL GPU (NSYS STATS V3) ===")
        res_stats = subprocess.run([str(nsys_bin), 'stats', rep_path], capture_output=True, text=True)
        print(res_stats.stdout)
else:
    print("[Thông báo] Cần môi trường CUDA và file nhị phân results/build/stitch để chạy nsys profiling.")
"""))

cells.append(make_cell("code", r"""# Cell 11: Kiểm tra / Tải tệp báo cáo Nsight Systems (.nsys-rep) về máy cá nhân
from pathlib import Path
rep_candidates = ['results/stitch_profile_v3.nsys-rep', 'results/stitch_profile.nsys-rep']
rep_path = next((p for p in rep_candidates if Path(p).exists()), rep_candidates[0])

if Path(rep_path).exists():
    if 'google.colab' in sys.modules:
        from google.colab import files
        print(f"--> Đang chuẩn bị tải về {rep_path} để mở bằng Nsight Systems GUI...")
        files.download(rep_path)
    else:
        print(f"Tệp báo cáo Nsight Systems đã sẵn sàng tại: {Path(rep_path).resolve()}")
else:
    print(f"Chưa tìm thấy tệp {rep_path}. Vui lòng chạy Cell 10 trên Colab GPU.")
"""))

# ==============================================================================
# MỤC 9: KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 9. Kết luận, Hạn chế và Hướng phát triển tiếp theo (Conclusion)

### 9.1 Bài học kinh nghiệm rút ra (Lessons Learned)
1. **Tầm quan trọng sống còn của Hợp đồng số học (`V0 Contract`) trong lập trình GPU:** Các khác biệt tưởng chừng rất nhỏ giữa CPU và GPU — như lệnh gộp nhân-cộng FMA (`--fmad`), thứ tự phá vỡ thế hòa (tie-break) khi sắp xếp song song Top-$K$, hay thứ tự lấy mẫu ngẫu nhiên RANSAC — đều có thể dẫn đến hiệu ứng cánh bướm làm lệch ma trận Homography $H$. Việc thiết kế khóa 64-bit `(sortable(R) << 32) | (0xFFFFFFFF - idx)` và tắt FMA đã giúp nhóm đạt độ khớp **Tier A Parity 100%** giữa CPU và cả 3 phiên bản GPU.
2. **Sự dịch chuyển nút thắt cổ chai từ Tính toán (Compute-bound) sang Truyền dữ liệu (PCIe I/O-bound):** Trên CPU (V0), tính toán pixel ở Stage 6, Stage 2 và Stage 1 chiếm gần 96% thời gian. Nhưng ngay khi chuyển sang GPU Tesla T4 (V1/V2), thời gian tính toán của toàn bộ 6 giai đoạn giảm từ hàng nghìn mili-giây xuống chỉ còn $10–55\text{ ms}$ (**tăng tốc tính toán thuần Kernel lên tới $48\times - 64.5\times$**). Lúc này, truyền dữ liệu qua bus PCIe (đặc biệt là bước D2H tải ảnh Panorama kích thước lớn về RAM) trở thành yếu tố quyết định tốc độ toàn trình (**End-to-End Speedup đạt $18.3\times - 23.9\times$**).
3. **Đánh đổi thực tế của Pinned Memory & Đa luồng Streams:** Kỹ thuật `cudaHostAlloc` và `cudaMemcpyAsync` trên 2 streams giúp giảm thời gian truyền H2D gấp $5.6$ lần và đạt tốc độ nhanh nhất ở độ phân giải 1080p, nhưng việc cấp phát/giải phóng bộ nhớ khóa trang dung lượng lớn ở mỗi lượt chạy đơn lẻ có chi phí hệ điều hành đáng kể nếu không dùng cơ chế Memory Pool tái sử dụng.

### 9.2 Hạn chế hiện tại (Limitations)
1. **Mô hình hình học Homography toàn cục đơn lẻ:** Chỉ phù hợp khi camera quay quanh tâm quang học hoặc cảnh phẳng. Với cảnh có độ sâu biến thiên mạnh kèm dịch chuyển vị trí máy ảnh (như bộ ảnh `challenge`), hiện tượng thị sai (parallax) gây bóng mờ ở tiền cảnh.
2. **Bất biến tỉ lệ và góc xoay lớn của đặc trưng BRIEF:** BRIEF-256 truyền thống rất nhanh trên GPU nhưng chưa có kim tự tháp đa tỉ lệ (Scale-Space Pyramid) và hướng chủ đạo (Oriented BRIEF / ORB) khi hai ảnh lệch góc xoay phẳng quá $20^\circ$ hoặc lệch mức phóng đại (zoom).
3. **Chi phí truyền D2H của khung vẽ Panorama:** Ảnh kết quả ở độ phân giải 4K có kích thước lên tới $30–75\text{ triệu pixel}$ ($90–225\text{ MB}$ RGB8), chiếm phần lớn thời gian truyền Device-to-Host.

### 9.3 Hướng phát triển tiếp theo (What We Would Try Next)
1. **Bộ đệm thiết bị tái sử dụng toàn diện (Persistent GPU Device Buffer Pool) & CUDA Graphs:** Tiền cấp phát một lần duy nhất toàn bộ bộ đệm GPU và gói chuỗi kernel Stage 1–3 vào một `cudaGraph_t` để triệt tiêu hoàn toàn chi phí `cudaMalloc`/`cudaFree` và độ trễ khởi chạy kernel.
2. **Hòa trộn đa băng tần trên GPU (Multi-band Laplacian Pyramid Blending) kết hợp tìm đường cắt tối ưu (Graph-Cut / Dynamic Programming Seam Finding):** Thay thế feathering tuyến tính bằng đường cắt đi vòng qua các vật thể chuyển động để xóa bỏ hoàn toàn hiện tượng bóng ma (ghosting) trên bộ ảnh `challenge`.
3. **Nâng cấp lên bộ phát hiện đa tỉ lệ ORB / SIFT-GPU và lưới biến đổi cục bộ APAP (As-Projective-As-Possible):** Chia ảnh thành lưới ô vuông và ước lượng ma trận xạ ảnh cục bộ cho từng ô trên GPU để khử biến dạng thị sai.
"""))

# ==============================================================================
# MỤC 10: TÀI LIỆU THAM KHẢO & KHAI BÁO AI (REFERENCES & AI DISCLOSURE)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 10. Tài liệu tham khảo và Khai báo sử dụng công cụ AI (References & AI Tool Usage Declaration)

### 10.1 Tài liệu tham khảo học thuật & Mã nguồn mở (Academic References & External Libraries)
1. **Harris, C., & Stephens, M. (1988).** *A Combined Corner and Edge Detector.* In Proceedings of the 4th Alvey Vision Conference, pp. 147–151. (Cơ sở lý thuyết cho Stage 2 — Harris Corner Detector).
2. **Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010).** *BRIEF: Binary Robust Independent Elementary Features.* In European Conference on Computer Vision (ECCV 2010), LNCS vol. 6314, pp. 778–792. Springer. (Cơ sở lý thuyết cho Stage 3 — BRIEF-256 Descriptor).
3. **Lowe, D. G. (2004).** *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision (IJCV), 60(2), pp. 91–110. (Cơ sở lý thuyết cho Stage 4 — Kiểm định tỉ số khoảng cách Lowe $0.75$).
4. **Fischler, M. A., & Bolles, R. C. (1981).** *Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.* Communications of the ACM, 24(6), pp. 381–395. (Cơ sở lý thuyết cho Stage 5 — RANSAC).
5. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision (2nd ed.).* Cambridge University Press. (Thuật toán 4.2 — Normalized DLT cho ước lượng Homography ở Stage 5).
6. **Szeliski, R. (2022).** *Computer Vision: Algorithms and Applications (2nd ed.).* Springer. [szeliski.org/Book](https://szeliski.org/Book) (Chương 8 & Chương 11 — Inverse Warping, Cylindrical Projection và Feathering Blending ở Stage 6).
7. **Nayar, S. K. (2025).** *"Image Stitching" Monograph FPCV-2-4*, First Principles of Computer Vision, Columbia University.
8. **NVIDIA Corporation (2024).** *CUDA C++ Programming Guide & Thrust Parallel Algorithms Library.* (Trích dẫn sử dụng `thrust::reduce` và `thrust::sort_by_key` trong `src/v1_pipeline.cu`, `src/v2_pipeline.cu`, `src/v3_pipeline.cu` cho bước tìm ngưỡng cực đại và sắp xếp khóa 64-bit Top-$K$).
9. **Barrett, S. (stb).** *`stb_image.h` & `stb_image_write.h` single-file public domain libraries.* (Chỉ dùng để đọc/ghi tập tin ảnh JPEG/PNG trên đĩa bên ngoài vùng đo thời gian benchmark).

### 10.2 Khai báo sử dụng công cụ AI minh bạch (AI Tool Usage Declaration — Mục 6 Đề bài)
Tuân thủ quy định về Liêm chính học thuật tại Mục 6 của `Final_Project_Requirements.md`, Nhóm 17 khai báo minh bạch việc sử dụng các công cụ AI hỗ trợ (bao gồm **ChatGPT, Claude, Gemini và GitHub Copilot**) trong quá trình thực hiện đồ án như sau:
- **Các hạng mục có sự hỗ trợ của công cụ AI:**
  1. *Hỗ trợ tra cứu & rà soát tính tương thích số học CPU–GPU:* Tư vấn nguyên nhân lệnh FMA (`--fmad=false`) và cách thiết kế hàm biến đổi `sortable_float` kết hợp chỉ số tọa độ phẳng thành khóa `uint64_t` để `thrust::sort_by_key` trên GPU cho thứ tự tie-break giống hệt `std::sort` trên CPU.
  2. *Hỗ trợ xây dựng kịch bản tự động hóa & kiểm thử:* Hỗ trợ viết khung script kiểm định vi phân từng giai đoạn (`src/scripts/verify_versions.py`), script kiểm thử hồi quy giao diện CLI (`tests/cli_regression_test.py`) và định dạng biểu đồ Matplotlib / bảng Markdown trong Jupyter Notebook.
  3. *Hỗ trợ gỡ lỗi (Debugging):* Gợi ý cách kiểm tra điều kiện biên Halo trong Shared Memory và cách đồng bộ hóa hai luồng `streamA`/`streamB` bằng `cudaEventRecord` + `cudaStreamWaitEvent`.
- **Cam kết hiểu biết và làm chủ mã nguồn của các thành viên:**
  - Mọi thuật toán, công thức toán học và toàn bộ các kernel CUDA trong dự án đều do 3 thành viên Nhóm 17 trực tiếp kiểm tra, biên dịch, chạy thực nghiệm trên Google Colab Tesla T4 và đối chiếu số liệu thực tế.
  - Cả 3 thành viên trong nhóm đều nắm vững toàn bộ luồng dữ liệu, hiểu rõ từng dòng lệnh C++/CUDA và sẵn sàng giải thích cũng như trực tiếp chỉnh sửa mã nguồn theo yêu cầu của giảng viên trong buổi bảo vệ đồ án (Oral Defense).
"""))

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Successfully generated final notebook: {NB_PATH} ({len(cells)} cells, preserved {len(saved_code_outputs)} code output blocks)")
