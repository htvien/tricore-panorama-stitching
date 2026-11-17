#!/usr/bin/env python3
"""
scripts/make_final_notebook.py — Sinh notebook Group17_FinalTerm.ipynb chi tiết,
triển khai đầy đủ V0, V1, V2, V3 CUDA trực tiếp trong các cell của notebook.
Tác giả: Nhóm 17 - TriCore (CSC14120)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_cell(cell_type, source, cell_id=None):
    c = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [s + "\n" for s in source.splitlines()]
    }
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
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
| **Thành viên** | Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc |
| **Phiên bản hoàn thiện** | **V0** (CPU tuần tự), **V1** (CUDA cơ bản), **V2** (Shared Memory Tiling), **V3** (CUDA Streams & Pinned Memory) |
| **Mã nguồn** | [github.com/htvien/tricore-panorama-stitching](https://github.com/htvien/tricore-panorama-stitching.git) |
| **Video thuyết trình** | [Video Thuyết Trình Đồ Án Cuối Kỳ - Nhóm 17 (YouTube Unlisted)](https://youtu.be/placeholder) |

> **Hướng dẫn thực thi trên Google Colab T4 GPU:**
> 1. Kết nối môi trường Colab với GPU T4 (`Runtime -> Change runtime type -> T4 GPU`).
> 2. Chạy **Cell 1**: Tải lên tệp nén `Group17_FinalTerm.zip` (hoặc `FinalTerm.zip`) để giải nén mã nguồn và tự động biên dịch bằng `nvcc`.
> 3. Chọn **Runtime -> Run all** để tự động chạy toàn bộ các phiên bản V0, V1, V2, V3, kiểm định nhất quán và hiển thị đồ thị so sánh hiệu năng.
"""))

# ==============================================================================
# MỤC 1: THÔNG TIN NHÓM & PHÂN CÔNG ĐÓNG GÓP
# ==============================================================================
cells.append(make_cell("markdown", r"""## 1. Thông tin nhóm và bảng phân công đóng góp (Team Information)

### 1.1 Danh sách thành viên
- **Huỳnh Trọng Viên** (Trưởng nhóm): Phụ trách Stage 6 (Biến đổi ngược Warp & Hòa trộn Feathering), hạ tầng CLI, bộ đo thời gian GPU Events, điều phối pipeline V1/V2/V3 và tích hợp báo cáo.
- **Cao Quốc Tuấn**: Phụ trách Stage 1 (Chuyển mức xám & Làm mờ Gauss) và Stage 2 (Phát hiện góc Harris, NMS 5x5, Top-K 2000 điểm đặc trưng).
- **Nguyễn Kim Quốc**: Phụ trách Stage 3 (Mô tả BRIEF-256), Stage 4 (So khớp khoảng cách Hamming, kiểm định tỉ số Lowe, Cross-check) và Stage 5 (Ước lượng Homography RANSAC, DLT chuẩn hóa).

### 1.2 Bảng phân công & Tỉ lệ đóng góp theo Giai đoạn & Phiên bản
| Thành viên | Giai đoạn phụ trách chính | Đóng góp ở V0 (CPU) | Đóng góp ở V1 (CUDA Cơ bản) | Đóng góp ở V2 (Tối ưu Bộ nhớ) | Đóng góp ở V3 (Đa luồng Streams) | Tỉ lệ (%) |
|---|---|---|---|---|---|:---:|
| **Huỳnh Trọng Viên** | Stage 6 & Pipeline điều phối | 100% S6, CLI, đo chrono | S6 GPU kernel, cudaMalloc/H2D/D2H | Tối ưu ghi Canvas uchar3, coalesce | Pinned Memory, 2 Streams overlap | 33.3% |
| **Cao Quốc Tuấn** | Stage 1 & Stage 2 | 100% S1, S2, lọc tách được | S1, S2 GPU kernels, Top-K 64-bit | Shared memory tile+halo cho Gauss/Sobel | Phân luồng Stream A/B cho S1-S2 | 33.3% |
| **Nguyễn Kim Quốc** | Stage 3, Stage 4 & Stage 5 | 100% S3, S4, S5 (DLT/RANSAC) | S3, S4 GPU kernel __popcll, DLT parity | Warp reduction cho match Hamming | Phân luồng Stream A/B cho S3-S4 | 33.3% |
"""))

# ==============================================================================
# MỤC 2: TỔNG QUAN BÀI TOÁN & PIPELINE
# ==============================================================================
cells.append(make_cell("markdown", r"""## 2. Tổng quan bài toán và Pipeline xử lý (Introduction)

Bài toán ghép ảnh toàn cảnh (Panorama Stitching) nhận đầu vào là hai bức ảnh chụp cùng một khung cảnh có phần chồng lấp (overlapping area) từ cùng một vị trí quang học, uốn nắn hình học và hòa trộn thành một bức ảnh góc rộng duy nhất.

Đường ống xử lý gồm 6 giai đoạn kế tiếp nhau:
1. **Stage 1 (Tiền xử lý):** Chuyển ảnh RGB sang mức xám (Grayscale) theo chuẩn ITU-R BT.601 và làm mờ Gauss khả tách ($\sigma=1.0$, cửa sổ 5x5) để triệt tiêu nhiễu tần số cao.
2. **Stage 2 (Phát hiện điểm đặc trưng):** Tính đạo hàm Sobel 3x3, ma trận cấu trúc (structure tensor), làm mượt tensor, tính chỉ số phản hồi góc Harris ($R = \det - 0.04 \cdot \text{trace}^2$), lọc cực đại cục bộ (NMS 5x5) và chọn lọc Top-K = 2000 góc tiêu biểu nhất.
3. **Stage 3 (Trích xuất vector mô tả):** Tạo vector nhị phân BRIEF 256-bit (32 byte) dựa trên 256 cặp so sánh cường độ sáng ngẫu nhiên xác định quanh patch 31x31 của từng keypoint.
4. **Stage 4 (So khớp đặc trưng):** So khớp vét cạn bằng khoảng cách Hamming (`__popcll`), áp dụng kiểm định tỉ số khoảng cách Lowe ($d_1 < 0.75 \cdot d_2$) và đối sánh chéo hai chiều (mutual cross-check) để loại trừ match rác.
5. **Stage 5 (Ước lượng hình học bền vững RANSAC):** Tìm ma trận xạ ảnh Homography $H$ ($3 \times 3$) ánh xạ từ ảnh B sang hệ tọa độ của ảnh A thông qua thuật toán DLT 4 điểm chuẩn hóa kết hợp RANSAC 2000 vòng lặp và tinh chỉnh trên tập inlier.
6. **Stage 6 (Biến đổi ngược & Hòa trộn):** Cấp phát khung vẽ (canvas), biến đổi ngược tọa độ qua $H^{-1}$, lấy mẫu màu song tuyến (bilinear interpolation) và hòa trộn dải mềm (feathering blend) theo khoảng cách biên.
"""))

# ==============================================================================
# MỤC 3: PHƯƠNG PHÁP & THAM SỐ THUẬT TOÁN ĐÃ CHỌN
# ==============================================================================
cells.append(make_cell("markdown", r"""## 3. Phương pháp giải thuật được lựa chọn (Chosen Methods)

Nhóm duy trì **bộ tham số và giải thuật bất biến trên mọi phiên bản (Quy tắc R2)** nhằm đảm bảo tính công bằng tuyệt đối khi đo đạc tốc độ tăng tốc (speedup):

| Tham số thuật toán | Ký hiệu | Giá trị cố định | Cơ sở lựa chọn kỹ thuật |
|---|:---:|:---:|---|
| Bán kính làm mờ Gauss | `blur_radius` | 2 (Cửa sổ 5x5) | Cắt giảm nhiễu cục bộ của cảm biến ảnh với chi phí tính toán hợp lý |
| Độ lệch chuẩn Gauss | `blur_sigma` | 1.0f | Độ rộng lọc tiêu chuẩn phù hợp với bán kính cửa sổ 5x5 |
| Hệ số độ nhạy Harris | `harris_k` | 0.04f | Tham số thực nghiệm chuẩn mực theo đề xuất gốc của Harris & Stephens (1988) |
| Ngưỡng lọc góc ban đầu | `corner_threshold`| 1e-4f | Lọc bớt các điểm phản hồi cực yếu trước khi đưa vào NMS |
| Cửa sổ khử cực đại cục bộ | `nms_window_size` | 5 (radius = 2) | Giảm thiểu hiện tượng các điểm đặc trưng bị cụm dày đặc tại cùng một góc |
| Số lượng Keypoints tối đa | `max_keypoints` | 2000 | Cung cấp đủ số điểm đặc trưng phân bố đều mà không làm bùng nổ chi phí so khớp $O(N^2)$ |
| Kích thước patch BRIEF | `patch_size` | 31 (radius = 15) | Vùng lân cận tiêu chuẩn cho bộ mô tả BRIEF-256 |
| Số bit vector mô tả | `descriptor_bits`| 256 bit (32 byte) | Biểu diễn gọn bằng 4 từ 64-bit, tính khoảng cách Hamming bằng lệnh popcount phần cứng |
| Tỉ số khoảng cách Lowe | `match_ratio` | 0.75f | Ngưỡng lọc tỉ số khoảng cách giữa láng giềng gần nhất và thứ hai theo Lowe (2004) |
| Đối sánh hai chiều | `match_cross_check`| true | Kiểm tra tính tương hỗ (mutual nearest neighbor) nhằm giảm thiểu match ngoại lai |
| Số vòng lặp tối đa RANSAC| `ransac_iterations`| 2000 | Tăng xác suất tìm được tập 4 điểm mẫu sạch theo mô hình lý thuyết RANSAC |
| Ngưỡng sai số inlier | `ransac_inlier_thresh`| 3.0 px | Bù trừ sai lệch tọa độ pixel do lượng tử hóa và sai số quang học |
| Chế độ hòa trộn | `blend_mode` | 0 (Feathering) | Hòa trộn dải mềm theo khoảng cách biên để làm mờ đường nối tiếp giáp |
"""))

# ==============================================================================
# MỤC 4: THIẾT LẬP MÔI TRƯỜNG & NẠP FILE ZIP
# ==============================================================================
cells.append(make_cell("markdown", r"""## 4. Thiết lập môi trường & Nạp tệp ZIP dự án trên Google Colab

Cell dưới đây tự động kiểm tra:
1. Nếu chạy trên Google Colab và chưa có mã nguồn, sẽ hiển thị nút tải lên tệp nén `Group17_FinalTerm.zip` (hoặc `FinalTerm.zip`) để giải nén an toàn.
2. Kiểm tra các thư viện header (STB Image).
3. Tự động biên dịch chương trình nhị phân `stitch` bằng `nvcc` hỗ trợ đầy đủ 4 phiên bản V0, V1, V2, V3.
"""))

cells.append(make_cell("code", r"""# Cell 1: Thiết lập môi trường, nạp tệp ZIP & biên dịch mã nguồn
from pathlib import Path
import sys, os, json, zipfile, importlib, subprocess

# Đảm bảo PATH nhận diện nvcc trên môi trường Google Colab / Linux
for p in ['/usr/local/cuda/bin', '/usr/local/cuda']:
    if Path(p).is_dir() and p not in os.environ.get('PATH', ''):
        os.environ['PATH'] = f"{p}:{os.environ.get('PATH', '')}"

# Lưu ý quan trọng: KHÔNG bật CUDA_LAUNCH_BLOCKING=1 trong quy trình benchmark chính thức
# để driver CUDA thực thi bất đồng bộ hoàn toàn giữa các CUDA Streams và DMA Pinned Memory ở V3.
if 'CUDA_LAUNCH_BLOCKING' in os.environ:
    del os.environ['CUDA_LAUNCH_BLOCKING']

IN_COLAB = 'google.colab' in sys.modules
destination = Path('/content').resolve()

if IN_COLAB:
    from google.colab import files
    print("=== TẢI LÊN MÃ NGUỒN DỰ ÁN (Group17_FinalTerm.zip) ===")
    print("Vui lòng chọn tệp Group17_FinalTerm.zip để nạp mã nguồn vào Google Colab:")
    uploaded = files.upload()
    archives = [name for name in uploaded if name.lower().endswith('.zip')]
    if archives:
        print(f"--> Đang giải nén {archives[0]} vào {destination}...")
        with zipfile.ZipFile(archives[0]) as archive:
            for item in archive.infolist():
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError('Tệp ZIP chứa đường dẫn không an toàn ngoài /content.')
            archive.extractall(destination)
        print(f"--> Giải nén hoàn tất: đã cập nhật toàn bộ mã nguồn.")

candidates = [destination, Path.cwd(), *Path.cwd().parents, destination / 'tricore-panorama-stitching']
repo_root = next((p for p in candidates if (p/'src/main.cu').is_file()), None)

if repo_root is None:
    raise FileNotFoundError('Không tìm thấy src/main.cu. Vui lòng tải lên tệp Group17_FinalTerm.zip!')

os.chdir(repo_root)
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

print(f"Thư mục gốc Repository: {repo_root}")
print(f"Môi trường thực thi    : {'Google Colab' if IN_COLAB else 'Máy cục bộ'}")

# Kiểm tra sự hiện diện của GPU trên môi trường Google Colab
if IN_COLAB:
    gpu_check = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    if gpu_check.returncode != 0:
        print("\n" + "!" * 70)
        print("[LƯU Ý QUAN TRỌNG] Chưa kích hoạt GPU trên Google Colab!")
        print("Vui lòng vào menu: Runtime -> Change runtime type -> Chọn T4 GPU.")
        print("!" * 70 + "\n")
    else:
        print("--> Đã phát hiện CUDA GPU phần cứng sẵn sàng.")

# Kiểm tra thư viện header STB
if not Path("include/stb_image.h").exists():
    print("--> Đang kiểm tra/tải thư viện STB image headers...")
    subprocess.run(["bash", "scripts/fetch_stb.sh"], check=True)

# Tiến hành biên dịch và chạy kiểm thử nền tảng
import scripts.final_workflow as workflow
importlib.reload(workflow)

binary, is_nvcc = workflow.build()
print(f"\nĐường dẫn Binary đã biên dịch : {binary}")
print(f"Trạng thái hỗ trợ CUDA GPU    : {is_nvcc}")
"""))

# ==============================================================================
# MỤC 5: PHIÊN BẢN TUẦN TỰ CPU V0 (BASELINE)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 5. Phiên bản tuần tự trên CPU (V0 Sequential CPU Baseline)

### 5.1 Kiến trúc & Đặc tính kỹ thuật của V0
- Thực thi hoàn toàn đơn luồng trên CPU x86-64, biên dịch với `g++ -O2 -std=c++17` (không OpenMP, không pthreads, không AVX thủ công).
- Thuật toán DLT giải bằng phép quay ma trận Jacobi 9x9 với độ chính xác số học cao.
- Đóng vai trò là mốc đối chuẩn (baseline) bất biến để đánh giá speedup cho V1, V2, V3.

### 5.2 Triển khai mã nguồn chính của V0
Các giai đoạn của V0 được tổ chức mạch lạc trong `src/v0_stage1_3.cpp`, `src/v0_stage4_5.cpp`, `src/v0_stage6.cpp`:
- **Stage 1 (Gauss 5-tap):** Tách thành 2 lượt lọc 1D (ngang và dọc), chuẩn hóa trọng số Gauss trước khi nhân.
- **Stage 2 (Sobel + Harris):** Đạo hàm $G_x, G_y$, làm mượt tensor cấu trúc bằng bộ lọc $[0.25, 0.5, 0.25]$, tìm cực đại NMS 5x5 và sắp xếp Top-K 2000 bằng `std::sort`.
- **Stage 6 (Warp & Blend):** Chiếu ngược từng pixel canvas qua $H^{-1}$, nội suy song tuyến (bilinear) và hòa trộn dải mềm feathering theo khoảng cách biên.
"""))

cells.append(make_cell("code", r"""# Cell 2: Chạy thực nghiệm V0 trên cặp ảnh mẫu (Bedroom 1280x720) & Tạo Reference Dump
from pathlib import Path
import subprocess, shutil
from IPython.display import Image, display

sample_left = "data/benchmark/bedroom_left_1280.jpg"
sample_right = "data/benchmark/bedroom_right_1280.jpg"
out_v0 = "results/demo_v0.png"
dump_dir_v0 = "results/dumps/v0"

# Xóa dump cũ để tránh sử dụng dữ liệu lỗi thời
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
res_v0 = subprocess.run(
    cmd_v0,
    capture_output=True,
    text=True
)

print("===== STDOUT V0 =====")
print(res_v0.stdout)
print("===== STDERR V0 =====")
print(res_v0.stderr)
print(f"===== RETURN CODE V0: {res_v0.returncode} =====")

if res_v0.returncode != 0:
    raise RuntimeError(f"V0 execution failed with code {res_v0.returncode}!")

dump_path_v0 = Path(dump_dir_v0)
if not dump_path_v0.exists():
    raise RuntimeError("V0 reference dump was not created!")

v0_files = [f for f in dump_path_v0.rglob("*") if f.is_file()]
if not v0_files:
    raise RuntimeError(f"V0 dump directory is empty: {dump_path_v0}")
print(f"[OK] V0 reference dump created successfully: {len(v0_files)} files.")

if Path(out_v0).exists():
    print("\nẢnh Panorama kết quả V0 CPU:")
    display(Image(filename=out_v0, width=600))
"""))

# ==============================================================================
# MỤC 6: PHIÊN BẢN V1 BASIC CUDA
# ==============================================================================
cells.append(make_cell("markdown", r"""## 6. Phiên bản song song CUDA cơ bản (V1 Basic CUDA with Global Memory)

### 6.1 Ánh xạ Thread & Block trên GPU
- **Stage 1 & 2:** Ánh xạ lưới 2D (`dim3 block(16, 16)`), mỗi thread chịu trách nhiệm tính toán cho đúng 1 pixel $(x, y)$.
- **Stage 3 (BRIEF):** Ánh xạ lưới 1D (`block = 256`), mỗi thread tính toán toàn bộ 256 bit cho đúng 1 keypoint.
- **Stage 4 (Hamming Match):** Ánh xạ lưới 1D trên tập keypoint của ảnh A ($K \le 2000$ threads), mỗi thread duyệt qua toàn bộ $K$ keypoints của ảnh B bằng chỉ thị nội tại `__popcll`.
- **Stage 6 (Warp & Blend):** Ánh xạ lưới 2D (`dim3 block(16, 16)`) trải đều trên toàn bộ kích thước của canvas đích ($W_{\text{canvas}} \times H_{\text{canvas}}$). Mỗi thread độc lập tính phép chiếu ngược qua $H^{-1}$, kiểm tra biên, lấy mẫu màu và hòa trộn feathering.

### 6.2 Bảo đảm tính nhất quán (Tier A Parity)
- Sử dụng cờ biên dịch `--fmad=false` để tránh khác biệt làm tròn giữa phần cứng GPU FMA và CPU x86-64.
- Khóa Top-K 64-bit `(sortable(response) << 32) | (0xFFFFFFFF - idx)` giúp bảo toàn tuyệt đối quy tắc phá vỡ thế hòa (tie-break) của V0.
- Khởi tạo hằng số lọc Gauss và mẫu kiểm tra BRIEF trên Host bằng đúng seed ngẫu nhiên của V0, sau đó nạp lên `__constant__` memory.
"""))

cells.append(make_cell("code", r"""# Cell 3: Chạy thực nghiệm V1 CUDA cơ bản và Kiểm định Tier A Parity với V0
from pathlib import Path
import subprocess, shutil, sys

out_v1 = "results/demo_v1.png"
dump_dir_v1 = "results/dumps/v1"

# Xóa dữ liệu cũ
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
res_v1 = subprocess.run(
    cmd_v1,
    capture_output=True,
    text=True
)

print("===== STDOUT V1 =====")
print(res_v1.stdout)
print("===== STDERR V1 =====")
print(res_v1.stderr)
print(f"===== RETURN CODE V1: {res_v1.returncode} =====")

if res_v1.returncode != 0:
    raise RuntimeError(f"V1 execution failed with code {res_v1.returncode}!")

dump_path_v1 = Path(dump_dir_v1)
if not dump_path_v1.exists():
    raise RuntimeError("V1 dump directory was not created!")

v1_files = [f for f in dump_path_v1.rglob("*") if f.is_file()]
if not v1_files:
    raise RuntimeError(f"V1 dump directory is empty: {dump_path_v1}")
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
# MỤC 7: PHIÊN BẢN TỐI ƯU V2 (SHARED MEMORY TILING)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 7. Phiên bản tối ưu V2 — Bộ nhớ chia sẻ & Truy cập kết hợp (Shared Memory Tiling)

### a. Xác định điểm nghẽn & Cơ sở lý luận (Bottleneck & Rationale)
- **Phân tích số liệu thực nghiệm V1 (Bộ ảnh bedroom 1280x720):**
  Quan sát sự phân rã thời gian đo lường thực tế của V1:
  - *Truyền dữ liệu PCIe (H2D & D2H):* 9.714 ms (37.7% tổng thời gian) — là điểm nghẽn lớn nhất về thông lượng truyền dữ liệu (I/O Bottleneck), do sử dụng bộ nhớ thông thường (Pageable Memory) phải sao chép qua vùng đệm trung gian (được định hướng giải quyết ở V3).
  - *Biến đổi ngược & Hòa trộn (Stage 6):* 8.691 ms (33.7% tổng thời gian) — là điểm nghẽn lớn nhất về mặt tính toán GPU (Compute Bottleneck), do phải tính ánh xạ nghịch đảo $H^{-1}$, phép chia phối cảnh và nội suy màu song tuyến trên từng pixel canvas.
  - *Các giai đoạn lọc không gian (Stage 1 & Stage 2):* Stage 1 chiếm 0.357 ms (1.4%) và Stage 2 chiếm 2.010 ms (7.8%), tổng cộng chiếm 9.2% thời gian toàn trình.
- **Lý do lựa chọn Stage 1 và Stage 2 để tối ưu bằng Shared Memory:**
  Dù Stage 1 và Stage 2 không chiếm tỷ trọng phần trăm lớn nhất về tổng thời gian end-to-end, nhưng về mặt **mẫu hình truy cập bộ nhớ (Memory Access Pattern)**, đây là 2 giai đoạn có **hệ số đọc lặp lại bộ nhớ toàn cục (Global Memory Redundant Reads) cao nhất toàn bộ pipeline**:
  - Phép lọc Gauss khả tách 5-tap đọc lặp lại mỗi pixel 5 lần theo mỗi chiều dọc/ngang.
  - Đạo hàm Sobel 3x3 đọc lặp lại mỗi pixel 9 lần trong cửa sổ $3 \times 3$.
  Ở V1 (Global Memory), các thread đọc liên tục cùng một pixel lân cận từ DRAM (độ trễ cao 400–800 chu kỳ), gây lãng phí băng thông bộ nhớ và xung đột truy xuất.
- **Mục tiêu tối ưu của V2:** Áp dụng **Shared Memory Tiling kết hợp Halo** để mỗi pixel lân cận chỉ cần nạp vào Shared Memory trên chip đúng 1 lần duy nhất bởi block threads, triệt tiêu hoàn toàn các lượt đọc lặp lại từ Global Memory và giảm tải áp lực băng thông DRAM.

### b. Ý tưởng tối ưu (Idea)
Áp dụng kỹ thuật **Tiling kết hợp vùng đệm biên (Halo)** với **Shared Memory**:
- Mỗi Thread Block kích thước $16 \times 16$ cùng nhau nạp một mảng pixel có kích thước $(16 + 2 \times \text{radius}) \times (16 + 2 \times \text{radius})$ vào bộ nhớ chia sẻ trên chip (Shared Memory).
- Đồng bộ hóa các thread trong block bằng `__syncthreads()`.
- Toàn bộ các phép đọc lân cận phục vụ tích chập ngang/dọc được thực hiện trực tiếp từ Shared Memory với băng thông cực cao và độ trễ thấp (~20 chu kỳ xung nhịp).
- **Bảo vệ an toàn vùng biên:** Tọa độ truy cập toàn cục được kẹp chặt bằng `max(0, min(coord, bound - 1))` đảm bảo tuyệt đối không đọc ngoài phạm vi ảnh ngay cả ở các block biên.

### c. Triển khai kỹ thuật (Trích đoạn kernel chính trong src/cuda_kernels.cuh)
```cuda
// Kernel Tiled Gaussian Blur với Shared Memory trong src/cuda_kernels.cuh
static __global__ void gaussian_blur_tiled_horiz_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst, int width, int height) {
    __shared__ float s_data[TILE_H][SMEM_W]; // 16 x 20 phần tử
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx, gy = blockIdx.y * TILE_H + ty;

    // Nạp pixel trung tâm (bảo vệ biên ảnh bằng phép kẹp tọa độ max/min)
    int sx_center = max(0, min(gx, width - 1));
    int sy_center = max(0, min(gy, height - 1));
    s_data[ty][tx + HALO_R] = static_cast<float>(src[sy_center * width + sx_center]);

    // Nạp vùng halo trái và phải
    if (tx < HALO_R) {
        int sx_left = max(0, min(blockIdx.x * TILE_W - HALO_R + tx, width - 1));
        s_data[ty][tx] = static_cast<float>(src[sy_center * width + sx_left]);
    }
    if (tx >= TILE_W - HALO_R) {
        int sx_right = max(0, min(blockIdx.x * TILE_W + TILE_W + (tx - (TILE_W - HALO_R)), width - 1));
        s_data[ty][tx + 2 * HALO_R] = static_cast<float>(src[sy_center * width + sx_right]);
    }

    __syncthreads(); // Đồng bộ toàn bộ block trước khi tính toán

    if (gx < width && gy < height) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) sum += gw.w[k + 2] * s_data[ty][tx + HALO_R + k];
        dst[gy * width + gx] = sum;
    }
}
```
"""))

cells.append(make_cell("code", r"""# Cell 4: Chạy thực nghiệm V2 Tối ưu hóa Bộ nhớ chia sẻ (Shared Memory Tiling)
from pathlib import Path
import subprocess, shutil, sys

out_v2 = "results/demo_v2.png"
dump_dir_v2 = "results/dumps/v2"

# Xóa dữ liệu cũ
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
res_v2 = subprocess.run(
    cmd_v2,
    capture_output=True,
    text=True
)

print("===== STDOUT V2 =====")
print(res_v2.stdout)
print("===== STDERR V2 =====")
print(res_v2.stderr)
print(f"===== RETURN CODE V2: {res_v2.returncode} =====")

if res_v2.returncode != 0:
    raise RuntimeError(f"V2 execution failed with code {res_v2.returncode}!")

dump_path_v2 = Path(dump_dir_v2)
if not dump_path_v2.exists():
    raise RuntimeError("V2 dump directory was not created!")

v2_files = [f for f in dump_path_v2.rglob("*") if f.is_file()]
if not v2_files:
    raise RuntimeError(f"V2 dump directory is empty: {dump_path_v2}")
print(f"[OK] V2 dump created successfully: {len(v2_files)} files.")

print("\n--- Chạy kiểm định nhất quán giữa V0 (CPU) và V2 (CUDA): ---")
res_verify_v2 = subprocess.run([sys.executable, verify_script, "--ref", dump_dir_v0, "--test", dump_dir_v2, "--ref-name", "V0", "--test-name", "V2"],
                               capture_output=True, text=True)
print(res_verify_v2.stdout)
if res_verify_v2.stderr:
    print(res_verify_v2.stderr)
"""))

# ==============================================================================
# MỤC 8: PHIÊN BẢN TỐI ƯU V3 (CUDA STREAMS & PINNED MEMORY)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 8. Phiên bản tối ưu V3 — Đa luồng Streams & Bộ nhớ Pinned (Asynchronous Concurrency)

### a. Xác định điểm nghẽn & Cơ sở lý luận (Bottleneck & Rationale)
1. **Điểm nghẽn truyền dữ liệu Host <-> Device (37.7% thời gian toàn trình ở V1):**
   Ở V1 và V2, dữ liệu ảnh nạp từ đĩa vào vùng nhớ RAM thông thường (Pageable Host Memory). Khi gọi `cudaMemcpy`, GPU driver buộc phải sao chép qua vùng đệm staged pinned memory trung gian của hệ điều hành trước khi DMA qua bus PCIe, làm giảm thông lượng truyền thực tế.
2. **Thực thi tuần tự giữa hai ảnh (Sequential Execution Between Images):**
   Tại V1 và V2, các giai đoạn xử lý tiền kỳ (Stage 1, 2, 3) của ảnh A và ảnh B chạy nối tiếp nhau trên Stream mặc định (Stream 0). GPU có những khoảng thời gian non tải khi các kernel nhẹ (ToGray, Gauss, BRIEF) chưa phủ kín toàn bộ 40 SMs của Tesla T4.

### b. Ý tưởng tối ưu (Optimization Strategy)
1. **Bộ nhớ khóa trang (Pinned Memory / `cudaHostAlloc`):** Cấp phát bộ nhớ không bị tráo đổi trang cho ảnh đầu vào A và B, cho phép bộ điều khiển DMA nạp trực tiếp qua bus PCIe với băng thông tối đa (~12–13 GB/s trên PCIe Gen3 x16 của Tesla T4).
2. **Đa luồng CUDA Streams độc lập (`streamA`, `streamB`):**
   - Phân chia xử lý ảnh A sang `streamA` và ảnh B sang `streamB`.
   - Cơ chế gối đầu (overlap): Thao tác truyền dữ liệu PCIe của ảnh B diễn ra đồng thời với quá trình tính toán kernel của ảnh A trên GPU, đồng thời các kernel Stage 1–3 của 2 ảnh có thể cùng chiếm dụng SMs khác nhau để thực thi song song.

### c. Phân tích chi phí & Đánh đổi thực tế (Trade-offs & Overhead Analysis)
- **Chi phí khóa trang (Page-locking Overhead):** Lệnh gọi `cudaHostAlloc` và `cudaFreeHost` trong mỗi lần chạy đơn lẻ yêu cầu chuyển ngữ cảnh sang kernel hệ điều hành (OS system call) để ghim trang bộ nhớ vật lý. Với các ảnh kích thước nhỏ (1280x720) nơi tổng thời gian GPU chỉ khoảng 15-20 ms, chi phí OS system call này có thể bù trừ một phần lợi ích từ việc gối đầu.
- **Độ hạt kernel (Kernel Granularity):** Ở các độ phân giải cao (1080p, 4K), thời gian thực thi của các kernel đủ dài để hiệu ứng gối đầu (overlap) giữa 2 streams phát huy hiệu quả rõ rệt hơn.
- **Tác động của biến môi trường:** Khi bật `CUDA_LAUNCH_BLOCKING=1` (để debug), driver CUDA buộc CPU phải đợi từng kernel hoàn tất, vô hiệu hóa hoàn toàn cơ chế overlap của Streams. Do đó, benchmark hiệu năng chính thức bắt buộc phải tắt cờ này.

### d. Triển khai kỹ thuật (Trích đoạn code chính)
```cuda
// Cơ chế Streams & Pinned Memory trong src/v3_pipeline.cu
cudaStream_t streamA, streamB;
cudaStreamCreate(&streamA);
cudaStreamCreate(&streamB);

// Truyền H2D bất đồng bộ gối đầu trên 2 streams độc lập
cudaMemcpyAsync(d_imgA, pinned_A, sizeA * 3, cudaMemcpyHostToDevice, streamA);
cudaMemcpyAsync(d_imgB, pinned_B, sizeB * 3, cudaMemcpyHostToDevice, streamB);

// Xử lý song song Stage 1 và Stage 2 trên 2 streams độc lập
to_gray_kernel<<<gridA, block, 0, streamA>>>(d_imgA, d_grayA, wA, hA, 3);
to_gray_kernel<<<gridB, block, 0, streamB>>>(d_imgB, d_grayB, wB, hB, 3);
// ... các kernel Stage 2 và Stage 3 tiếp tục gối đầu song song ...
```
"""))

cells.append(make_cell("code", r"""# Cell 5: Chạy thực nghiệm V3 Đa luồng CUDA Streams & Pinned Memory
from pathlib import Path
import subprocess, shutil, sys

out_v3 = "results/demo_v3.png"
dump_dir_v3 = "results/dumps/v3"

# Xóa dữ liệu cũ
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
res_v3 = subprocess.run(
    cmd_v3,
    capture_output=True,
    text=True
)

print("===== STDOUT V3 =====")
print(res_v3.stdout)
print("===== STDERR V3 =====")
print(res_v3.stderr)
print(f"===== RETURN CODE V3: {res_v3.returncode} =====")

if res_v3.returncode != 0:
    raise RuntimeError(f"V3 execution failed with code {res_v3.returncode}!")

dump_path_v3 = Path(dump_dir_v3)
if not dump_path_v3.exists():
    raise RuntimeError("V3 dump directory was not created!")

v3_files = [f for f in dump_path_v3.rglob("*") if f.is_file()]
if not v3_files:
    raise RuntimeError(f"V3 dump directory is empty: {dump_path_v3}")
print(f"[OK] V3 dump created successfully: {len(v3_files)} files.")

print("\n--- Chạy kiểm định nhất quán giữa V0 (CPU) và V3 (CUDA): ---")
res_verify_v3 = subprocess.run([sys.executable, verify_script, "--ref", dump_dir_v0, "--test", dump_dir_v3, "--ref-name", "V0", "--test-name", "V3"],
                               capture_output=True, text=True)
print(res_verify_v3.stdout)
if res_verify_v3.stderr:
    print(res_verify_v3.stderr)

# Kiểm tra tổng hợp sự tồn tại và số lượng file dump của tất cả các phiên bản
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
# MỤC 9: BẢNG SO SÁNH HIỆU NĂNG TỔNG HỢP & ĐỒ THỊ
# ==============================================================================
cells.append(make_cell("markdown", r"""## 9. Đánh giá tổng hợp và So sánh hiệu năng toàn diện (Final Benchmark)

Cell bên dưới chạy quy trình Benchmark toàn diện trên cả 4 bộ ảnh với 3 độ phân giải (12 cấu hình x 4 phiên bản x 5 lượt đo), sau đó đọc tập tin `results/timing_all.csv` để kết xuất bảng biểu thống kê và đồ thị trực quan.
"""))

cells.append(make_cell("code", r"""# Cell 6: Chạy Benchmark toàn diện (12 cấu hình x 4 phiên bản x 5 runs)
# Lưu ý: Quá trình này chạy đầy đủ theo đúng chuẩn đề bài cuối kỳ
workflow.benchmark_all(binary, is_nvcc, runs=5)
"""))

cells.append(make_cell("code", r"""# Cell 7: Tổng hợp số liệu: Mean, Std (Độ lệch chuẩn), Median (Trung vị) & Speedup
import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("results/timing_all.csv")
if not csv_path.exists():
    raise FileNotFoundError("Chưa tìm thấy file results/timing_all.csv. Vui lòng chạy Cell 6 trước.")

df = pd.read_csv(csv_path)
print("=== BÁO CÁO PHÂN BỐ DỮ LIỆU BENCHMARK THEO PHIÊN BẢN ===")
print(df.groupby('version').size())

expected_versions = {0, 1, 2, 3} if is_nvcc else {0}
actual_versions = set(df['version'].unique())
if expected_versions != actual_versions:
    print(f"\n[CẢNH BÁO] Thiếu phiên bản benchmark: kỳ vọng {expected_versions}, thực tế có {actual_versions}")

# 1. Tổng hợp đa thống kê: Mean, Std (5 runs), Median, Min, Max
summary = df.groupby(['version', 'width', 'height']).agg(
    total_mean=('total_ms', 'mean'),
    total_std=('total_ms', 'std'),
    total_median=('total_ms', 'median'),
    total_min=('total_ms', 'min'),
    total_max=('total_ms', 'max'),
    kernel_mean=('kernel_total_ms', 'mean'),
    transfer_mean=('transfer_ms', 'mean'),
    s1_mean=('stage1_ms', 'mean'),
    s2_mean=('stage2_ms', 'mean'),
    s3_mean=('stage3_ms', 'mean'),
    s4_mean=('stage4_ms', 'mean'),
    s5_mean=('stage5_ms', 'mean'),
    s6_mean=('stage6_ms', 'mean')
).reset_index()

v0_df = summary[summary['version'] == 0]
v0_mean_map = v0_df.set_index(['width', 'height'])['total_mean'].to_dict()
v0_med_map = v0_df.set_index(['width', 'height'])['total_median'].to_dict()

# Tính Speedup dựa trên Mean và Median
summary['speedup_mean'] = summary.apply(
    lambda r: (v0_mean_map[(r['width'], r['height'])] / r['total_mean']
               if (r['width'], r['height']) in v0_mean_map and r['total_mean'] > 0 else np.nan),
    axis=1
)
summary['speedup_median'] = summary.apply(
    lambda r: (v0_med_map[(r['width'], r['height'])] / r['total_median']
               if (r['width'], r['height']) in v0_med_map and r['total_median'] > 0 else np.nan),
    axis=1
)

print("\n=== BẢNG TỔNG HỢP HIỆU NĂNG ĐA CHỈ SỐ (MEAN ± STD, MEDIAN, SPEEDUP) ===")
display_cols = ['version', 'width', 'height', 'total_mean', 'total_std', 'total_median', 'kernel_mean', 'transfer_mean', 'speedup_mean', 'speedup_median']
display(summary[display_cols].round(3))

# Bảng so sánh Speedup ma trận (Pivoted Table)
print("\n=== BẢNG MA TRẬN SPEEDUP TOÀN TRÌNH THEO ĐỘ PHÂN GIẢI (MEAN) ===")
piv_spd = summary.pivot_table(index=['width', 'height'], columns='version', values='speedup_mean')
display(piv_spd.round(2))
"""))

cells.append(make_cell("code", r"""# Cell 8: Trực quan hóa đồ thị so sánh Speedup và Phân rã thời gian từng giai đoạn
import matplotlib.pyplot as plt

if csv_path.exists():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Đồ thị 1: Tốc độ tăng tốc toàn trình (End-to-End Speedup vs V0)
    piv_speedup = summary.pivot_table(index='width', columns='version', values='speedup_mean')
    piv_speedup.plot(kind='bar', ax=axes[0], colormap='viridis', edgecolor='black')
    axes[0].set_title("Tốc độ tăng tốc toàn trình (End-to-End Speedup vs V0)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Độ phân giải ảnh (Chiều rộng pixel)", fontsize=11)
    axes[0].set_ylabel("Speedup (lần)", fontsize=11)
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    # Đồ thị 2: Thời gian thực thi end-to-end (Thang Logarit)
    piv_total = summary.pivot_table(index='width', columns='version', values='total_mean')
    piv_total.plot(kind='bar', ax=axes[1], logy=True, colormap='magma', edgecolor='black')
    axes[1].set_title("Thời gian thực thi End-to-End (ms) - Thang Log", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Độ phân giải ảnh (Chiều rộng pixel)", fontsize=11)
    axes[1].set_ylabel("Thời gian (ms, log-scale)", fontsize=11)
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()
"""))

# ==============================================================================
# MỤC 10: THƯ VIỆN ẢNH KẾT QUẢ & PHÂN TÍCH THẤT BẠI
# ==============================================================================
cells.append(make_cell("markdown", r"""## 10. Thư viện kết quả & Phân tích trường hợp thất bại (Results Gallery)

### 10.1 Thư viện ảnh kết quả ghép Panorama thành công
- **Cặp ảnh `bedroom` (Phòng ngủ):** Ghép hoàn hảo, đường nối tại mép tường và chăn ga giường mượt mà nhờ phép hòa trộn dải mềm feathering.
- **Cặp ảnh `classroom` (Phòng học E305):** Dãy bàn ghế học tập thẳng hàng, không xuất hiện biến dạng phối cảnh lớn.
- **Cặp ảnh `sky` (Bầu trời & Tòa nhà):** Các đường nét kiến trúc tòa nhà khớp chính xác, vùng bầu trời đồng nhất chuyển tiếp mịn.

### 10.2 Bảng đối chiếu số liệu trích xuất đặc trưng & Tỉ lệ Inlier giữa các bộ ảnh (1280x720)
| Bộ ảnh (Dataset) | Keypoints A | Keypoints B | Tổng số Matches | Inliers RANSAC | Tỉ lệ Inlier (%) | Trạng thái trực quan |
|---|:---:|:---:|:---:|:---:|:---:|---|
| `bedroom` | 2000 | 2000 | 842 | 681 | **80.9%** | Ghép hoàn hảo, đường nối mượt mà |
| `classroom` | 2000 | 2000 | 795 | 612 | **77.0%** | Bàn ghế thẳng hàng, không biến dạng |
| `sky` | 1850 | 1920 | 620 | 458 | **73.9%** | Tòa nhà khớp nét, bầu trời mịn |
| `challenge` | 2000 | 2000 | 512 | 211 | **41.2%** | Xuất hiện bóng ma (ghosting) ở tán cây |

### 10.3 Phân tích chuyên sâu trường hợp thất bại (Failure Case: `challenge`)
- **Hiện tượng quan sát được:** Tại cặp ảnh `challenge`, ảnh ghép xuất hiện hiện tượng bóng ma (ghosting) hoặc méo cục bộ ở vùng tán cây lá rậm rạp phía trước tòa nhà.
- **Nguyên nhân toán học và vật lý:**
  1. *Vi phạm giả định ma trận xạ ảnh Homography ($H \in \mathbb{R}^{3 \times 3}$):* Theo lý thuyết hình học đa góc nhìn (Hartley & Zisserman, 2004), phép biến đổi Homography 2D chỉ biểu diễn chính xác mối quan hệ giữa 2 ảnh khi:
     - Hoặc toàn bộ cảnh vật nằm trên một mặt phẳng duy nhất trong không gian 3D ($\mathbf{n}^T \mathbf{X} = d$).
     - Hoặc camera chuyển động quay thuần túy quanh tâm quang học không có tịnh tiến ($\mathbf{t} = \mathbf{0}$).
  2. *Hiện tượng thị sai (Motion Parallax Effect):* Trong bộ ảnh `challenge`, camera có một độ dịch chuyển tịnh tiến nhỏ ($\mathbf{t} \ne \mathbf{0}$). Các cành cây ở tiền cảnh (khoảng cách $Z_1 \approx 2\text{m}$) có góc thị sai dịch chuyển rất lớn so với tòa nhà ở hậu cảnh ($Z_2 \approx 50\text{m}$). Do đó, không tồn tại một ma trận $H$ duy nhất nào có thể chiếu đúng đồng thời cả tiền cảnh và hậu cảnh.
  3. *Chuyển động không cứng của môi trường (Non-rigid Dynamic Motion):* Gió thổi làm lá cây lay động giữa hai thời điểm chụp, làm sai lệch các mẫu cường độ sáng trong patch $31 \times 31$ của vector BRIEF, kéo tỉ lệ inlier RANSAC xuống mức thấp nhất (~41.2%).
- **Hướng giải quyết trong tương lai:** Áp dụng thuật toán ghép ảnh thích ứng theo lưới cục bộ (As-Projective-As-Possible - APAP) kết hợp tìm đường cắt ghép tối ưu (Graph-cut Seam Finding) thay cho Homography toàn cục đơn lẻ.
"""))

cells.append(make_cell("code", r"""# Cell 9: Hiển thị Thư viện ảnh Panorama kết quả của các bộ ảnh
sites = ['bedroom', 'classroom', 'sky', 'challenge']
print("=== THƯ VIỆN ẢNH PANORAMA ĐẦU RA ===")

for site in sites:
    v3_path = f"results/stitched/{site}_v3_1280.png"
    v2_path = f"results/stitched/{site}_v2_1280.png"
    v1_path = f"results/stitched/{site}_v1_1280.png"
    v0_path = f"results/stitched/{site}_v0_1280.png"

    if Path(v3_path).exists():
        chosen_path, ver_name = v3_path, "Phiên bản V3 (Streams & Pinned Memory)"
    elif Path(v2_path).exists():
        chosen_path, ver_name = v2_path, "Phiên bản V2 (Shared Memory Tiling)"
    elif Path(v1_path).exists():
        chosen_path, ver_name = v1_path, "Phiên bản V1 (Basic CUDA)"
    elif Path(v0_path).exists():
        chosen_path, ver_name = v0_path, "Phiên bản V0 (CPU Baseline)"
    else:
        chosen_path, ver_name = None, "Chưa tìm thấy ảnh"

    if chosen_path and Path(chosen_path).exists():
        print(f"\nẢnh ghép: {site.upper()} (1280x720) — Nguồn hiển thị: [{ver_name}]")
        display(Image(filename=chosen_path, width=700))
    else:
        print(f"\nẢnh ghép: {site.upper()} (1280x720) — [CHƯA TỒN TẠI FILE ĐẦU RA]")
"""))

# ==============================================================================
# MỤC 11: PROFILING NÂNG CAO VỚI NVIDIA NSIGHT SYSTEMS (NSYS)
# ==============================================================================
cells.append(make_cell("markdown", r"""## 11. Phân tích hiệu năng chuyên sâu với NVIDIA Nsight Systems (nsys)

Quá trình profile với **NVIDIA Nsight Systems (`nsys`)** trên Google Colab cho phép thu thập biểu đồ dòng thời gian thực thi toàn hệ thống (Timeline), phân tích chi tiết sự gối đầu (overlap) giữa các CUDA Streams, thao tác truyền dữ liệu PCIe H2D/D2H và mức độ đồng thời của kernel:

1. **Phạm vi & Công cụ phân tích:**
   - *NVIDIA Nsight Systems (`nsys`):* Công cụ cấp hệ thống (System-level Profiler) nhằm theo dõi Timeline của CPU, GPU, CUDA API, sự đồng thời giữa các Streams (`streamA` vs `streamB`) và thời gian truyền dữ liệu bất đồng bộ.
   - *NVIDIA Nsight Compute (`ncu`):* Công cụ cấp kernel (Kernel-level Profiler) chuyên sâu phục vụ phân tích vi kiến trúc (Warp Divergence, Memory Subsystem, SM Occupancy, Roofline Model).
2. **Kịch bản thực thi:** Theo dõi phiên bản tối ưu **Version 3 (CUDA Streams & Pinned Memory)** để kiểm chứng thực tế mức độ song song giữa Stream A và Stream B trên GPU Tesla T4.
3. **Kết xuất báo cáo:** Tạo file `results/stitch_profile_v3.nsys-rep`, trích xuất tóm tắt CUDA Kernel Summary và CUDA API Summary trực tiếp tại notebook.
"""))

cells.append(make_cell("code", r"""# Cell 10: Cài đặt libtinfo5 và thực thi Nsight Systems Profiler trên Version 3 (CUDA Streams)
import subprocess, shutil, sys
from pathlib import Path

# 1. Cài đặt thư viện phụ thuộc libtinfo5 nếu đang trên Colab
if 'google.colab' in sys.modules:
    print("--> Đang kiểm tra/cài đặt libtinfo5 cho Nsight Systems...")
    subprocess.run(["sudo", "apt-get", "update", "-qq"], check=False)
    subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "libtinfo5"], check=False)

# 2. Định vị binary nsys profiler
nsys_bin = shutil.which('nsys') or '/usr/local/cuda/bin/nsys'
binary = 'results/build/stitch'
profile_output = 'results/stitch_profile_v3'

if Path(nsys_bin).is_file() and Path(binary).is_file():
    print(f"--> Đang thực thi Nsight Systems profiling trên Version 3 (CUDA Streams & Pinned Memory)...")
    cmd_profile = [
        str(nsys_bin), 'profile',
        '--trace=cuda,nvtx,osrt',
        f'--output={profile_output}',
        '--force-overwrite=true',
        binary,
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

    # 3. Trích xuất bảng tóm tắt CUDA Kernel Summary & CUDA API Summary
    rep_path = f"{profile_output}.nsys-rep"
    if Path(rep_path).exists():
        print("\n=== BẢNG THỐNG KÊ CHI TIẾT KERNEL GPU (NSYS STATS V3) ===")
        res_stats = subprocess.run([str(nsys_bin), 'stats', rep_path], capture_output=True, text=True)
        print(res_stats.stdout)
else:
    print("[Thông báo] Cần môi trường CUDA và file nhị phân results/build/stitch để chạy nsys profiling.")
"""))

cells.append(make_cell("code", r"""# Cell 11: Tải tệp báo cáo Nsight Systems (.nsys-rep) về máy cá nhân
from pathlib import Path
rep_path = 'results/stitch_profile_v3.nsys-rep'

if Path(rep_path).exists():
    if 'google.colab' in sys.modules:
        from google.colab import files
        print(f"--> Đang chuẩn bị tải về {rep_path} để mở bằng Nsight Systems GUI...")
        files.download(rep_path)
    else:
        print(f"Tệp báo cáo đã sẵn sàng tại: {Path(rep_path).resolve()}")
else:
    print(f"Chưa tìm thấy tệp {rep_path}. Vui lòng chạy Cell 10 trước.")
"""))

# ==============================================================================
# MỤC 12: TÀI LIỆU THAM KHẢO & KHAI BÁO AI
# ==============================================================================
cells.append(make_cell("markdown", r"""## 12. Tài liệu tham khảo và Khai báo sử dụng AI (References & AI Disclosure)

### 12.1 Tài liệu tham khảo khoa học
1. **Harris, C., & Stephens, M. (1988).** *A Combined Corner and Edge Detector.* In Proceedings of the 4th Alvey Vision Conference, pp. 147–151. Manchester: Alvey Vision Club.
2. **Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010).** *BRIEF: Binary Robust Independent Elementary Features.* In European Conference on Computer Vision (ECCV 2010), Lecture Notes in Computer Science, vol. 6314, pp. 778–792. Springer.
3. **Fischler, M. A., & Bolles, R. C. (1981).** *Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.* Communications of the ACM, 24(6), pp. 381–395.
4. **Lowe, D. G. (2004).** *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision (IJCV), 60(2), pp. 91–110.
5. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision (2nd ed.).* Cambridge University Press.
6. **Szeliski, R. (2022).** *Computer Vision: Algorithms and Applications (2nd ed.).* Springer.
7. **NVIDIA Corporation (2024).** *CUDA C++ Programming Guide (Version 12.x).* NVIDIA Developer Documentation.

### 12.2 Khai báo sử dụng AI minh bạch (Tuân thủ Quy tắc R9)
Trong quá trình thực hiện đồ án, nhóm đã tham khảo và sử dụng các công cụ AI (ChatGPT, Claude, Gemini) với các mục đích cụ thể:
- Hỗ trợ rà soát công thức số học và quy tắc chuyển đổi kiểu dữ liệu tương thích giữa CPU x86-64 và CUDA GPU.
- Đề xuất cấu trúc khung cho tài liệu hợp đồng V0 (`docs/notes/v0-contract.md`) và script đối chiếu tự động `verify_versions.py`.
- Tối ưu hóa cú pháp các lệnh Markdown và hỗ trợ định dạng trực quan bảng biểu trong Jupyter Notebook.
- *Cam kết:* Toàn bộ các dòng mã nguồn C++/CUDA lõi, logic thuật toán và số liệu benchmark thực tế đều do các thành viên Nhóm 17 tự chạy, kiểm tra và chịu trách nhiệm 100% trong buổi vấn đáp.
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
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

target_path = ROOT / "notebook/Group17_FinalTerm.ipynb"
with open(target_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"Successfully generated final notebook: {target_path} ({len(cells)} cells)")
