# Panorama Stitching 
**Môn: Lập trình song song**  
**Nhóm 17 - TriCore**

---

## 1. Danh sách thành viên nhóm và phân công

| MSSV | Họ và Tên | Giai Đoạn | Phạm Vi Triển Khai |
| :--- | :--- | :--- | :--- |
| `23120393` | Cao Quốc Tuấn | **Giai đoạn 1 – 3** | Chuyển ảnh xám, làm mờ Gauss khả tách, phát hiện góc Harris, NMS, descriptor BRIEF-like 256-bit |
| `23120347` | Nguyễn Kim Quốc | **Giai đoạn 4 – 5** | So khớp Hamming, kiểm định tỉ số Lowe, đối sánh chéo, 4-point DLT, ước lượng Homography RANSAC |
| `23120403` | Huỳnh Trọng Viên | **Giai đoạn 6** | Tính canvas & offset, biến đổi ngược, nội suy song tuyến, hòa trộn dải mềm, đo benchmark |

---

## 2. Cấu trúc thư mục

```
tricore-panorama-stitching/
├── include/
│   ├── stb_image.h           # Thư viện đọc ảnh (bên thứ ba - stb)
│   └── stb_image_write.h     # Thư viện ghi ảnh (bên thứ ba - stb)
├── src/
│   ├── common.h              # Cấu trúc dữ liệu dùng chung (Image, Keypoint, Descriptor, Match, Homography, Params, StageTimes)
│   ├── cuda_utils.cuh        # Macro CUDA_CHECK, CudaTimer, truy vấn thông tin GPU
│   ├── versions.h            # Khai báo điểm vào (run_v0, run_v1, run_v2, run_v3)
│   ├── v0_stages.h           # Khai báo hàm cho 6 giai đoạn
│   ├── stb_impl.cpp          # Đơn vị biên dịch thư viện STB
│   ├── main.cu               # Phân tích CLI, đọc/ghi ảnh STB, warm-up + N lần đo, xuất CSV
│   ├── v0_sequential.cpp     # Điều phối pipeline tuần tự kèm đo thời gian std::chrono
│   ├── v0_stage1_3.cpp       # [THÀNH VIÊN A] Giai đoạn 1-3 (chuyển xám, làm mờ, điểm đặc trưng, vector mô tả)
│   ├── v0_stage4_5.cpp       # [THÀNH VIÊN B] Giai đoạn 4-5 (so khớp, DLT, RANSAC homography)
│   ├── v0_stage6.cpp         # [THÀNH VIÊN C] Giai đoạn 6 (biến đổi ngược & hòa trộn dải mềm)
│   ├── eval_homography.h     # Giao diện đánh giá sai số homography so với ground truth
│   └── eval_homography.cpp   # Tính sai số tái chiếu (4 góc + lưới 10x10)
├── scripts/
│   ├── fetch_stb.sh          # Tải thư viện header STB từ GitHub
│   ├── build.sh              # Biên dịch bằng nvcc (-O2 -std=c++17)
│   └── run_benchmark.sh      # Chạy benchmark tự động đa độ phân giải
├── notebook/
│   └── Group17_Midterm.ipynb # Báo cáo Jupyter giữa kỳ (Mục 3.1–3.7 + Định luật Amdahl)
├── data/
│   ├── raw/                  # Ảnh gốc, giữ nguyên từ nguồn chụp
│   └── benchmark/            # Ảnh benchmark theo quy ước <site>_left/right_<width>.jpg
├── results/                  # Ảnh ghép đầu ra và file CSV số liệu benchmark
├── Makefile
└── README.md
```

---

## 3. Yêu cầu môi trường

- **Trình biên dịch**: `nvcc` (CUDA Toolkit 11.8+ hoặc 12.x) với hỗ trợ C++17, hoặc GCC 9+ / Clang 10+ / MSVC 2019+ khi không có CUDA.
- **Thư viện phụ thuộc**: Chỉ dùng `stb_image` và `stb_image_write` - tự động tải về qua `scripts/fetch_stb.sh`.
- **Python**: Python 3.8+ với `pandas`, `numpy`, `matplotlib`, `Pillow`, `nbformat`, `nbclient`, `ipykernel` (dùng cho notebook phân tích).

### Tải thư viện phụ thuộc
```bash
bash scripts/fetch_stb.sh
```

---

## 4. Biên Dịch

### Google Colab
```bash
chmod +x scripts/*.sh
bash scripts/build.sh
# hoặc
make
```

### Windows (MSVC - không có nvcc)
```cmd
cl /std:c++17 /O2 /EHsc /Iinclude /Isrc /TP ^
   src\main.cu src\stb_impl.cpp src\v0_sequential.cpp ^
   src\v0_stage1_3.cpp src\v0_stage4_5.cpp src\v0_stage6.cpp ^
   src\eval_homography.cpp /Fepstitch.exe
```

---

## 5. Cách Sử Dụng

### Ghép ảnh panorama
```bash
./stitch <ảnh_trái> <ảnh_phải> <ảnh_đầu_ra> --version <0|1|2|...> [--runs N]
```

| Tham số | Mô tả |
| :--- | :--- |
| `<ảnh_trái>` | Đường dẫn đến ảnh tham chiếu A (RGB) |
| `<ảnh_phải>` | Đường dẫn đến ảnh nguồn B (RGB) cần biến đổi |
| `<ảnh_đầu_ra>` | Đường dẫn lưu ảnh kết quả (`.jpg` hoặc `.png`) |
| `--version <V>` | `0` = CPU tuần tự · `1` = CUDA cơ bản · `2` = Bộ nhớ chia sẻ |
| `--runs <N>` | Số lần chạy đo chính thức (mặc định: 5), luôn có 1 lần warm-up trước |

**Ví dụ:**
```bash
./stitch data/benchmark/36_left_1920.jpg \
         data/benchmark/36_right_1920.jpg \
         results/stitched/36_v0_1920.jpg \
         --version 0 --runs 5
```

### Test planar từ hai ảnh bất kỳ (chuẩn bị ảnh + build + ghép)

Chạy từ thư mục gốc repo; cần Python, Pillow và `nvcc` hoặc `g++`/`clang++` trong PATH.
Cài `pillow-heif` nếu ảnh là HEIC/HEIF (kể cả HEIC có đuôi `.jpg`):

```powershell
python -m pip install Pillow pillow-heif
python scripts/test_planar.py "D:\photos\left.jpg" "D:\photos\right.jpg" --name san_truong --width 1280
```

Script nhận A/B bằng hai đối số đầu, dùng lại helper của `prepare_benchmark.py`:
EXIF transpose → RGB → center crop 16:9 → resize trực tiếp từ crop gốc bằng LANCZOS,
JPEG quality 95; từ chối upscale. Sau đó tự build nếu binary thiếu/source mới hơn,
chạy đủ Stage 1–6 V0 với **`--projection planar`**, 1 warm-up + 5 lượt đo mặc định.
Không cần đổi tên hay chép ảnh vào `data/raw/` trước; ảnh gốc được giữ nguyên.

Output cho ví dụ trên:

- Input đã chuẩn bị: `data/benchmark/manual/san_truong/san_truong_left_1280.jpg`
  và `san_truong_right_1280.jpg`, kèm `resize_manifest.csv`.
- Panorama theo thư mục/quy ước notebook: `results/stitched/san_truong_v0_1280.png`.
- Log: `results/logs/manual/san_truong_1280.log`.
- Timing riêng: `results/manual/san_truong/timing_v0.csv`.

Input test nằm trong thư mục con để không tự lọt vào benchmark chính thức của notebook;
không thay `results/timing_v0.csv`, environment hay manifest chính. Gallery notebook hiện
liệt kê bốn site cố định nên chưa tự hiển thị tên test mới. Mở PNG output để xem.

```powershell
# Đủ cả ba cỡ như notebook; ảnh gốc phải đủ 3840x2160 sau crop:
python scripts/test_planar.py "D:\photos\left.jpg" "D:\photos\right.jpg" --name san_truong --all-sizes --overwrite
# Xem nhanh bằng 1 lượt đo; không dùng làm benchmark chính thức:
python scripts/test_planar.py "D:\photos\left.jpg" "D:\photos\right.jpg" --name test_nhanh --width 1280 --runs 1
```

Chọn `--width 1920`/`3840` nếu cần một cỡ khác. Dùng `--overwrite` để chạy lại cùng tên,
`--rebuild` để ép build. Script không cho dùng tên trùng site benchmark chính thức.
Nếu ghép thất bại, script trả mã lỗi và giữ log để chẩn đoán; không xuất ảnh fallback.

### So sánh planar / cylindrical (V0 CPU)

```bash
python scripts/compare_projections.py --build
# Thử tiêu cự khác, lưu riêng để giữ lần so sánh trước:
python scripts/compare_projections.py --binary results/projections/stitch.exe --sites 36 77 --focal-ratio 0.7 --output-dir results/projections_f07
```

Trên Linux/Colab, binary là `results/projections/stitch` (không có `.exe`).
Script build/test riêng, chạy cùng 4 cặp ảnh 1280, lưu ảnh hai chế độ, log, JSON và
gallery `results/projections/comparison.png`. Mỗi cặp được hiển thị **cùng tỉ lệ pixel**,
giữ đúng aspect ratio. Đây là thử hình ảnh (1 warm-up + 1 đo), không thay benchmark
chính thức trong `results/stitched/` và `results/timing_v0.csv`.

Chạy trực tiếp sau khi build; tạo thư mục output trước:

```bash
results/projections/stitch data/benchmark/36_left_1280.jpg data/benchmark/36_right_1280.jpg results/projections/36_planar.png --version 0 --runs 1 --projection planar
results/projections/stitch data/benchmark/36_left_1280.jpg data/benchmark/36_right_1280.jpg results/projections/36_cylindrical.png --version 0 --runs 1 --projection cylindrical --focal-px 1280
```

Windows dùng `results/projections/stitch.exe`. Mặc định vẫn `planar`;
`--focal-px` chỉ dùng với cylindrical, mặc định bằng chiều rộng ảnh A.
Khi đổi cỡ ảnh, cần đổi tiêu cự pixel cùng tỉ lệ. Xem
[thiết kế và giới hạn](docs/projections.md): cylindrical ở đây đổi **mặt dựng ảnh
trong Stage 6**, giữ nguyên H/matches, không phải pipeline prewarp từng ảnh rồi
ước lượng lại hình học. Correctness known-H vẫn chạy trong hệ tọa độ ảnh planar.

### Chế độ đánh giá homography tổng hợp
```bash
./stitch --eval-synthetic data/synthetic/source_1280.jpg tests/data/H_projective.txt --max-error-px 1 --save-synthetic results/synthetic/projective
```

Từ một ảnh gốc, chương trình crop hai ảnh có overlap (mỗi crop rộng 75% ảnh),
warp crop thứ hai bằng ma trận W trong file fixture. Ground truth tổng hợp là
`H_gt = T_crop * inverse(W)`, hướng B đã warp → A. File fixture là W, không phải
H_gt cuối cùng. Lưu A/B, H_gt, H_est và panorama để kiểm tra độc lập.
Thất bại nếu max corner error hoặc mean grid error vượt ngưỡng; 1 px là ngưỡng
kiểm thử nhóm chọn cho hai biến đổi nhẹ, không phải yêu cầu ngưỡng của thầy.

### Kiểm thử Stage 4–5 (Nguyễn Kim Quốc)

Trên Windows PowerShell, chạy từ thư mục dự án:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test_stage45.ps1 -Integration
```

Xem [hướng dẫn test Stage 4–5](docs/testing-stage45.md) để chạy unit test,
test ảnh thật, synthetic, đọc matches/inliers và hiểu giới hạn thuật toán.

---

## 6. Định Dạng Đầu Ra

Chương trình xuất:
1. **Log trạng thái** trên console (thông tin ảnh, phiên bản, tiến trình).
2. **Dòng CSV** máy đọc được cho mỗi lần chạy:
```
CSV,<version>,<width>,<height>,<stage1_ms>,...,<stage6_ms>,<transfer_ms>,<total_ms>
```
3. **Bảng tóm tắt timing** định dạng đẹp in ra console.

---

## 7. Chạy Benchmark Tự Động

```bash
bash scripts/run_benchmark.sh data/benchmark results/timing_v0.csv
```

Kết quả được lưu vào `results/timing_v0.csv` - sẵn sàng nhập vào notebook `notebook/Group17_Midterm.ipynb` để phân tích và vẽ biểu đồ.

### Dataset hiện có

`data/benchmark/` gồm `36`, `77`, `classroom`, `challenge`, mỗi cặp có đủ
1280×720, 1920×1080, 3840×2160 (24 JPEG). Các ảnh được resize trực tiếp từ
ảnh gốc đủ lớn, không upscale; xem `data/benchmark/resize_manifest.csv`.
Tên địa điểm thật và việc đăng ký 3 site chuẩn cần nhóm xác nhận bên ngoài repo.
`data/raw/para.jpg` là ảnh riêng cho synthetic, không phải cặp benchmark.
Xem [chuẩn bị dữ liệu](data/README.md).

## 8. Chạy lại đầy đủ giữa kỳ

```bash
python -m pip install Pillow pandas numpy matplotlib nbformat nbclient ipykernel
python scripts/midterm_workflow.py
```

Workflow build mới từ `src/` (ưu tiên nvcc, fallback g++/clang++), chạy test,
correctness crop + warp và 4 cặp × 3 cỡ × (1 warm-up + 5 lượt đo).
Kết quả: `results/timing_v0.csv` (60 dòng), `geometry.json`, `correctness.json`,
`environment.json`, `failures.json`, log trong `results/logs/`, ảnh trong
`results/stitched/`. Total đo toàn pipeline tính toán, không gồm đọc/ghi ảnh;
các stage có timer riêng. V0 luôn chạy CPU một luồng.

Mở `notebook/Group17_Midterm.ipynb` rồi Run all để tạo các bảng, gallery, hot-stage,
scaling và Amdahl từ kết quả vừa chạy; notebook gọi đúng workflow này.
V1–V3 chưa triển khai; kế hoạch V1 cuối cùng đưa cả 6 stage lên GPU.

### Thử trên Colab

1. Upload notebook từ gói `outputs/colab/Group17_Midterm.zip` lên Colab.
2. Chọn runtime (CPU đủ cho V0; GPU cho bước kiểm tra nvcc sau này).
3. Run all. Nếu chưa có repo trong runtime, cell setup sẽ yêu cầu upload ZIP đó;
   chọn ZIP có `src/`, `include/`, `scripts/`, `tests/`, `data/` đi kèm.
4. Đợi hoàn thành benchmark, kiểm tra mọi cell không có exception, 60 timing rows,
   hai synthetic PASS và gallery. Lưu lại notebook **cùng output Colab** để nộp.

Kết quả lưu trên máy hiện tại chỉ chứng minh CPU Run all tại máy đó;
chưa chứng minh đã chạy thành công trên Colab/nvcc. Quyền link Drive, đăng ký
site và việc nộp bài cần nhóm kiểm tra riêng.
