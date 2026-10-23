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
- **Python**: Python 3.8+ với `pandas`, `numpy`, `matplotlib` (dùng cho notebook phân tích).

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
./stitch data/benchmark/outdoor_left_1920.jpg \
         data/benchmark/outdoor_right_1920.jpg \
         results/stitched/outdoor_v0_1920.jpg \
         --version 0 --runs 5
```

### Chế độ đánh giá homography tổng hợp
```bash
./stitch --eval-synthetic <ảnh_kiểm_thử> <file_H_gt>
```

Chế độ này tạo ảnh B từ ảnh A theo `H_gt` (hướng B → A), chạy Stage 1–5
để ước lượng `H_est` và báo sai số thực tế. Mặc định thất bại nếu sai số góc
lớn nhất hoặc sai số lưới trung bình vượt 3 pixel; thay bằng `--max-error-px E`.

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

Ảnh gốc được lưu trong `data/raw/`:

- `outdoor_left_original.jpg`, `outdoor_right_original.jpg`: cặp ảnh dễ.
- `challenge_left_original.jpg`, `challenge_right_original.jpg`: cặp ảnh thử thách, có lệch cao độ và vùng chuyển động.

Ảnh dùng cho benchmark hiện có trong `data/benchmark/` ở các kích thước 1280 và 1920 pixel chiều rộng. Bản 3840 chưa được đưa vào vì ảnh gốc của nhóm không đủ độ phân giải sau crop 16:9. Cần bổ sung ảnh gốc có chiều rộng sau crop ít nhất 3840 pixel trước khi chạy bản Large.
