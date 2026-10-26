# Kiểm thử V0 và Stage 4–5

Chạy từ thư mục gốc repo. Cần C++17 (nvcc hoặc g++/clang++) và Python với
Pillow, pandas, numpy, matplotlib cho notebook. Không bật `-DNDEBUG` vì test
của nhóm dùng assert. V0 chạy CPU một luồng.

## Test nhanh phần Quốc

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File src/scripts/test_stage45.ps1
```

Linux/Colab:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude -Isrc src/tests/stage45_test.cpp src/v0_stage4_5.cpp -o /tmp/stage45_test
/tmp/stage45_test
```

Mong đợi `ALL STAGE 4-5 TESTS PASSED`. Bao phủ Hamming 256-bit, ratio strict
0.75, cross-check, tie/empty, DLT trên điểm kiểm tra độc lập, tọa độ lớn,
h[8]=0, điểm suy biến/nonfinite và RANSAC với 60 inlier nhiễu + 40 outlier.
Hồi quy phép nhân ma trận DLT được bắt bằng test hình học này.

## Chạy toàn bộ giữa kỳ

```bash
python src/scripts/midterm_workflow.py
```

Or PowerShell `src/scripts/test_stage45.ps1 -Integration`. Workflow build mới và chạy
smoke Stage 1–3, unit Stage 4–5, regression pipeline rồi synthetic và benchmark.
Chỉ build/test nhanh: `python src/scripts/midterm_workflow.py --build-only`.
Pipeline regression kiểm tra ảnh rỗng; metric dịch (3,4) = 5 px;
Stage 6 từ chối H singular/NaN/canvas quá lớn/horizon cắt ảnh; identity hợp lệ;
crop+warp có vị trí điểm và H_gt biết trước.

Benchmark: 36, 77, classroom, challenge × 1280/1920/3840; mỗi cấu hình 1 warm-up
và 5 lượt đo. CSV phải có 60 dòng; nếu một cấu hình thất bại thì workflow báo lỗi,
ghi `results/failures.json` và log, không công bố benchmark hoàn tất.
`results/environment.json` ghi compiler/CPU/source hash. Notebook tính các bảng
và Amdahl trực tiếp từ CSV. Timer total gồm điều phối giữa stage, không gồm I/O.

## Synthetic theo cách thầy Nghĩa mô tả

Nguồn hiện tại là `data/synthetic/source_1280.jpg`, tạo từ ảnh gốc `data/raw/hoda.heic`;
`source_manifest.json` lưu nguồn và checksum. Để chuẩn bị lại ảnh JPEG này:

```bash
python -m pip install Pillow pillow-heif
python src/scripts/prepare_synthetic_source.py
```

```powershell
.\results\build\stitch.exe --eval-synthetic data/synthetic/source_1280.jpg src/tests/data/H_projective.txt --max-error-px 1 --save-synthetic results/synthetic/projective
```

Trên Linux executable là `results/build/stitch`. Từ một ảnh gốc: crop trái A và
crop phải B (mỗi crop 75% chiều rộng, overlap 50% chiều rộng ảnh gốc), warp B
bằng **W thuận** đọc từ fixture. Ma trận thật B đã warp → A là
`H_gt = T_crop * inverse(W)`. Translation crop và warp đều phải có trong H_gt.
Lưu A.png, B.png, H_gt.txt, H_est.txt, panorama.png trong thư mục đã chọn.
File `src/tests/data/H_*.txt` giờ biểu diễn **W**, không phải H_gt cuối cùng.

Báo mean/max sai số tái chiếu 4 góc và mean sai số 100 điểm lưới (pixel).
Hai case translation/projective phải đạt ngưỡng 1 px nhóm chọn. Negative test
đặt ngưỡng 1e-9 để xác minh sai số vượt ngưỡng trả exit code khác 0.
Không so trực tiếp phần tử H vì H có thể nhân một hằng số vẫn tương đương.

## Đọc kết quả và giới hạn

`matches` là cặp qua matching, `inliers` là cặp có sai số B → A dưới 3 px.
Inlier index trỏ vào danh sách matches. Tỷ lệ inlier cao không phải độ chính xác
panorama hay % hoàn thành đồ án. Ảnh thật không có H ground truth.
Quan sát đường thẳng/cạnh nhà/vùng chồng lấp trong gallery; chuyển động, parallax,
exposure và một H cho nhiều mặt phẳng có thể gây bóng kép.

DLT dùng Hartley normalization + Jacobi eigensolver A^T A, không phải direct SVD;
điều kiện số kém hơn SVD. BRIEF-like chưa xoay patch; quay/scale lớn có thể thất bại.
RANSAC dùng seed cố định, sample 4 index khác nhau, refit tối đa 5 lần;
không tuyên bố chịu 50–80% outlier cho mọi dữ liệu.

`warp_and_blend` trả bool: invalid H/canvas trả false, không trả ảnh A thay cho
panorama. Canvas giới hạn 8 lần tổng pixel A+B và tối đa 100 triệu pixel RGB
(300 MB riêng output), tránh phép chiếu gần vô cực; giới hạn này là guard tài nguyên,
không phải kiểm định chất lượng H. Kết quả CPU không chứng minh CUDA/Colab đã chạy.
Code/test/integration có AI hỗ trợ, đã khai báo trong notebook.
