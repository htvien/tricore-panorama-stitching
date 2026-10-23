# Kiểm thử phần Nguyễn Kim Quốc — Stage 4–5

Chạy các lệnh từ thư mục gốc repository. Cần `g++` hỗ trợ C++17;
V0 chạy CPU, không cần CUDA. Windows hiện tại có MinGW g++ trong PATH.
Không bật `-DNDEBUG`: các test dùng `assert` như test hiện có của nhóm.

## 1. Test riêng matching, DLT và RANSAC

Windows PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test_stage45.ps1
```

Linux / Colab (sau khi đã có source và headers):

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude -Isrc tests/stage45_test.cpp src/v0_stage4_5.cpp -o /tmp/stage45_test
/tmp/stage45_test
```

Kết quả mong đợi: `ALL STAGE 4-5 TESTS PASSED`, exit code 0.
Test bao phủ:

- Khoảng cách Hamming 256-bit, descriptor đảo thứ tự và giá trị distance thật.
- Lowe ratio nghiêm ngặt: bằng 0.75 bị loại; không chia cho 0 khi descriptor trùng.
- Bật/tắt cross-check, đầu vào rỗng và không đủ hai láng giềng.
- DLT phối cảnh trên lưới điểm không tham gia fit, tọa độ lớn, H có h[8] = 0.
- Từ chối điểm trùng/thẳng hàng/không hữu hạn và phép chiếu ra vô cực.
- RANSAC với 60 inlier nhiễu và 40 outlier; kiểm tra đúng inlier, sai số trên
  lưới độc lập, tính tái lập và đầu vào/tham số không hợp lệ.

## 2. Test tích hợp toàn pipeline

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test_stage45.ps1 -Integration
```

Script dừng nếu compile, assertion, pipeline hoặc synthetic thất bại. Script:

1. Chạy test riêng Stage 4–5.
2. Kiểm tra ảnh trống trả thất bại, không chạy Stage 6; kiểm tra đơn vị sai số
   bằng phép dịch (3,4), khoảng cách đúng bằng 5 pixel.
3. Build `stitch.exe`, chạy outdoor/challenge ở 1280 và 1920.
4. Chạy hai cặp synthetic từ ảnh outdoor: dịch chuyển và phối cảnh nhẹ.

Ảnh ghi vào `results/stitched/<site>_v0_<width>.png` (được Git ignore).
Mỗi cặp ảnh thật chạy 1 warm-up + 1 lượt đo để kiểm tra tích hợp; đây chưa phải
benchmark chính thức 5 lượt. Quan sát ảnh để kiểm tra đường thẳng, cạnh nhà và
vùng chồng lấp; inlier cao không tự chứng minh toàn ảnh đúng.

Log có dạng:

```text
[Geometry] keypoints=2000/2000 matches=757 inliers=747
[Geometry] H (B -> A): ...
```

`matches` là số cặp vượt qua matching; `inliers` là số cặp phù hợp H trong ngưỡng
3 pixel. H ánh xạ ảnh B sang hệ tọa độ ảnh A. Inlier index trỏ vào danh sách
`matches`, không phải trực tiếp vào danh sách keypoint.

## 3. Tự chạy một ảnh và correctness

Sau khi build bằng script trên:

```powershell
.\stitch.exe data/benchmark/outdoor_left_1280.jpg data/benchmark/outdoor_right_1280.jpg results/stitched/outdoor_manual.png --version 0 --runs 5
.\stitch.exe --eval-synthetic data/benchmark/outdoor_left_1280.jpg tests/data/H_translation.txt
.\stitch.exe --eval-synthetic data/benchmark/outdoor_left_1280.jpg tests/data/H_projective.txt --max-error-px 1
```

Linux/Colab: build V0 bằng lệnh sau hoặc dùng `bash scripts/build.sh` nếu có nvcc;
sau đó dùng `./stitch` thay cho `.\stitch.exe` trong các lệnh tương ứng.

```bash
g++ -std=c++17 -O2 -Iinclude -Isrc -x c++ src/main.cu src/stb_impl.cpp src/v0_sequential.cpp src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp src/eval_homography.cpp -o stitch
g++ -std=c++17 -O2 -Iinclude -Isrc tests/stage45_pipeline_test.cpp src/v0_sequential.cpp src/v0_stage1_3.cpp src/v0_stage4_5.cpp src/v0_stage6.cpp src/eval_homography.cpp -o /tmp/stage45_pipeline_test
/tmp/stage45_pipeline_test
./stitch --eval-synthetic data/benchmark/outdoor_left_1280.jpg tests/data/H_projective.txt --max-error-px 1
```

Synthetic thực hiện: coi ảnh đầu vào là A, tạo B bằng lấy mẫu song tuyến
`B(x,y) = A(H_gt(x,y))`, chạy Stage 1–5 để tìm H_est, rồi so H_est với H_gt.
Các vị trí ngoài ảnh A được tô đen. File ground truth chứa 9 số theo hàng,
hướng B -> A, không phải A -> B.

Đầu ra gồm mean/max corner error trên 4 góc pixel và mean grid error trên 100
điểm nội ảnh. Mặc định `Synthetic PASS` khi max corner và mean grid đều không
quá 3 pixel; có thể thay ngưỡng bằng `--max-error-px`. Estimation thất bại hoặc
sai số vượt ngưỡng trả exit code khác 0. Trong PowerShell xem `$LASTEXITCODE`
ngay sau lệnh; Linux dùng `echo $?`.

Hai fixture là các phép biến đổi nhẹ để kiểm tra đường cơ sở hiện tại.
BRIEF-like của nhóm không xoay patch, nên quay lớn/đổi tỉ lệ mạnh có thể làm
matching thất bại dù bộ giải DLT đúng. Synthetic không chứng minh mọi cảnh thật
đều ghép tốt. Cặp challenge có thể còn bóng kép vì vật chuyển động, parallax
hoặc mô hình một H không mô tả được toàn bộ cảnh.

## 4. Cách triển khai và giới hạn

- Matching vét cạn O(N_A*N_B), không lưu toàn bộ ma trận distance; reverse-best
  được cập nhật trong cùng lượt duyệt. Trường hợp bằng nhau chọn index đầu tiên;
  Lowe test loại tie ở hai ứng viên tốt nhất.
- Normalized DLT dùng Hartley normalization và Jacobi eigensolver 9x9 của A^T A,
  hỗ trợ fit 4 điểm và refit toàn bộ inlier. Đây không phải direct SVD; A^T A có
  điều kiện số kém hơn SVD, nên không nên tuyên bố ổn định với mọi cấu hình cực đoan.
- `dlt_4pt` nay trả `bool`; caller phải kiểm tra thất bại. RANSAC không dùng H
  identity khi sample suy biến. Cấu hình chưa đủ ràng buộc bị từ chối.
- RANSAC có seed cố định, lấy 4 index khác nhau, chọn số inlier lớn nhất và phá
  hòa bằng tổng bình phương sai số. Giới hạn lặp được cập nhật theo confidence;
  sau đó thử refit inlier tối đa 5 lần. Ngưỡng là sai số một chiều B -> A theo pixel.
- Pipeline dừng nếu RANSAC thất bại; script benchmark bật pipefail để không nuốt
  exit code của chương trình qua pipeline shell. Cần kiểm tra ảnh ghép trực quan,
  vì mô hình có ít inlier hoặc giới hạn blend vẫn có thể cho kết quả không đẹp.
- Chưa triển khai GPU, chưa tự chỉnh ngưỡng cho từng dataset. Build nvcc/Colab
  cần kiểm tra thêm trên máy có CUDA; các lệnh kiểm chứng ở đây chạy CPU g++.

Code/test có AI hỗ trợ. Khi cập nhật báo cáo, bổ sung Stage 4–5 và synthetic vào
phạm vi khai báo AI hiện có; chỉ ghi số liệu từ output thực sự đã chạy.
