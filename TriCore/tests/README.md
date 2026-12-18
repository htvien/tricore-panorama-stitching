# Bộ kiểm thử hồi quy & Chẩn đoán thuật toán (Tests)

Thư mục chứa các chương trình C++ và Python kiểm thử tính đúng đắn ở cấp độ số học, đơn vị, tích hợp và giao diện dòng lệnh.

## Danh sách các bài kiểm thử

| File | Nội dung kiểm thử |
|---|---|
| `stage13_smoke_test.cpp` | Kiểm tra phát hiện keypoints và tính descriptor cho ảnh nhỏ |
| `stage45_test.cpp` | Kiểm tra khoảng cách Hamming, Lowe ratio test, DLT 4 điểm với dữ liệu suy biến và RANSAC |
| `stage45_pipeline_test.cpp` | Kiểm thử tích hợp Stage 6, xử lý lỗi Homography suy biến, ảnh rỗng và kiểm tra ground truth crop+warp |
| `numerical_regression_test.cpp` | Hồi quy số học: so sánh Gauss khả tách với tích chập 2D trực tiếp, bit BRIEF tham chiếu, Top-K/NMS |
| `cli_regression_test.py` | Kiểm tra tham số dòng lệnh CLI: số âm, số tràn, định dạng sai, cờ `--version` |
| `param_sweep.cpp` | Công cụ chẩn đoán độ nhạy tham số (K, patch size, ratio, cross-check, RANSAC threshold) và dump matches |
| `data/` | Fixture ma trận biến đổi affine/projective cho bài kiểm tra synthetic |
