# Thư mục kết quả thực nghiệm (Results)

Thư mục chứa kết quả đo thời gian, ma trận hình học, độ chính xác và ảnh panorama đã ghép của phiên bản tuần tự V0.

## Cấu trúc và ý nghĩa các file

- `timing_v0.csv`: 60 dòng dữ liệu đo chi tiết (4 cặp × 3 độ phân giải × 5 lượt chạy chính thức).
- `geometry.json`: Thông số hình học chi tiết từng cấu hình (kích thước canvas, keypoints, matches, inliers, tỉ lệ overlap, ma trận $H$).
- `correctness.json`: Kết quả kiểm tra sai số Homography trên tập synthetic so với ground truth (translation và projective).
- `param_sweep.csv`: Dữ liệu thực nghiệm độ nhạy tham số (phục vụ biện luận tham số ở mục 3.5.7).
- `environment.json`: Thông số môi trường phần cứng và phần mềm nơi thực thi benchmark (CPU, GPU, compiler, OS).
- `failures.json`: Danh sách các ca chạy thất bại (mặc định rỗng `[]` khi toàn bộ 12 cấu hình đều thành công).
- `stitched/`: Toàn bộ 12 ảnh panorama của 4 cặp × 3 độ phân giải ở định dạng PNG không nén.
- `matches/`: Dữ liệu tọa độ match và cờ inlier/outlier phục vụ phân tích trực quan độ phủ không gian.
- `logs/`: Toàn bộ log dòng lệnh chi tiết cho từng cấu hình benchmark.
- `projections/`: Kết quả so sánh mặt dựng ảnh phẳng (Planar) và mặt dựng ảnh trụ (Cylindrical).
- `build/`: Thư mục chứa file thực thi tạm thời được tạo khi biên dịch (không commit lên Git).
