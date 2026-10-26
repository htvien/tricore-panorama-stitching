# Kịch bản hỗ trợ (Automation Scripts)

Thư mục `src/scripts/` chứa các script tự động hóa chuẩn bị dữ liệu, biên dịch, kiểm thử hồi quy, đo đạc hiệu năng và đóng gói bài nộp.
Tất cả lệnh chạy từ **thư mục gốc repo** (nơi có `README.md`).

## Danh sách công cụ chính

| File | Chức năng | Cách dùng |
|---|---|---|
| `midterm_workflow.py` | Quy trình chính: build, chạy 4 suite test, benchmark 60 dòng, chạy sweep tham số | `python src/scripts/midterm_workflow.py [--build-only]` |
| `package_midterm.py` | Đóng gói `outputs/colab/Group17_Midterm.zip` theo đúng chuẩn yêu cầu đề | `python src/scripts/package_midterm.py` |
| `prepare_benchmark.py` | Chuyển đổi EXIF, crop 16:9, resize LANCZOS và sinh `resize_manifest.csv` | `python src/scripts/prepare_benchmark.py [--overwrite]` |
| `package_dataset.py` | Đóng gói dataset hoàn chỉnh tải lên Google Drive | `python src/scripts/package_dataset.py` |
| `report_visuals.py` | Module trực quan hóa: biểu đồ, luồng pipeline, phân bố inliers/outliers | Được gọi tự động từ notebook |
| `compare_projections.py` | Thử nghiệm so sánh phép chiếu phẳng (Planar) và trụ (Cylindrical) | `python src/scripts/compare_projections.py --build` |
| `test_planar.py` | Ghép thử nghiệm nhanh 2 ảnh bất kỳ ngoài bộ benchmark | `python src/scripts/test_planar.py left.jpg right.jpg --name test` |
| `fetch_stb.sh` | Tải thư viện header-only STB (`stb_image.h`, `stb_image_write.h`) | `bash src/scripts/fetch_stb.sh` |
| `build.sh` | Script bash biên dịch trên môi trường Linux/Colab bằng `nvcc` | `bash src/scripts/build.sh` |
