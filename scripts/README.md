# Kịch bản hỗ trợ (Automation Scripts)

Thư mục chứa các script tự động hóa chuẩn bị dữ liệu, biên dịch, kiểm thử hồi quy, đo đạc hiệu năng và đóng gói bài nộp cho đồ án **TriCore Panorama Stitching** (Nhóm 17 - CSC14120).

## Danh sách công cụ chính

| Tập tin | Chức năng | Cách dùng |
|---|---|---|
| `final_workflow.py` | **Quy trình tổng thể cuối kỳ**: build `nvcc`, smoke test, trích xuất dump kiểm định vi phân V0 $\leftrightarrow$ V1/V2/V3, benchmark 240 bản ghi (V0–V3), Nsight Systems profiling | `python scripts/final_workflow.py` |
| `package_final.py` | **Đóng gói nộp bài cuối kỳ**: tạo tệp nén `Group17_FinalTerm.zip` và `FinalTerm.zip` hoàn chỉnh | `python scripts/package_final.py` |
| `make_final_notebook.py` | Tự động sinh `notebook/Group17_FinalTerm.ipynb` 24 cells với đầy đủ phân tích, kiểm định, Nsight Systems và biểu đồ | `python scripts/make_final_notebook.py` |
| `midterm_workflow.py` | Quy trình giữa kỳ (V0 CPU baseline) | `python scripts/midterm_workflow.py` |
| `package_midterm.py` | Đóng gói nộp bài giữa kỳ `Group17_Midterm.zip` | `python scripts/package_midterm.py` |
| `prepare_benchmark.py` | Tiền xử lý ảnh: chuẩn hóa EXIF, crop 16:9, resize LANCZOS và sinh `resize_manifest.csv` | `python scripts/prepare_benchmark.py [--overwrite]` |
| `package_dataset.py` | Đóng gói dataset hoàn chỉnh tải lên lưu trữ | `python scripts/package_dataset.py` |
| `report_visuals.py` | Module trực quan hóa: biểu đồ, luồng pipeline, phân bố inliers/outliers | Được gọi tự động từ notebook |
| `compare_projections.py` | Thử nghiệm so sánh phép chiếu phẳng (Planar) và mặt trụ (Cylindrical) | `python scripts/compare_projections.py --build` |
| `test_planar.py` | Ghép thử nghiệm nhanh 2 ảnh bất kỳ ngoài bộ benchmark | `python scripts/test_planar.py left.jpg right.jpg --name test` |
| `fetch_stb.sh` | Tải thư viện header-only STB (`stb_image.h`, `stb_image_write.h`) | `bash scripts/fetch_stb.sh` |
| `build.sh` | Script bash biên dịch trên môi trường Linux/Colab bằng `nvcc` | `bash scripts/build.sh` |
