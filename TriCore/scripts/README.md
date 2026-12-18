# Kịch bản hỗ trợ (Automation Scripts)

Thư mục chứa các script tự động hóa chuẩn bị dữ liệu, biên dịch, kiểm thử hồi quy, đo đạc hiệu năng và đóng gói bài nộp cho đồ án **TriCore Panorama Stitching** (Nhóm 17).

## Danh sách công cụ chính

| Tập tin | Chức năng | Cách dùng |
|---|---|---|
| `scripts/final_workflow.py` | **Quy trình tổng thể cuối kỳ**: build `nvcc`, chạy kiểm thử hồi quy, trích xuất dump kiểm định V0 $\leftrightarrow$ V1/V2/V3, benchmark 240 bản ghi (V0-V3) và Nsight Systems profiling | `python scripts/final_workflow.py` |
| `scripts/package_final.py` | **Đóng gói nộp bài cuối kỳ**: tạo tệp nén `Group17_FinalTerm.zip` hoàn chỉnh | `python scripts/package_final.py` |
| `scripts/make_final_notebook.py` | Tự động sinh `notebook/Group17_FinalTerm.ipynb` kèm phân tích, kiểm định, Nsight Systems và biểu đồ | `python scripts/make_final_notebook.py` |
| `scripts/fetch_stb.sh` | Tải thư viện header-only STB (`stb_image.h`, `stb_image_write.h`) | `bash scripts/fetch_stb.sh` |
| `scripts/build.sh` | Script bash biên dịch đầy đủ 4 phiên bản V0-V3 trên Linux/Colab bằng `nvcc` | `bash scripts/build.sh` |
| `src/scripts/verify_versions.py` | Đối chiếu từng stage (Tier A / Tier B parity) giữa hai thư mục dump của V0 và V1/V2/V3 | `python src/scripts/verify_versions.py --ref results/dumps/v0 --test results/dumps/v3` |
| `src/scripts/compare_projections.py` | Thử nghiệm so sánh phép chiếu phẳng (planar) và mặt trụ (cylindrical) | `python src/scripts/compare_projections.py --build` |
| `src/scripts/report_visuals.py` | Module trực quan hóa biểu đồ, sơ đồ pipeline và phân bố inliers/outliers | Được gọi từ notebook |
