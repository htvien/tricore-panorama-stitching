# Benchmark inputs

Ảnh mới được tạo bằng `scripts/prepare_benchmark.py` từ bốn cặp trong `data/raw/`:
`36`, `77`, `classroom`, `challenge`. Mỗi ảnh có ba bản 1280x720, 1920x1080,
3840x2160; tổng cộng 24 file `<site>_<left|right>_<width>.jpg`.

Tất cả đầu ra là JPEG RGB, cùng vùng crop 16:9 cho mỗi ảnh qua các độ phân giải.
Ảnh gốc hiện tại đủ lớn; không có bản nào bị upscale. Chi tiết biến đổi nằm trong
`resize_manifest.csv`. Thư mục `backup/` được giữ nguyên, không phải tập benchmark mới.

Script chạy benchmark hiện vẫn mặc định hai cỡ 1280/1920. Để đo cả ba cỡ trên
Linux/Colab sau khi build thành công:

```bash
INCLUDE_LARGE=1 bash scripts/run_benchmark.sh data/benchmark results/timing_v0.csv
```

Các notebook/test cũ còn tham chiếu `outdoor_*` cần đổi sang cặp hiện có trước khi
chạy. Script resize không sửa notebook hoặc thuật toán ghép ảnh.
