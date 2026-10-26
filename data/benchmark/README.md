# Benchmark inputs

Ảnh mới được tạo bằng `scripts/prepare_benchmark.py` từ bốn cặp trong `data/raw/`:
`bedroom`, `sky`, `classroom`, `challenge`. Mỗi ảnh có ba bản 1280x720, 1920x1080,
3840x2160; tổng cộng 24 file `<site>_<left|right>_<width>.jpg`.

Tất cả đầu ra là JPEG RGB, cùng vùng crop 16:9 cho mỗi ảnh qua các độ phân giải.
Ảnh gốc hiện tại đủ lớn; không có bản nào bị upscale. Chi tiết biến đổi nằm trong
`resize_manifest.csv`. Backup lịch sử được lưu riêng ngoài repository.

Script chạy benchmark mặc định đủ ba cỡ. Để đo trên Linux/Colab sau khi build:

```bash
bash scripts/run_benchmark.sh data/benchmark results/timing_v0.csv
```

Các kết quả benchmark cũ không phải kết quả của bộ ảnh mới. Cần chạy lại workflow
và notebook để có timing, correctness và panorama tương ứng.
