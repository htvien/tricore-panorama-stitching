# Dataset

## Cấu trúc

- `raw/`: ảnh gốc, giữ nguyên để đối chiếu và tái tạo dữ liệu.
- `benchmark/`: ảnh đầu vào chuẩn hóa cho benchmark; tên file có dạng
  `<site>_<left|right>_<width>.jpg`.

## Các cặp ảnh

- `outdoor`: cặp ảnh dễ, dùng để kiểm tra pipeline cơ bản.
- `challenge`: cặp ảnh thử thách, có lệch cao độ giữa hai ảnh, vùng cây ít kết cấu
  và đối tượng chuyển động.

## Độ phân giải

Benchmark hiện có các mức chiều rộng 1280 và 1920 pixel. Ảnh gốc hiện có
kích thước 2560x1927; sau crop 16:9 chỉ còn khoảng 2560x1440, vì vậy chưa đủ
điều kiện tạo bản 3840x2160 mà không upscale. Cần bổ sung ảnh chụp gốc có độ
phân giải cao hơn trước khi chạy benchmark ở 3840.
