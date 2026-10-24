# Dataset

## Cấu trúc

- `raw/`: ảnh gốc, giữ nguyên để đối chiếu và tái tạo dữ liệu.
- `benchmark/`: ảnh đầu vào chuẩn hóa cho benchmark; tên file có dạng
  `<site>_<left|right>_<width>.jpg`.

## Các cặp ảnh hiện có

- `36`, `77`, `classroom`, `challenge`: mỗi tên có một ảnh left và một ảnh right.
- Tên `36` và `77` được giữ theo file gốc; địa điểm/đăng ký site cụ thể cần được
  mô tả thêm trong notebook. Không suy từ tên file rằng đã đủ site đăng ký.
- Sáu file `36_*`, `77_*`, `challenge_*` mang đuôi `.jpg` nhưng nội dung là HEIC.
  Hai file `classroom_*_original.jpg` là JPEG. Giữ nguyên các ảnh gốc này.

## Chuẩn hóa benchmark

```bash
python -m pip install Pillow pillow-heif
python scripts/prepare_benchmark.py --dry-run
python scripts/prepare_benchmark.py
```

Script tự xác định đường dẫn từ repository, xoay theo EXIF, crop giữa ảnh về đúng
16:9 và resize trực tiếp từ cùng ảnh crop sang 1280x720, 1920x1080, 3840x2160.
Đầu ra là JPEG RGB thật, tương thích STB, kể cả khi đầu vào thực chất là HEIC.

Ảnh HEIC hiện tại sau định hướng là 4032x2268, đã đúng 16:9. Classroom là
4080x2296, crop thành 4080x2295. Tất cả đủ lớn cho bản 3840, không cần upscale.
Lần chuẩn hóa này tạo 24 ảnh cho 4 cặp x 3 cỡ. Thư mục `benchmark/backup/` không
được đọc làm đầu vào và không bị thay đổi bởi script.

Mặc định script kiểm tra toàn bộ đầu vào trước khi ghi, từ chối thiếu cặp,
upscale hoặc ghi đè file đã có. Chạy lại có chủ đích bằng `--overwrite`.
`--allow-upscale` chỉ dành cho thử nghiệm có ghi nhãn, không thay thế ảnh gốc đủ lớn.
`benchmark/resize_manifest.csv` lưu crop, kích thước, định dạng và cờ upscale.

## Ảnh synthetic riêng

`raw/para.jpg` được dành cho synthetic, script benchmark bỏ qua tên này có thông báo.
File không ghép cặp khác vẫn bị từ chối; có thể thêm `--exclude <tên-file>` khi cần.
Chạy `python scripts/prepare_synthetic_source.py` để tạo JPEG portable 1280×720
trong `data/synthetic/` (cần Pillow và pillow-heif nếu nguồn HEIC).
Notebook dùng JPEG đã kèm theo, không cần decoder HEIC để Run all.
