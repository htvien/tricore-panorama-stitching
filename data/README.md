# Dataset chính

Ba cặp chuẩn: `study`, `sky`, `classroom`. Một cặp thử thách: `challenge`.

| Mã | Mô tả | Địa điểm |
|---|---|---|
| study | Phòng tự học | Phòng tự học, Trường Đại học Khoa học Tự nhiên |
| sky | Đô thị nhìn từ trên cao, cặp chụp v2 đã chọn | Tầng 11 của một tòa nhà trong KTX Khu B |
| classroom | Phòng học | E305, Trường Đại học Khoa học Tự nhiên |
| challenge | Cây và dãy nhà, nhiều độ sâu và cấu trúc lặp | Chưa xác nhận cụ thể |

## Cấu trúc và tên file

- `raw/<pair_id>_<left|right>_original.jpg`: tám ảnh gốc, không sửa pixel.
- `benchmark/<pair_id>_<left|right>_<width>.jpg`: 24 JPEG RGB cho bốn cặp × ba cỡ.
- `benchmark/resize_manifest.csv`: đường dẫn tương đối, crop và kích thước.
- `raw/para.heic`, `synthetic/source_1280.jpg` và manifest: nguồn correctness riêng.

`sky_left_original.jpg` / `sky_right_original.jpg` chính là ảnh trước đây mang tên
`sky_v2_left_original.jpg` / `sky_v2_right_original.jpg`, ban đầu
`IMG_20261024_164315.jpg` / `IMG_20261024_164328.jpg`.
Bộ sky chụp cũ và outside đã được loại bỏ, không nằm trong benchmark hoặc ZIP.

## Chuẩn hóa

```bash
python -m pip install -r requirements.txt
python scripts/prepare_benchmark.py --dry-run
python scripts/prepare_benchmark.py --overwrite
```

Xử lý EXIF → RGB → crop giữa đúng 16:9 → resize trực tiếp từ crop gốc sang
1280×720, 1920×1080, 3840×2160 bằng LANCZOS, JPEG quality 95, subsampling 0.
Tám ảnh ghép là JPEG 4080×2296; crop 4080×2295 chỉ bỏ một hàng pixel dưới cùng.
Không upscale. Mặc định từ chối ghi đè, nguồn nhỏ hoặc cặp thiếu; `--overwrite`
chỉ dùng khi chủ đích tái tạo. Ảnh gốc giữ nguyên.

Nguồn synthetic riêng được chuẩn bị bằng `python scripts/prepare_synthetic_source.py`
(cần pillow-heif cho HEIC). Notebook dùng JPEG đã kèm, không cần decoder HEIC.

## Chia sẻ

`python scripts/package_dataset.py` tạo `outputs/colab/Group17_Dataset.zip`.
`python scripts/package_midterm.py` tạo gói notebook và source chạy trên Colab.
Upload gói mới lên Drive nhóm, kiểm tra nội dung và quyền từ tài khoản người nhận.
Tạo ZIP cục bộ không đồng nghĩa đã đồng bộ Drive.
