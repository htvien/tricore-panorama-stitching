Để dùng lại `prepare_benchmark.py`, bạn chuẩn bị như sau:

**1. Đặt ảnh gốc vào `data/raw/`**

Mỗi cặp phải có đủ trái/phải và cùng tên site:

```text
data/raw/
├── site1_left.jpg
├── site1_right.jpg
├── site2_left_original.jpg
└── site2_right_original.jpg
```

Script chấp nhận cả hai cách đặt tên trên. Hỗ trợ JPEG, PNG, HEIC/HEIF và một số định dạng ảnh khác; không đọc các thư mục con.

**Ảnh sau crop 16:9 phải đạt ít nhất 3840×2160** để tạo đủ ba cỡ mà không upscale. Script tự xoay theo EXIF và crop giữa ảnh, nên hãy giữ vùng chồng lấp quan trọng gần trung tâm.

**2. Cài thư viện một lần cho môi trường Python**

```powershell
python -m pip install Pillow pillow-heif
```

`pillow-heif` cần cho ảnh HEIC, kể cả ảnh HEIC bị đặt đuôi `.jpg`.

**3. Mở terminal tại thư mục gốc dự án**

Kiểm tra trước, chưa tạo ảnh:

```powershell
python src/scripts/prepare_benchmark.py --dry-run
```

Nếu hợp lệ, chạy:

```powershell
python src/scripts/prepare_benchmark.py
```

Nếu đã có kết quả từ lần trước:

```powershell
python src/scripts/prepare_benchmark.py --dry-run --overwrite
python src/scripts/prepare_benchmark.py --overwrite
```

**4. Kiểm tra đầu ra**

Một ảnh `site1_left.jpg` sẽ tạo:

```text
data/benchmark/
├── site1_left_1280.jpg
├── site1_left_1920.jpg
├── site1_left_3840.jpg
└── resize_manifest.csv
```

Manifest ghi kích thước gốc, vùng crop và việc có upscale hay không.

**Lưu ý:** `--overwrite` chỉ ghi đè các tên đầu ra tương ứng, không xóa ảnh benchmark cũ của site khác. Script giữ nguyên ảnh gốc và không tạo ảnh synthetic/ground truth; phần đó là bước kiểm thử riêng theo trao đổi của thầy.

## Chuẩn bị test toàn bộ pipeline:

### Bước 1: Khởi tạo conda/miniconda

```
conda create -n stitch_planar python=3.11
conda activate stitch_planar
```

### Bước 2: Cài thư viện

```
python -m pip install Pillow pillow-heif

```

### Bước 3: Chạy test, có thể thay tham số đường dẫn ảnh để test nhiều trường hợp

```
python src/scripts/test_planar.py "D:\2026-2027_HKI\LTSS\Project\tricore-panorama-stitching\data\raw\test_left.jpg" "D:\2026-2027_HKI\LTSS\Project\tricore-panorama-stitching\data\raw\test_right.jpg" --name test --width 1280

```
