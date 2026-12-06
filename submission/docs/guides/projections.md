# Planar và cylindrical trong V0

Mặc định planar giữ nguyên pipeline cũ. Tùy chọn `--projection cylindrical` chỉ đổi
bề mặt nhận tia ở Stage 6; Stage 1-5, RANSAC seed, matches, inliers và H B → A
giữ nguyên. Đây là phép so sánh ảnh hưởng của mặt dựng panorama với cùng hình học.
Tên V1/V2/V3 vẫn dành cho CUDA.

## Phép chiếu

Giả định camera A có pixel vuông, tâm `(cx,cy)=((width-1)/2,(height-1)/2)`, tiêu cự
`f` pixel. Với điểm `(x,y)` trong mặt phẳng A:

```text
u = cx + f * atan((x-cx)/f)
v = cy + (y-cy) / sqrt(1 + ((x-cx)/f)^2)
```

Khi render, đảo phép chiếu từ từng pixel `(u,v)` về tia trong mặt phẳng A rồi lấy
mẫu bilinear A và B qua H⁻¹, hòa trộn feathering theo khoảng cách tới biên ảnh gốc.
Không dựng ảnh planar trung gian nên không nội suy hai lần; không dùng màu đen làm
mask. Canvas bao toàn bộ hình chữ nhật planar đã chiếu, có thể còn vùng đen dư.
Tính cả cực trị ở giữa cạnh, không chỉ chiếu bốn góc. Guard H/horizon và giới hạn
canvas của baseline vẫn áp dụng trước khi chiếu. Chi phí chiếu tính trong Stage 6.

`f=width_A` là **giá trị thử chưa hiệu chuẩn**, không suy ra từ EXIF. `f` nhỏ làm
nén rìa mạnh hơn; `f` lớn tiến gần planar. Chỉ xét nửa cầu phía trước camera A;
không phải nghiệm panorama 360°. Nếu có tiêu cự hiệu chuẩn, truyền `--focal-px F`.

## Tái tạo và đọc kết quả

```bash
python scripts/compare_projections.py --build
python scripts/compare_projections.py --binary results/projections/stitch.exe --sites bedroom sky --focal-ratio 0.7 --output-dir results/projections_f07
```

Linux/Colab bỏ `.exe`. Có thể đổi `--width 1920` hay `3840`, f được nhân theo width.
Script không ghi vào ảnh/log/CSV chính thức; tạo thư mục riêng qua `--output-dir`
khi muốn giữ một thử nghiệm khác. `--build` chạy ba test hiện có, có bổ sung kiểm tra
tia cylindrical, canvas cong, pixel đen hợp lệ và tiêu cự lỗi. Script so geometry log
hai chế độ và từ chối nếu H/matches/inliers khác nhau. JSON lưu checksum input/src.
Gallery dùng cùng hệ số thu nhỏ cho cả hai ảnh trong từng cặp, không kéo giãn ảnh.

Cylindrical giảm độ phóng đại biểu kiến ở rìa khi so với mặt phẳng A, đồng thời có
thể làm cong đường ngang không qua tâm và tạo viền cong. Không sửa H sai, parallax,
vật chuyển động hoặc chênh sáng. Đây không phải cách chứng minh H chính xác hơn;
synthetic known-H vẫn là kiểm tra hình học chính thức trong tọa độ ảnh gốc.
Chưa triển khai prewarp từng ảnh rồi fit mô hình camera/rotation, bundle adjustment,
ước lượng tiêu cự hay seam tối ưu. Cần xem ảnh thật để chốt chất lượng từng cặp.

Benchmark/notebook cũ là bằng chứng của source trước phần mở rộng này. Chạy so sánh
mới không có nghĩa là đã tái chạy 60 lượt benchmark hoặc Run all trên Colab.
