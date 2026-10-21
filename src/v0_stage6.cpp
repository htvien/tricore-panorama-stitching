// File: v0_stage6.cpp
// Tác giả: Huỳnh Trọng Viên
// Mục đích: Khung triển khai tuần tự cho Giai đoạn 6 (Biến đổi ngược - Inverse Warping và Hòa trộn dải mềm - Feathering Blend)

// ============================================================================
// ĐỊNH HƯỚNG PHƯƠNG PHÁP (Đề xuất cơ sở - Huỳnh Trọng Viên hoàn thiện và báo cáo):
// Giai đoạn 6: Tính kích thước khung ảnh (canvas) và độ lệch (offset) dựa trên phép chiếu 4 góc ảnh B qua ma trận homography;
//              Biến đổi ngược (Backward / Inverse Warping): Với từng điểm ảnh đích trên canvas, ánh xạ ngược về ảnh B
//              bằng H^{-1} kết hợp nội suy song tuyến (bilinear interpolation) mức dưới pixel;
//              Hòa trộn Feathering / Multiband: Áp dụng dải trọng số tuyến tính theo khoảng cách qua vùng chồng lấp
//              để khử chênh lệch độ sáng và giảm thiểu vết nối biên (seam artifacts).
// ============================================================================

#include "v0_stages.h"
#include <iostream>
#include <algorithm>
#include <cmath>

namespace tricore {

static bool s_stub_warn_stage6 = false;

// ============================================================================
// GIAI ĐOẠN 6: Biến đổi ngược (Inverse Warping) & Hòa trộn Feathering
// ============================================================================
/**
 * @param A Ảnh gốc/chuẩn bên trái (hệ màu RGB).
 * @param B Ảnh nguồn bên phải cần uốn/ghép vào hệ tọa độ của ảnh A (hệ màu RGB).
 * @param H Ma trận homography ánh xạ tọa độ từ ảnh B sang ảnh A.
 * @param out Ảnh toàn cảnh (panorama) sau khi ghép nối.
 * @param params Các tham số thuật toán (params.blend_mode).
 */
void warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params) {
    if (!s_stub_warn_stage6) {
        std::cout << "[STUB] Stage 6: warp_and_blend (Owner: Member C)\n";
        s_stub_warn_stage6 = true;
    }

    // TODO(Huỳnh Trọng Viên): Triển khai luồng biến đổi hình học và hòa trộn hoàn chỉnh.
    // Các bước thuật toán:
    // 1. Xác định hộp bao (bounding box) của ảnh B sau khi biến đổi:
    //    Chiếu 4 góc của ảnh B: (0,0), (W_b,0), (0,H_b), (W_b,H_b) qua H -> (xp, yp).
    //    Tìm vùng bao quanh min_x, max_x, min_y, max_y bao gồm cả ảnh A [0, W_a] x [0, H_a].
    // 2. Cấp phát khung vẽ (canvas):
    //    canvas_width  = ceil(max_x) - floor(min_x);
    //    canvas_height = ceil(max_y) - floor(min_y);
    //    x_offset = -floor(min_x);
    //    y_offset = -floor(min_y);
    // 3. Tính H_inv = H^{-1} để phục vụ biến đổi ngược.
    // 4. Với từng điểm ảnh đích (dx, dy) trên canvas:
    //    Dịch chuyển theo offset: (x_A, y_A) = (dx - x_offset, dy - y_offset).
    //    Kiểm tra nếu (x_A, y_A) nằm trong ảnh A -> lấy mẫu màu color_A.
    //    Áp dụng H_inv: (x_B, y_B) = H_inv * (x_A, y_A).
    //    Nếu (x_B, y_B) nằm trong ảnh B -> dùng bilinear_sample(B, x_B, y_B) để lấy mẫu color_B.
    // 5. Hòa trộn (Blending):
    //    - Nếu chỉ thuộc ảnh A -> gán color_A.
    //    - Nếu chỉ thuộc ảnh B -> gán color_B.
    //    - Nếu thuộc vùng chồng lấp: tính trọng số dải mềm w = dist_A / (dist_A + dist_B)
    //      màu điểm ảnh = w * color_A + (1 - w) * color_B.

    // Mã giữ chỗ an toàn: ghép ảnh A và B cạnh nhau để luôn xuất được ảnh ra ổ đĩa
    int out_w = A.width + B.width;
    int out_h = std::max(A.height, B.height);
    int ch = std::max(A.channels, B.channels);
    if (ch < 3) ch = 3;

    out.allocate(out_w, out_h, ch);

    // Sao chép ảnh A vào nửa bên trái
    for (int y = 0; y < A.height; ++y) {
        for (int x = 0; x < A.width; ++x) {
            for (int c = 0; c < ch; ++c) {
                out.at(x, y, c) = (c < A.channels) ? A.at(x, y, c) : 0;
            }
        }
    }

    // Sao chép ảnh B vào nửa bên phải
    for (int y = 0; y < B.height; ++y) {
        for (int x = 0; x < B.width; ++x) {
            for (int c = 0; c < ch; ++c) {
                out.at(x + A.width, y, c) = (c < B.channels) ? B.at(x, y, c) : 0;
            }
        }
    }

    (void)H;
    (void)params;
}

} // namespace tricore
