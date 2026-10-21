// File: v0_stage1_3.cpp
// Tác giả: Cao Quốc Tuấn
// Mục đích: Khung triển khai tuần tự cho Giai đoạn 1 đến 3 (Tiền xử lý, Điểm đặc trưng, Vector mô tả)

// ============================================================================
// ĐỊNH HƯỚNG PHƯƠNG PHÁP (Đề xuất cơ sở - Cao Quốc Tuấn hoàn thiện và báo cáo):
// Giai đoạn 1: Chuyển ảnh xám theo trọng số độ chói (0.299 R + 0.587 G + 0.114 B),
//              tiếp theo là bộ lọc làm mờ Gauss 1D khả tách theo chiều ngang và dọc.
// Giai đoạn 2: Bộ phát hiện góc Harris (hoặc FAST-9) với gradient không gian 2D (Sobel),
//              trị riêng của ma trận cấu trúc cục bộ, khử cực đại cục bộ (NMS 5x5),
//              và chọn top-K điểm đặc trưng dựa trên điểm phản hồi.
// Giai đoạn 3: Vector mô tả nhị phân 256-bit lấy cảm hứng từ BRIEF/ORB tính bằng cách so sánh
//              các cặp cường độ điểm ảnh đã làm mịn trong vùng lân cận 31x31 quanh điểm đặc trưng.
// ============================================================================

#include "v0_stages.h"
#include <iostream>
#include <cmath>

namespace tricore {

static bool s_stub_warn_stage1a = false;
static bool s_stub_warn_stage1b = false;
static bool s_stub_warn_stage2  = false;
static bool s_stub_warn_stage3  = false;

// ============================================================================
// GIAI ĐOẠN 1a: Chuyển đổi sang ảnh mức xám (Grayscale)
// ============================================================================
/**
 * @param in Ảnh đầu vào đa kênh RGB (3 kênh) hoặc 1 kênh.
 * @param out_gray Ảnh mức xám đầu ra 1 kênh 8-bit có cùng kích thước rộng và cao.
 */
void to_gray(const Image& in, Image& out_gray) {
    if (!s_stub_warn_stage1a) {
        std::cout << "[STUB] Stage 1a: to_gray (Owner: Member A)\n";
        s_stub_warn_stage1a = true;
    }

    out_gray.allocate(in.width, in.height, 1);

    // TODO(Cao Quốc Tuấn): Triển khai chuyển đổi RGB sang ảnh xám chuẩn xác.
    // Các bước thuật toán:
    // 1. Duyệt qua từng tọa độ điểm ảnh (y, x):
    //    idx_in = (y * in.width + x) * in.channels
    //    idx_out = y * in.width + x
    // 2. Nếu in.channels >= 3:
    //    gray = round(0.299f * in.data[idx_in] + 0.587f * in.data[idx_in + 1] + 0.114f * in.data[idx_in + 2])
    // 3. Ép kiểu clamp_cast<uint8_t>(gray) và gán vào out_gray.data[idx_out].

    // Mã giữ chỗ an toàn: sao chép kênh xanh lá hoặc kênh đầu tiên để đường ống có thể chạy thử
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            int in_idx = (y * in.width + x) * in.channels;
            int out_idx = y * in.width + x;
            out_gray.data[out_idx] = (in.channels >= 3) ? in.data[in_idx + 1] : in.data[in_idx];
        }
    }
}

// ============================================================================
// GIAI ĐOẠN 1b: Làm mờ Gauss (1D khả tách)
// ============================================================================
/**
 * @param in Ảnh xám đầu vào.
 * @param out_blur Ảnh xám đầu ra đã làm mịn.
 * @param sigma Độ lệch chuẩn của phân phối Gauss.
 * @param radius Bán kính kernel (độ dài kernel = 2 * radius + 1).
 */
void gaussian_blur(const Image& in, Image& out_blur, float sigma, int radius) {
    if (!s_stub_warn_stage1b) {
        std::cout << "[STUB] Stage 1b: gaussian_blur (Owner: Member A)\n";
        s_stub_warn_stage1b = true;
    }

    out_blur = in; // Bản sao tạm thời giữ chỗ

    // TODO(Cao Quốc Tuấn): Triển khai tích chập Gauss 1D khả tách 2 lượt.
    // Các bước thuật toán:
    // 1. Tính trước trọng số kernel 1D: G(i) = exp(-i^2 / (2 * sigma^2)), chuẩn hóa tổng bằng 1.0.
    // 2. Lượt ngang: tích chập từng dòng của 'in' với kernel 1D -> temp_buffer.
    //    Xử lý biên ảnh bằng cách lặp lại pixel biên (replicate border pixels).
    // 3. Lượt dọc: tích chập từng cột của temp_buffer với kernel 1D -> out_blur.
    // 4. Kiểm tra để tránh lỗi làm tròn số thực; ép kiểu an toàn về uint8_t.
    (void)sigma;
    (void)radius;
}

// ============================================================================
// GIAI ĐOẠN 2: Phát hiện điểm đặc trưng (Harris / FAST + NMS + Top-K)
// ============================================================================
/**
 * @param gray_img Ảnh xám đã làm mịn.
 * @param keypoints Danh sách điểm đặc trưng phát hiện được kèm tọa độ (x, y) và phản hồi góc.
 * @param params Tham số thuật toán (params.max_keypoints, params.nms_window_size, v.v.)
 */
void detect_keypoints(const Image& gray_img, std::vector<Keypoint>& keypoints, const Params& params) {
    if (!s_stub_warn_stage2) {
        std::cout << "[STUB] Stage 2: detect_keypoints (Owner: Member A)\n";
        s_stub_warn_stage2 = true;
    }

    keypoints.clear();

    // TODO(Cao Quốc Tuấn): Triển khai thuật toán phát hiện góc và khử cực đại cục bộ.
    // Các bước thuật toán (Bộ phát hiện góc Harris):
    // 1. Tính đạo hàm không gian Ix và Iy bằng toán tử Sobel (-1, 0, 1).
    // 2. Tính tích các đạo hàm: Ixx = Ix * Ix, Iyy = Iy * Iy, Ixy = Ix * Iy.
    // 3. Làm mờ Gauss cho Ixx, Iyy, Ixy trên cửa sổ nhỏ (vd: 3x3 hoặc 5x5).
    // 4. Tính giá trị phản hồi góc Harris cho từng pixel:
    //    det(M) = S_xx * S_yy - S_xy^2
    //    trace(M) = S_xx + S_yy
    //    R = det(M) - params.harris_k * (trace(M))^2
    // 5. Khử cực đại cục bộ (NMS): chỉ giữ lại pixel nếu R > ngưỡng và R là giá trị lớn nhất trong cửa sổ params.nms_window_size.
    // 6. Sắp xếp các điểm ứng viên giảm dần theo phản hồi và chọn ra top-K điểm (params.max_keypoints).

    // Mã giữ chỗ an toàn: tạo một lưới điểm hợp lệ để các giai đoạn sau có dữ liệu chạy thử
    int step_x = std::max(gray_img.width / 10, 10);
    int step_y = std::max(gray_img.height / 10, 10);
    for (int y = step_y; y < gray_img.height - step_y; y += step_y) {
        for (int x = step_x; x < gray_img.width - step_x; x += step_x) {
            keypoints.emplace_back(static_cast<float>(x), static_cast<float>(y), 100.0f, 0.0f);
            if (static_cast<int>(keypoints.size()) >= params.max_keypoints) break;
        }
    }
}

// ============================================================================
// GIAI ĐOẠN 3: Tính toán vector mô tả (BRIEF / ORB 256-bit)
// ============================================================================
/**
 * @param gray_img Ảnh xám đã làm mịn.
 * @param keypoints Các điểm đặc trưng phát hiện từ Giai đoạn 2.
 * @param descriptors Mảng vector mô tả nhị phân 256-bit đầu ra (mỗi điểm một vector).
 * @param params Tham số thuật toán.
 */
void compute_descriptors(const Image& gray_img, const std::vector<Keypoint>& keypoints,
                         std::vector<Descriptor>& descriptors, const Params& params) {
    if (!s_stub_warn_stage3) {
        std::cout << "[STUB] Stage 3: compute_descriptors (Owner: Member A)\n";
        s_stub_warn_stage3 = true;
    }

    descriptors.resize(keypoints.size());

    // TODO(Cao Quốc Tuấn): Triển khai vector mô tả nhị phân 256-bit (theo mẫu thử nghiệm của BRIEF).
    // Các bước thuật toán:
    // 1. Sinh hoặc tải 256 cặp kiểm tra cố định (dx1, dy1) và (dx2, dy2) được lấy mẫu từ
    //    phân phối Gauss trong vùng lân cận (vd: cửa sổ 31x31).
    // 2. Với từng điểm đặc trưng kpt tại (kx, ky):
    //    Với từng bit b từ 0 đến 255:
    //      Lấy mẫu pixel p1 tại (kx + dx1[b], ky + dy1[b]) kèm kiểm tra biên ảnh.
    //      Lấy mẫu pixel p2 tại (kx + dx2[b], ky + dy2[b]) kèm kiểm tra biên ảnh.
    //      Nếu cường độ(p1) < cường độ(p2), đặt bit thứ b của vector mô tả là 1, ngược lại đặt 0.
    // 3. Lưu 256 bit vào descriptor.words[0..3] (hoặc bytes[0..31]).

    // Mã giữ chỗ an toàn: gán các bit giả lập có tính tất định dựa trên tọa độ điểm đặc trưng
    for (size_t i = 0; i < keypoints.size(); ++i) {
        descriptors[i].clear();
        uint64_t val = (static_cast<uint64_t>(keypoints[i].x) << 16) ^ static_cast<uint64_t>(keypoints[i].y);
        descriptors[i].words[0] = val;
        descriptors[i].words[1] = ~val;
        descriptors[i].words[2] = val ^ 0xAAAAAAAAAAAAAAAAULL;
        descriptors[i].words[3] = val ^ 0x5555555555555555ULL;
    }
    (void)gray_img;
    (void)params;
}

} // namespace tricore
