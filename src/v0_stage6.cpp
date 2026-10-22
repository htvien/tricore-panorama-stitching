// File: v0_stage6.cpp
// Tác giả: Huỳnh Trọng Viên
// Nguồn tham khảo: không sao chép code; ý tưởng theo Szeliski, "Computer Vision:
//   Algorithms and Applications", 2nd ed. (chương ghép ảnh).
// Mục đích: Cài đặt tuần tự (CPU, 1 luồng) cho giai đoạn 6 của V0:
//   biến đổi ngược (inverse warping) và hòa trộn feathering.
//
// Lý do chọn phương pháp:
//   - Inverse warping: mỗi pixel đích tự "lấy" màu từ ảnh B qua H^-1, nên không bị lỗ hổng
//     như forward warping.
//   - Nội suy song tuyến: chính xác dưới mức pixel, chi phí thấp, sau này có thể dùng
//     texture memory trên GPU.
//   - Feathering: ở vùng chồng lấp, trọng số của mỗi ảnh tăng dần theo khoảng cách tới biên
//     ảnh đó. Đơn giản, làm mờ vết nối và chênh lệch sáng; các pixel độc lập nhau nên
//     rất dễ song song hóa.

#include "v0_stages.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace tricore {

namespace {

constexpr double kEps = 1e-9;
// Canvas hợp lý không thể lớn hơn nhiều so với hai ảnh đặt cạnh nhau;
// vượt ngưỡng này coi như homography bị lỗi.
constexpr double kMaxCanvasScale = 4.0;

// ---- Truy cập ma trận homography ----
// GIẢ ĐỊNH: Homography lưu 9 phần tử theo hàng trong thành viên h[9] (H[r][c] = h[3*r + c]).
// Nếu common.h khai báo khác thì chỉ cần sửa hàm này, ví dụ:
//   double m[3][3] -> return H.m[r][c];
//   float data[9]  -> return H.data[3 * r + c];
inline double h_at(const Homography& H, int r, int c) {
    return static_cast<double>(H.h[3 * r + c]);
}

struct Mat3 {
    double m[9];
};

// Nghịch đảo ma trận 3x3 bằng ma trận phụ hợp. Trả về false nếu gần như suy biến.
bool invert3x3(const Mat3& a, Mat3& inv) {
    const double* m = a.m;
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::fabs(det) < kEps) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv.m[0] = c00 * inv_det;
    inv.m[1] = (m[2] * m[7] - m[1] * m[8]) * inv_det;
    inv.m[2] = (m[1] * m[5] - m[2] * m[4]) * inv_det;
    inv.m[3] = c01 * inv_det;
    inv.m[4] = (m[0] * m[8] - m[2] * m[6]) * inv_det;
    inv.m[5] = (m[2] * m[3] - m[0] * m[5]) * inv_det;
    inv.m[6] = c02 * inv_det;
    inv.m[7] = (m[1] * m[6] - m[0] * m[7]) * inv_det;
    inv.m[8] = (m[0] * m[4] - m[1] * m[3]) * inv_det;
    return true;
}

// Chiếu điểm (x, y) bằng ma trận 3x3. Trả về false nếu điểm bị đẩy ra vô cực (w ~ 0).
inline bool project(const Mat3& a, double x, double y, double& px, double& py) {
    const double w = a.m[6] * x + a.m[7] * y + a.m[8];
    if (std::fabs(w) < kEps) {
        return false;
    }
    px = (a.m[0] * x + a.m[1] * y + a.m[2]) / w;
    py = (a.m[3] * x + a.m[4] * y + a.m[5]) / w;
    return true;
}

inline uint8_t clamp_u8(float value) {
    value = std::max(0.0f, std::min(255.0f, value));
    return static_cast<uint8_t>(std::lround(value));
}

// Lấy kênh c của một pixel; ảnh xám được nhân ra thành RGB.
inline float channel_value(const Image& img, int x, int y, int c) {
    return static_cast<float>(img.at(x, y, std::min(c, img.channels - 1)));
}

// Nội suy song tuyến tại vị trí lẻ (x, y); (x, y) phải nằm trong [0,w-1] x [0,h-1].
inline float sample_bilinear(const Image& img, double x, double y, int c) {
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img.width - 1);
    const int y1 = std::min(y0 + 1, img.height - 1);
    const float fx = static_cast<float>(x - x0);
    const float fy = static_cast<float>(y - y0);

    const float top = (1.0f - fx) * channel_value(img, x0, y0, c) + fx * channel_value(img, x1, y0, c);
    const float bottom = (1.0f - fx) * channel_value(img, x0, y1, c) + fx * channel_value(img, x1, y1, c);
    return (1.0f - fy) * top + fy * bottom;
}

// Khoảng cách từ điểm trong ảnh tới biên gần nhất (cộng 1 để không bao giờ bằng 0).
inline float border_distance(double x, double y, int width, int height) {
    const double dx = std::min(x, static_cast<double>(width - 1) - x);
    const double dy = std::min(y, static_cast<double>(height - 1) - y);
    return static_cast<float>(std::min(dx, dy)) + 1.0f;
}

// Phương án dự phòng khi H không dùng được: xuất ảnh A để pipeline vẫn ghi ra được file.
void copy_image_a(const Image& A, Image& out) {
    out.allocate(A.width, A.height, 3);
    for (int y = 0; y < A.height; ++y) {
        for (int x = 0; x < A.width; ++x) {
            for (int c = 0; c < 3; ++c) {
                out.at(x, y, c) = static_cast<uint8_t>(channel_value(A, x, y, c));
            }
        }
    }
}

} // namespace

// ============================================================================
// GIAI ĐOẠN 6: Inverse warping + hòa trộn feathering
// ============================================================================
/**
 * @param A      Ảnh chuẩn (RGB hoặc xám), quyết định hệ tọa độ của kết quả.
 * @param B      Ảnh cần uốn sang hệ tọa độ của A.
 * @param H      Homography ánh xạ tọa độ ảnh B sang ảnh A.
 * @param out    Ảnh panorama (3 kênh). Vùng không thuộc ảnh nào để màu đen.
 * @param params Tham số thuật toán (V0 chưa dùng, giữ để chữ ký các stage đồng nhất).
 */
void warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params) {
    (void)params;

    if (A.empty() || B.empty()) {
        out = Image{};
        return;
    }

    Mat3 h_forward{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            h_forward.m[3 * r + c] = h_at(H, r, c);
        }
    }

    // 1. Chiếu 4 góc ảnh B qua H, rồi lấy hộp bao chung với ảnh A.
    const double corners[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(B.width - 1), 0.0},
        {0.0, static_cast<double>(B.height - 1)},
        {static_cast<double>(B.width - 1), static_cast<double>(B.height - 1)},
    };

    double min_x = 0.0, min_y = 0.0;
    double max_x = static_cast<double>(A.width - 1);
    double max_y = static_cast<double>(A.height - 1);
    bool valid = true;
    for (const auto& corner : corners) {
        double px = 0.0, py = 0.0;
        if (!project(h_forward, corner[0], corner[1], px, py) || !std::isfinite(px) || !std::isfinite(py)) {
            valid = false;
            break;
        }
        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }

    // 2. Kích thước canvas và độ lệch (offset) của gốc tọa độ.
    const long long origin_x = static_cast<long long>(std::floor(min_x));
    const long long origin_y = static_cast<long long>(std::floor(min_y));
    const double canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
    const double canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
    const double max_pixels = kMaxCanvasScale * static_cast<double>(A.width + B.width) *
                              static_cast<double>(std::max(A.height, B.height));

    Mat3 h_inverse{};
    if (!valid || !invert3x3(h_forward, h_inverse) || canvas_w_d * canvas_h_d > max_pixels) {
        std::cerr << "[WARN] Stage 6: homography không dùng được (suy biến hoặc canvas quá lớn); "
                     "kết quả chỉ gồm ảnh A.\n";
        copy_image_a(A, out);
        return;
    }

    const int canvas_w = static_cast<int>(canvas_w_d);
    const int canvas_h = static_cast<int>(canvas_h_d);
    out.allocate(canvas_w, canvas_h, 3);

    // 3. Duyệt từng pixel của canvas: lấy màu A trực tiếp, lấy màu B qua H^-1, rồi hòa trộn.
    for (int dy = 0; dy < canvas_h; ++dy) {
        const long long ay = origin_y + dy;
        for (int dx = 0; dx < canvas_w; ++dx) {
            const long long ax = origin_x + dx;

            const bool in_a = ax >= 0 && ax < A.width && ay >= 0 && ay < A.height;

            double bx = 0.0, by = 0.0;
            bool in_b = project(h_inverse, static_cast<double>(ax), static_cast<double>(ay), bx, by);
            if (in_b) {
                in_b = bx >= 0.0 && bx <= static_cast<double>(B.width - 1) &&
                       by >= 0.0 && by <= static_cast<double>(B.height - 1);
            }

            if (!in_a && !in_b) {
                for (int c = 0; c < 3; ++c) {
                    out.at(dx, dy, c) = 0;
                }
                continue;
            }

            // Trọng số feathering: càng gần tâm ảnh (xa biên) thì càng lớn.
            // Pixel chỉ thuộc một ảnh thì trọng số của ảnh kia bằng 0 nên tự lấy nguyên màu ảnh đó.
            float weight_a = 0.0f, weight_b = 0.0f;
            if (in_a) {
                weight_a = border_distance(static_cast<double>(ax), static_cast<double>(ay), A.width, A.height);
            }
            if (in_b) {
                weight_b = border_distance(bx, by, B.width, B.height);
            }
            const float weight_sum = weight_a + weight_b;

            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                if (in_a) {
                    value += weight_a * channel_value(A, static_cast<int>(ax), static_cast<int>(ay), c);
                }
                if (in_b) {
                    value += weight_b * sample_bilinear(B, bx, by, c);
                }
                out.at(dx, dy, c) = clamp_u8(value / weight_sum);
            }
        }
    }
}

} // namespace tricore