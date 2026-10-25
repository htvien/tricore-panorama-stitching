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

// Canvas hợp lý không thể lớn hơn nhiều so với hai ảnh đặt cạnh nhau;
// vượt ngưỡng này coi như homography bị lỗi.
constexpr double kMaxCanvasScale = 8.0;
constexpr double kMaxCanvasPixels = 100000000.0; // Giới hạn cứng cấp phát bộ nhớ canvas: 300 MB RGB

// ---- Truy cập ma trận homography ----
// GIẢ ĐỊNH: Homography lưu 9 phần tử theo hàng trong thành viên h[9] (H[r][c] = h[3*r + c]).
// Nếu common.h khai báo khác thì chỉ cần sửa hàm này, ví dụ:
//   double m[3][3] -> trả về H.m[r][c];
//   float data[9]  -> trả về H.data[3 * r + c];
inline double h_at(const Homography& H, int r, int c) {
    return static_cast<double>(H.h[3 * r + c]);
}

struct Mat3 {
    double m[9];
};

// Nghịch đảo ma trận 3x3 bằng ma trận phụ hợp. Trả về false nếu gần như suy biến.
bool invert3x3(const Mat3& a, Mat3& inv) {
    Homography input, inverse;
    std::copy(a.m, a.m+9, input.h);
    if (!input.inverse(inverse)) return false;
    std::copy(inverse.h, inverse.h+9, inv.m);
    return true;
}

// Chiếu điểm (x, y) bằng ma trận 3x3. Trả về false nếu điểm bị đẩy ra vô cực (w ~ 0).
inline bool project(const Mat3& a, double x, double y, double& px, double& py) {
    const double w = a.m[6] * x + a.m[7] * y + a.m[8];
    const double bound = std::abs(a.m[6]*x)+std::abs(a.m[7]*y)+std::abs(a.m[8]);
    if (!std::isfinite(w) || bound == 0 || std::abs(w) <= 1e-12*bound) {
        return false;
    }
    px = (a.m[0] * x + a.m[1] * y + a.m[2]) / w;
    py = (a.m[3] * x + a.m[4] * y + a.m[5]) / w;
    return std::isfinite(px) && std::isfinite(py);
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

} // namespace

// GIAI ĐOẠN 6: Inverse warping + hòa trộn feathering
/**
 * @param A      Ảnh chuẩn (RGB hoặc xám), quyết định hệ tọa độ của kết quả.
 * @param B      Ảnh cần uốn sang hệ tọa độ của A.
 * @param H      Homography ánh xạ tọa độ ảnh B sang ảnh A.
 * @param out    Ảnh panorama (3 kênh). Vùng không thuộc ảnh nào để màu đen.
 * @param params Mặt chiếu đầu ra và tiêu cự; mô hình ước lượng giữ nguyên.
 */
bool warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params) {
    if (A.empty() || B.empty() || (params.blend_mode != 0 && params.blend_mode != 1)) {
        out = Image{};
        return false;
    }
    const double focal = params.focal_px == 0.0 ? A.width : params.focal_px;
    if (params.cylindrical && (!std::isfinite(focal) || focal <= 0)) {
        out = Image{};
        return false;
    }
    const double cx = (A.width - 1) * 0.5, cy = (A.height - 1) * 0.5;

    Mat3 h_forward{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            h_forward.m[3 * r + c] = h_at(H, r, c);
            if (!std::isfinite(h_forward.m[3*r+c])) { out = Image{}; return false; }
        }
    }

    // H và mọi bội số vô hướng khác 0 đều biểu diễn cùng một homography.
    double matrix_scale = 0.0;
    for (double v : h_forward.m) matrix_scale=std::max(matrix_scale,std::abs(v));
    if (matrix_scale == 0.0) { out=Image{}; return false; }
    // Ưu tiên chuẩn hóa theo h[8] để giữ dạng chuẩn h[8]=1 và làm tròn pixel nhất quán.
    const double divisor = std::abs(h_forward.m[8]) > 1e-12*matrix_scale
        ? h_forward.m[8] : matrix_scale;
    for (double& v : h_forward.m) v /= divisor;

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
    double previous_w = 0.0;
    for (const auto& corner : corners) {
        double px = 0.0, py = 0.0;
        const double w = h_forward.m[6]*corner[0] + h_forward.m[7]*corner[1] + h_forward.m[8];
        // Đường chân trời cắt qua hình chữ nhật nguồn làm canvas có kích thước vô hạn.
        if (previous_w != 0.0 && std::signbit(w) != std::signbit(previous_w)) valid = false;
        previous_w = w;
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
    double canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
    double canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
    const double max_pixels = std::min(kMaxCanvasPixels,
        kMaxCanvasScale * static_cast<double>(A.width + B.width) *
        static_cast<double>(std::max(A.height, B.height)));

    Mat3 h_inverse{};
    if (!valid || !invert3x3(h_forward, h_inverse) || !std::isfinite(canvas_w_d * canvas_h_d)
        || canvas_w_d <= 0 || canvas_h_d <= 0 || canvas_w_d * canvas_h_d > max_pixels) {
        std::cerr << "[Error] Stage 6: invalid homography or excessive canvas; no panorama.\n";
        out = Image{};
        return false;
    }

    if (params.cylindrical) {
        // Chiếu các tia của mặt phẳng A chung lên hình trụ quanh tâm quang học của A:
        // u=cx+f*atan((x-cx)/f), v=cy+(y-cy)/hypot(1,(x-cx)/f).
        // Lấy bao toàn bộ hình chữ nhật phẳng, không chỉ 4 góc: v có thể đạt cực trị tại x=cx dọc theo cạnh.
        // Giữ vùng biên ngoài an toàn, không cắt nội dung và pixel đen RGB là dữ liệu hợp lệ.
        const double nearest_x = std::max(min_x, std::min(cx, max_x));
        const double scale_max = 1.0 / std::hypot(1.0, (nearest_x-cx)/focal);
        const double scale_min = std::min(1.0/std::hypot(1.0, (min_x-cx)/focal),
                                          1.0/std::hypot(1.0, (max_x-cx)/focal));
        const double ys[] = {(min_y-cy)*scale_min, (min_y-cy)*scale_max,
                             (max_y-cy)*scale_min, (max_y-cy)*scale_max};
        min_x = cx + focal * std::atan((min_x-cx)/focal);
        max_x = cx + focal * std::atan((max_x-cx)/focal);
        min_y = cy + *std::min_element(ys, ys+4);
        max_y = cy + *std::max_element(ys, ys+4);
        canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1;
        canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1;
        if (!std::isfinite(canvas_w_d*canvas_h_d) || canvas_w_d <= 0 || canvas_h_d <= 0
            || canvas_w_d*canvas_h_d > max_pixels) {
            out = Image{};
            return false;
        }
    }

    const long long origin_x = static_cast<long long>(std::floor(min_x));
    const long long origin_y = static_cast<long long>(std::floor(min_y));

    const int canvas_w = static_cast<int>(canvas_w_d);
    const int canvas_h = static_cast<int>(canvas_h_d);
    out.allocate(canvas_w, canvas_h, 3);

    // 3. Duyệt từng pixel của canvas: lấy màu A trực tiếp, lấy màu B qua H^-1, rồi hòa trộn.
    for (int dy = 0; dy < canvas_h; ++dy) {
        for (int dx = 0; dx < canvas_w; ++dx) {
            double ax = static_cast<double>(origin_x + dx);
            double ay = static_cast<double>(origin_y + dy);
            if (params.cylindrical) {
                const double theta = (ax-cx)/focal;
                // Canvas được làm tròn có thể gồm các cột vượt quá bán cầu trước hữu hạn.
                // Không để hàm tan bọc các cột này ngược trở lại ảnh.
                if (std::abs(theta) >= std::acos(-1.0)*0.5) continue;
                ax = cx + focal*std::tan(theta);
                ay = cy + (ay-cy)/std::cos(theta);
            }

            const bool in_a = ax >= 0 && ax <= A.width-1 && ay >= 0 && ay <= A.height-1;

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
            if (params.blend_mode == 1) {
                weight_a = in_a ? 1.0f : 0.0f;
                weight_b = in_b ? 1.0f : 0.0f;
            }
            const float weight_sum = weight_a + weight_b;

            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                if (in_a) {
                    value += weight_a * (params.cylindrical ? sample_bilinear(A, ax, ay, c)
                        : channel_value(A, static_cast<int>(ax), static_cast<int>(ay), c));
                }
                if (in_b) {
                    value += weight_b * sample_bilinear(B, bx, by, c);
                }
                out.at(dx, dy, c) = clamp_u8(value / weight_sum);
            }
        }
    }
    return true;
}

} // namespace tricore
