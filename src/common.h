// File: common.h
// Tác giả: Nhóm 17 - TriCore
// Mục đích: Cấu trúc dữ liệu lõi, tham số đường ống xử lý và số đo thời gian thực thi

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace tricore {

// ============================================================================
// 1. Cấu trúc biểu diễn hình ảnh
// ============================================================================

/**
 * @brief Bộ đệm ảnh 8-bit liên tục lưu theo hàng (row-major).
 * Hỗ trợ định dạng 1 kênh (ảnh xám - grayscale) và đa kênh (RGB: 3 kênh).
 */
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    Image() = default;

    Image(int w, int h, int ch)
        : width(w), height(h), channels(ch), data(static_cast<size_t>(w) * h * ch, 0) {}

    bool empty() const {
        return data.empty() || width <= 0 || height <= 0 || channels <= 0;
    }

    size_t size() const {
        return static_cast<size_t>(width) * height * channels;
    }

    void allocate(int w, int h, int ch) {
        width = w;
        height = h;
        channels = ch;
        data.assign(static_cast<size_t>(w) * h * ch, 0);
    }

    inline uint8_t at(int x, int y, int c = 0) const {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }

    inline uint8_t& at(int x, int y, int c = 0) {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }
};

// ============================================================================
// 2. Điểm đặc trưng (Keypoint) & Vector mô tả (Descriptor)
// ============================================================================

/**
 * @brief Điểm đặc trưng với tọa độ 2D mức dưới pixel, độ phản hồi góc và góc hướng.
 */
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    float angle = 0.0f; // Đơn vị radian hoặc độ (tùy chọn nhằm đảm bảo tính bất biến với phép quay)

    Keypoint() = default;
    Keypoint(float px, float py, float resp = 0.0f, float ang = 0.0f)
        : x(px), y(py), response(resp), angle(ang) {}
};

/**
 * @brief Vector mô tả nhị phân 256-bit biểu diễn dưới dạng 4 x uint64 hoặc 32 x uint8.
 * Bố cục bộ nhớ đảm bảo liên tục hoàn toàn (32 byte), rất phù hợp khi chuyển đổi SOA/AOS trên GPU.
 */
struct Descriptor {
    union {
        uint64_t words[4];
        uint8_t  bytes[32];
    };

    Descriptor() {
        words[0] = 0;
        words[1] = 0;
        words[2] = 0;
        words[3] = 0;
    }

    void clear() {
        words[0] = words[1] = words[2] = words[3] = 0;
    }
};

/**
 * @brief Tính khoảng cách Hamming (số bit khác biệt) giữa hai vector mô tả 256-bit.
 */
inline int hamming_distance(const Descriptor& a, const Descriptor& b) {
    int dist = 0;
#if defined(_MSC_VER)
    for (int i = 0; i < 4; ++i) {
        dist += static_cast<int>(__popcnt64(a.words[i] ^ b.words[i]));
    }
#else
    for (int i = 0; i < 4; ++i) {
        dist += __builtin_popcountll(a.words[i] ^ b.words[i]);
    }
#endif
    return dist;
}

// ============================================================================
// 3. Cặp điểm tương đồng (Feature Match)
// ============================================================================

/**
 * @brief Lưu chỉ số điểm đặc trưng tương ứng giữa ảnh A và ảnh B.
 */
struct Match {
    int idxA = -1;
    int idxB = -1;
    float distance = 0.0f;

    Match() = default;
    Match(int a, int b, float dist) : idxA(a), idxB(b), distance(dist) {}
};

// ============================================================================
// 4. Ma trận biến đổi xạ ảnh 3x3 (Homography)
// ============================================================================

/**
 * @brief Ma trận homography 3x3 lưu theo hàng (row-major).
 * Ánh xạ tọa độ từ ảnh B sang ảnh A: [x_A, y_A, 1]^T ~ H * [x_B, y_B, 1]^T
 */
struct Homography {
    double h[9]; // [h00, h01, h02, h10, h11, h12, h20, h21, h22]

    Homography() {
        // Mặc định khởi tạo là ma trận đơn vị
        h[0] = 1.0; h[1] = 0.0; h[2] = 0.0;
        h[3] = 0.0; h[4] = 1.0; h[5] = 0.0;
        h[6] = 0.0; h[7] = 0.0; h[8] = 1.0;
    }

    static Homography identity() {
        return Homography();
    }

    /**
     * @brief Biến đổi tọa độ điểm (x, y) thành (xp, yp) thông qua ma trận homography H.
     */
    void apply(double x, double y, double& xp, double& yp) const {
        double z = h[6] * x + h[7] * y + h[8];
        if (std::abs(z) < 1e-12) {
            z = (z >= 0.0 ? 1e-12 : -1e-12);
        }
        xp = (h[0] * x + h[1] * y + h[2]) / z;
        yp = (h[3] * x + h[4] * y + h[5]) / z;
    }

    /**
     * @brief Tính ma trận nghịch đảo giải tích 3x3.
     * @return true nếu ma trận không suy biến và tính toán thành công.
     */
    bool inverse(Homography& inv) const {
        double det = h[0] * (h[4] * h[8] - h[5] * h[7]) -
                     h[1] * (h[3] * h[8] - h[5] * h[6]) +
                     h[2] * (h[3] * h[7] - h[4] * h[6]);

        if (std::abs(det) < 1e-12) {
            return false;
        }

        double invdet = 1.0 / det;
        inv.h[0] =  (h[4] * h[8] - h[5] * h[7]) * invdet;
        inv.h[1] = -(h[1] * h[8] - h[2] * h[7]) * invdet;
        inv.h[2] =  (h[1] * h[5] - h[2] * h[4]) * invdet;

        inv.h[3] = -(h[3] * h[8] - h[5] * h[6]) * invdet;
        inv.h[4] =  (h[0] * h[8] - h[2] * h[6]) * invdet;
        inv.h[5] = -(h[0] * h[5] - h[2] * h[3]) * invdet;

        inv.h[6] =  (h[3] * h[7] - h[4] * h[6]) * invdet;
        inv.h[7] = -(h[0] * h[7] - h[1] * h[6]) * invdet;
        inv.h[8] =  (h[0] * h[4] - h[1] * h[3]) * invdet;

        return true;
    }
};

// ============================================================================
// 5. Tham số thuật toán toàn cục (Tránh dùng số cố định trực tiếp trong mã xử lý)
// ============================================================================

struct Params {
    // Output surface in the reference camera A; matching/H stay in image pixels.
    bool cylindrical = false;
    double focal_px = 0.0; // 0 = image A width (uncalibrated trial value).
    // Giai đoạn 1: Chuyển ảnh xám & Làm mờ Gauss
    float blur_sigma = 1.0f;
    int   blur_radius = 2; // Bán kính kernel: kích thước cửa sổ = 2 * blur_radius + 1 (vd: 5)

    // Giai đoạn 2: Phát hiện điểm đặc trưng (Harris / FAST + NMS)
    int   max_keypoints = 2000;       // Giữ lại K điểm đặc trưng có phản hồi tốt nhất
    float harris_k = 0.04f;           // Hệ số thực nghiệm trong công thức Harris
    float corner_threshold = 1e-4f;   // Ngưỡng lọc giá trị phản hồi góc
    int   nms_window_size = 5;        // Kích thước cửa sổ khử cực đại cục bộ (Non-Maximum Suppression)

    // Giai đoạn 3: Trích xuất vector mô tả nhị phân (BRIEF / ORB)
    int   descriptor_bits = 256;      // Chiều dài vector mô tả: 256 bit (32 byte)
    int   patch_size = 31;            // Kích thước cạnh vùng lân cận quanh điểm đặc trưng

    // Giai đoạn 4: So khớp điểm đặc trưng
    float match_ratio_threshold = 0.75f; // Ngưỡng kiểm tra tỉ số khoảng cách Lowe
    bool  match_cross_check = true;      // Bật đối sánh chéo hai chiều (mutual nearest-neighbor)

    // Giai đoạn 5: Ước lượng Homography mạnh mẽ với RANSAC
    int    ransac_iterations = 2000;     // Số lần lặp tìm mẫu của RANSAC
    double ransac_inlier_thresh = 3.0;   // Ngưỡng sai số tái chiếu cho điểm đồng thuận (pixel)
    double ransac_confidence = 0.99;     // Xác suất kỳ vọng tìm thấy tập mẫu tốt

    // Giai đoạn 6: Biến đổi ngược & Hòa trộn ảnh
    int   blend_mode = 0; // 0 = hòa trộn tuyến tính (feathering), 1 = lấy trung bình cộng
};

// ============================================================================
// 6. Thống kê thời gian từng giai đoạn (tính bằng mili-giây)
// ============================================================================

struct StageTimes {
    double stage1_gray_blur_ms  = 0.0;
    double stage2_keypoint_ms   = 0.0;
    double stage3_descriptor_ms = 0.0;
    double stage4_matching_ms   = 0.0;
    double stage5_homography_ms = 0.0;
    double stage6_warp_blend_ms = 0.0;
    double transfer_ms          = 0.0; // Thời gian sao chép dữ liệu Host <-> Device (luôn bằng 0.0 với V0)
    double total_ms             = 0.0; // Tổng thời gian tính toán thực tế của các giai đoạn
};

} // namespace tricore
