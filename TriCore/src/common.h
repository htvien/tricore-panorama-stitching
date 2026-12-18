// File: common.h
// Tác giả: Nhóm 17 - TriCore
// Tham khảo bên ngoài: Không (Cấu trúc dữ liệu tự định nghĩa theo đặc tả môn học)
// Mục đích: Cấu trúc dữ liệu lõi, tham số đường ống xử lý và số đo thời gian thực thi

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <limits>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__CUDACC__) || defined(__CUDA_ARCH__)
#define TRICORE_HD __host__ __device__
#else
#define TRICORE_HD
#endif

namespace tricore {

// 1. Cấu trúc biểu diễn hình ảnh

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

// 2. Điểm đặc trưng (Keypoint) & Vector mô tả (Descriptor)

/**
 * @brief Điểm đặc trưng với tọa độ 2D mức dưới pixel, độ phản hồi góc và góc hướng.
 */
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    float angle = 0.0f; // Đơn vị radian hoặc độ (tùy chọn nhằm đảm bảo tính bất biến với phép quay)

    TRICORE_HD Keypoint() : x(0.0f), y(0.0f), response(0.0f), angle(0.0f) {}
    TRICORE_HD Keypoint(float px, float py, float resp = 0.0f, float ang = 0.0f)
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

    TRICORE_HD Descriptor() {
        words[0] = 0;
        words[1] = 0;
        words[2] = 0;
        words[3] = 0;
    }

    TRICORE_HD void clear() {
        words[0] = 0;
        words[1] = 0;
        words[2] = 0;
        words[3] = 0;
    }
};

/**
 * @brief Tính khoảng cách Hamming (số bit khác biệt) giữa hai vector mô tả 256-bit.
 */
TRICORE_HD inline int hamming_distance(const Descriptor& a, const Descriptor& b) {
#if defined(__CUDA_ARCH__)
    return __popcll(a.words[0] ^ b.words[0]) +
           __popcll(a.words[1] ^ b.words[1]) +
           __popcll(a.words[2] ^ b.words[2]) +
           __popcll(a.words[3] ^ b.words[3]);
#elif defined(_MSC_VER)
    int dist = 0;
    for (int i = 0; i < 4; ++i) {
        dist += static_cast<int>(__popcnt64(a.words[i] ^ b.words[i]));
    }
    return dist;
#else
    int dist = 0;
    for (int i = 0; i < 4; ++i) {
        dist += __builtin_popcountll(a.words[i] ^ b.words[i]);
    }
    return dist;
#endif
}

// 3. Cặp điểm tương đồng (Feature Match)

/**
 * @brief Lưu chỉ số điểm đặc trưng tương ứng giữa ảnh A và ảnh B.
 */
struct Match {
    int idxA = -1;
    int idxB = -1;
    float distance = 0.0f;

    TRICORE_HD Match() : idxA(-1), idxB(-1), distance(0.0f) {}
    TRICORE_HD Match(int a, int b, float dist) : idxA(a), idxB(b), distance(dist) {}
};

// 4. Ma trận biến đổi xạ ảnh 3x3 (Homography)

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
        if (!project_checked(x, y, xp, yp))
            xp = yp = std::numeric_limits<double>::quiet_NaN();
    }

    // Loại bỏ các phép chiếu không xác định thay vì tự tạo mẫu số bị kẹp.
    bool project_checked(double x, double y, double& xp, double& yp) const {
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        double scale = 0.0;
        for (double v : h) {
            if (!std::isfinite(v)) return false;
            scale = std::max(scale, std::abs(v));
        }
        if (scale == 0.0) return false;
        const double a = h[6]/scale*x, b = h[7]/scale*y, c = h[8]/scale;
        const double z = a+b+c;
        const double bound = std::abs(a)+std::abs(b)+std::abs(c);
        if (!std::isfinite(z) || bound == 0.0 || std::abs(z) <= 1e-12*bound) return false;
        const double px = (h[0]/scale*x + h[1]/scale*y + h[2]/scale)/z;
        const double py = (h[3]/scale*x + h[4]/scale*y + h[5]/scale)/z;
        if (!std::isfinite(px) || !std::isfinite(py)) return false;
        xp = px; yp = py;
        return true;
    }

    /**
     * @brief Tính ma trận nghịch đảo giải tích 3x3.
     * @return true nếu ma trận không suy biến và tính toán thành công.
     */
    bool inverse(Homography& inv) const {
        double scale = 0.0;
        for (double v : h) {
            if (!std::isfinite(v)) return false;
            scale = std::max(scale, std::abs(v));
        }
        if (scale == 0.0) return false;
        long double a[9], co[9];
        for (int i=0;i<9;++i) a[i]=static_cast<long double>(h[i])/scale;
        co[0]=a[4]*a[8]-a[5]*a[7]; co[1]=a[2]*a[7]-a[1]*a[8];
        co[2]=a[1]*a[5]-a[2]*a[4]; co[3]=a[5]*a[6]-a[3]*a[8];
        co[4]=a[0]*a[8]-a[2]*a[6]; co[5]=a[2]*a[3]-a[0]*a[5];
        co[6]=a[3]*a[7]-a[4]*a[6]; co[7]=a[1]*a[6]-a[0]*a[7];
        co[8]=a[0]*a[4]-a[1]*a[3];
        const long double det=a[0]*co[0]+a[1]*co[3]+a[2]*co[6];
        const long double bound=std::abs(a[0]*a[4]*a[8])+std::abs(a[0]*a[5]*a[7])
            +std::abs(a[1]*a[3]*a[8])+std::abs(a[1]*a[5]*a[6])
            +std::abs(a[2]*a[3]*a[7])+std::abs(a[2]*a[4]*a[6]);
        if (!std::isfinite(det) || bound==0 || std::abs(det)<=1e-12L*bound) return false;
        Homography candidate;
        for (int i=0;i<9;++i) {
            candidate.h[i]=static_cast<double>((co[i]/det)/scale);
            if (!std::isfinite(candidate.h[i])) return false;
        }
        inv=candidate; // Hỗ trợ trường hợp đầu vào và đầu ra trùng nhau (in-place)
        return true;
    }
};

// 5. Tham số thuật toán toàn cục (Tránh dùng số cố định trực tiếp trong mã xử lý)

struct Params {
    // Mặt chiếu đầu ra theo camera tham chiếu A; matching/H giữ theo pixel ảnh.
    bool cylindrical = false;
    double focal_px = 0.0; // 0 = bề rộng ảnh A (giá trị thử nghiệm chưa hiệu chuẩn).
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

    // Tùy chọn kiểm định tính nhất quán (Differential Verification Dump)
    std::string dump_dir = ""; // Thư mục xuất hiện vật kiểm thử; rỗng = tắt
};

// 6. Thống kê thời gian từng giai đoạn (tính bằng mili-giây)

struct StageTimes {
    double stage1_gray_blur_ms  = 0.0;
    double stage2_keypoint_ms   = 0.0;
    double stage3_descriptor_ms = 0.0;
    double stage4_matching_ms   = 0.0;
    double stage5_homography_ms = 0.0;
    double stage6_warp_blend_ms = 0.0;
    double transfer_ms          = 0.0; // Thời gian sao chép dữ liệu Host <-> Device (luôn bằng 0.0 với V0)
    double total_ms             = 0.0; // Tổng thời gian tính toán thực tế của các giai đoạn
    // Các trường mở rộng cho GPU (bảo đảm thứ tự cột CSV theo kế hoạch Mục 2.2)
    double h2d_ms               = 0.0;
    double d2h_ms               = 0.0;
    double kernel_total_ms      = 0.0;
    std::string gpu_name        = "CPU";
};

// 7. Hằng số an toàn cho bộ đệm Canvas đầu ra
constexpr double kMaxCanvasScale  = 8.0;
constexpr double kMaxCanvasPixels = 100000000.0; // Giới hạn cứng 100 MP (~300 MB RGB8)

// 8. Cấu trúc và hàm tiện ích trọng số Gauss & Mẫu nhị phân BRIEF (Hoàn toàn độc lập Translation Unit)

struct GaussWeights5 {
    float w[5];
};

inline GaussWeights5 compute_gauss_weights(float blur_sigma) {
    GaussWeights5 gw{};
    if (!std::isfinite(blur_sigma) || blur_sigma <= 0.0f) {
        gw.w[0] = 0.0f;
        gw.w[1] = 0.0f;
        gw.w[2] = 1.0f;
        gw.w[3] = 0.0f;
        gw.w[4] = 0.0f;
        return gw;
    }
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        float weight = std::exp(-(static_cast<float>(i * i)) / (2.0f * blur_sigma * blur_sigma));
        gw.w[i + 2] = weight;
        sum += weight;
    }
    for (int i = 0; i < 5; ++i) gw.w[i] /= sum;
    return gw;
}

} // namespace tricore
