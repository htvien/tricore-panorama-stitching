// File: v0_sequential.cpp
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo bên ngoài: Không
// Mục đích: Điều phối 6 giai đoạn của đường ống xử lý tuần tự kèm đo thời gian chi tiết từng bước

#include "versions.h"
#include "v0_stages.h"
#include <chrono>
#include <iostream>

namespace tricore {

using Clock = std::chrono::high_resolution_clock;

bool run_v0(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times) {
    if (A.empty() || B.empty()) {
        std::cerr << "[Error] Input image A or B is empty.\n";
        return false;
    }

    // Đặt lại cấu trúc lưu thông số thời gian
    times = StageTimes{};
    times.transfer_ms = 0.0; // V0 chạy hoàn toàn trên CPU: chi phí truyền dữ liệu bằng 0

    // Bộ đệm trung gian giữa các giai đoạn (tách riêng từng ảnh để hỗ trợ nạp dữ liệu song song trong CUDA V1/V2)
    Image grayA, grayB;
    Image blurA, blurB;
    std::vector<Keypoint> kptsA, kptsB;
    std::vector<Descriptor> descA, descB;
    std::vector<Match> matches;
    Homography H;
    std::vector<int> inliers;

    // ========================================================================
    // Giai đoạn 1: Chuyển ảnh xám + Làm mờ Gauss khả tách
    // ========================================================================
    auto t1_start = Clock::now();
    to_gray(A, grayA);
    gaussian_blur(grayA, blurA, params.blur_sigma, params.blur_radius);

    to_gray(B, grayB);
    gaussian_blur(grayB, blurB, params.blur_sigma, params.blur_radius);
    auto t1_end = Clock::now();
    times.stage1_gray_blur_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

    // ========================================================================
    // Giai đoạn 2: Phát hiện điểm đặc trưng (Harris / FAST + NMS + Top-K)
    // ========================================================================
    auto t2_start = Clock::now();
    detect_keypoints(blurA, kptsA, params);
    detect_keypoints(blurB, kptsB, params);
    auto t2_end = Clock::now();
    times.stage2_keypoint_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

    // ========================================================================
    // Giai đoạn 3: Tính toán vector mô tả đặc trưng (BRIEF / ORB 256-bit)
    // ========================================================================
    auto t3_start = Clock::now();
    compute_descriptors(blurA, kptsA, descA, params);
    compute_descriptors(blurB, kptsB, descB, params);
    auto t3_end = Clock::now();
    times.stage3_descriptor_ms = std::chrono::duration<double, std::milli>(t3_end - t3_start).count();

    // ========================================================================
    // Giai đoạn 4: So khớp điểm đặc trưng (Khoảng cách Hamming + Kiểm định tỉ số Lowe)
    // ========================================================================
    auto t4_start = Clock::now();
    match_descriptors(descA, descB, matches, params);
    auto t4_end = Clock::now();
    times.stage4_matching_ms = std::chrono::duration<double, std::milli>(t4_end - t4_start).count();

    // ========================================================================
    // Giai đoạn 5: Ước lượng ma trận Homography (RANSAC kết hợp 4-Point DLT)
    // ========================================================================
    auto t5_start = Clock::now();
    bool ransac_ok = estimate_homography_ransac(kptsA, kptsB, matches, H, inliers, params);
    auto t5_end = Clock::now();
    times.stage5_homography_ms = std::chrono::duration<double, std::milli>(t5_end - t5_start).count();

    if (!ransac_ok) {
        std::cerr << "[Error] RANSAC failed: matches=" << matches.size()
                  << "; no panorama produced.\n";
        out = Image{};
        return false;
    }

    std::cout << "[Geometry] keypoints=" << kptsA.size() << "/" << kptsB.size()
              << " matches=" << matches.size() << " inliers=" << inliers.size() << "\n";
    std::cout << "[Geometry] H (B -> A):";
    for (double value : H.h) std::cout << " " << value;
    std::cout << "\n";

    // ========================================================================
    // Giai đoạn 6: Biến đổi ngược khung vẽ & Hòa trộn dải mềm (Feathering Blend)
    // ========================================================================
    auto t6_start = Clock::now();
    warp_and_blend(A, B, H, out, params);
    auto t6_end = Clock::now();
    times.stage6_warp_blend_ms = std::chrono::duration<double, std::milli>(t6_end - t6_start).count();

    // Tổng thời gian xử lý là tổng thời gian của các giai đoạn tính toán
    times.total_ms = times.stage1_gray_blur_ms +
                     times.stage2_keypoint_ms  +
                     times.stage3_descriptor_ms +
                     times.stage4_matching_ms  +
                     times.stage5_homography_ms +
                     times.stage6_warp_blend_ms;

    return true;
}

// Khung hàm giữ chỗ cho các mốc phát triển CUDA tiếp theo (Đồ án cuối kỳ)
bool run_v1(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Nhóm 17 Đồ án cuối kỳ - Triển khai CUDA cơ bản
    return false;
}

bool run_v2(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Nhóm 17 Đồ án cuối kỳ - Tối ưu bộ nhớ chia sẻ (shared memory) & truy cập bộ nhớ kết hợp
    return false;
}

bool run_v3(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Nhóm 17 Đồ án cuối kỳ - Luồng streams, tính toán đồng thời, chỉ thị nội tại Warp/Tensor
    return false;
}

} // namespace tricore
