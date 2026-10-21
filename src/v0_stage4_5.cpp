// File: v0_stage4_5.cpp
// Tác giả: Nguyễn Kim Quốc
// Mục đích: Khung triển khai tuần tự cho Giai đoạn 4 và 5 (So khớp đặc trưng & Ước lượng Homography bằng RANSAC)

// ============================================================================
// ĐỊNH HƯỚNG PHƯƠNG PHÁP (Đề xuất cơ sở - Nguyễn Kim Quốc hoàn thiện và báo cáo):
// Giai đoạn 4: So khớp khoảng cách Hamming vét cạn (Brute-Force) kết hợp kiểm định tỉ số láng giềng gần thứ hai của Lowe
//              (d1 / d2 < ratio_threshold) và kiểm tra chéo hai chiều (đảm bảo tính nhất quán đối ứng).
// Giai đoạn 5: Thuật toán RANSAC kết hợp biến đổi tuyến tính trực tiếp 4 điểm đã chuẩn hóa (4-Point Normalized DLT)
//              để ước lượng ma trận xạ ảnh 3x3 H ánh xạ tọa độ ảnh B sang ảnh A:
//              [x_A, y_A, 1]^T ~ H * [x_B, y_B, 1]^T, kèm bước đếm số lượng điểm đồng thuận (inliers).
// ============================================================================

#include "v0_stages.h"
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>

namespace tricore {

static bool s_stub_warn_stage4 = false;
static bool s_stub_warn_stage5 = false;

// ============================================================================
// GIAI ĐOẠN 4: So khớp vector mô tả đặc trưng
// ============================================================================
/**
 * @param descA Tập vector mô tả trích xuất từ ảnh A (kích thước N_A).
 * @param descB Tập vector mô tả trích xuất từ ảnh B (kích thước N_B).
 * @param matches Danh sách các cặp so khớp đã lọc (idxA, idxB, distance).
 * @param params Tham số thuật toán (params.match_ratio_threshold, params.match_cross_check).
 */
void match_descriptors(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
                       std::vector<Match>& matches, const Params& params) {
    if (!s_stub_warn_stage4) {
        std::cout << "[STUB] Stage 4: match_descriptors (Owner: Member B)\n";
        s_stub_warn_stage4 = true;
    }

    matches.clear();

    // TODO(Nguyễn Kim Quốc): Triển khai so khớp khoảng cách Hamming vét cạn kết hợp kiểm định tỉ số Lowe.
    // Các bước thuật toán:
    // 1. Với mỗi vector mô tả i trong descA:
    //    Tìm điểm khớp tốt nhất thứ 1 (khoảng cách Hamming nhỏ nhất d1) và thứ 2 (khoảng cách d2) trong descB.
    // 2. Kiểm định tỉ số Lowe: Nếu (float)d1 / (float)d2 < params.match_ratio_threshold:
    //    Lưu cặp ứng viên (i, best_j, d1).
    // 3. (Tùy chọn / params.match_cross_check): Tìm điểm khớp tốt nhất của best_j trong descA.
    //    Chỉ giữ lại cặp nếu điểm khớp tốt nhất của best_j trong A chính là i (nhất quán hai chiều).

    // Mã giữ chỗ an toàn: ghép nối các chỉ số tương ứng nếu số lượng phần tử khớp nhau
    size_t count = std::min(descA.size(), descB.size());
    for (size_t i = 0; i < count; ++i) {
        matches.emplace_back(static_cast<int>(i), static_cast<int>(i), 0.0f);
    }
    (void)params;
}

// ============================================================================
// HÀM BỔ TRỢ GIAI ĐOẠN 5: Tính sai số tái chiếu
// ============================================================================
/**
 * @brief Tính khoảng cách Euclid giữa điểm ptA và điểm dự đoán H * ptB.
 * Lưu ý: Do ảnh B được biến đổi về hệ tọa độ của ảnh A, H ánh xạ ptB -> dự đoán tọa độ ptA.
 */
double reproject_error(const Homography& H, const Keypoint& ptA, const Keypoint& ptB) {
    double xp = 0.0;
    double yp = 0.0;
    H.apply(static_cast<double>(ptB.x), static_cast<double>(ptB.y), xp, yp);
    double dx = xp - static_cast<double>(ptA.x);
    double dy = yp - static_cast<double>(ptA.y);
    return std::sqrt(dx * dx + dy * dy);
}

// ============================================================================
// HÀM BỔ TRỢ GIAI ĐOẠN 5: Biến đổi tuyến tính trực tiếp 4 điểm (4-Point DLT)
// ============================================================================
/**
 * @param ptsA 4 điểm đặc trưng trên ảnh A.
 * @param ptsB 4 điểm đặc trưng tương ứng trên ảnh B.
 * @param H Ma trận homography 3x3 đầu ra ánh xạ B -> A.
 */
void dlt_4pt(const Keypoint ptsA[4], const Keypoint ptsB[4], Homography& H) {
    // TODO(Nguyễn Kim Quốc): Triển khai thuật toán 4-point DLT để giải hệ phương trình Ah = 0.
    // Các bước thuật toán:
    // 1. (Khuyến nghị): Chuẩn hóa tọa độ điểm (chuẩn hóa Hartley: trọng tâm tại gốc tọa độ, khoảng cách trung bình = sqrt(2)).
    // 2. Xây dựng ma trận hệ phương trình tuyến tính A kích thước 8x9 từ 4 cặp điểm tương ứng (xi, yi) trong B -> (ui, vi) trong A:
    //    Hàng 2i:   [-xi, -yi, -1,    0,   0,  0,  ui*xi, ui*yi, ui]
    //    Hàng 2i+1: [  0,   0,  0, -xi, -yi, -1,  vi*xi, vi*yi, vi]
    // 3. Giải tìm h bằng phân tích suy biến SVD (A = U S V^T, h là cột cuối cùng của V) hoặc phương pháp khử Gauss.
    // 4. Khử chuẩn hóa: H = T_A^{-1} * H_norm * T_B.
    // 5. Chuẩn hóa H sao cho H[8] == 1.0 (nếu khác 0).

    // Mã giữ chỗ an toàn: trả về ma trận homography đơn vị
    H = Homography::identity();
    (void)ptsA;
    (void)ptsB;
}

// ============================================================================
// GIAI ĐOẠN 5: Ước lượng ma trận Homography bền vững với RANSAC
// ============================================================================
/**
 * @param kptsA Tập điểm đặc trưng trên ảnh A.
 * @param kptsB Tập điểm đặc trưng trên ảnh B.
 * @param matches Danh sách các cặp điểm so khớp giữa A và B.
 * @param best_H Ma trận homography tối ưu tìm được ánh xạ ảnh B sang ảnh A.
 * @param inlier_indices Danh sách chỉ số trong 'matches' thỏa mãn mô hình best_H (tập điểm đồng thuận).
 * @param params Tham số thuật toán (params.ransac_iterations, params.ransac_inlier_thresh).
 */
bool estimate_homography_ransac(const std::vector<Keypoint>& kptsA,
                                const std::vector<Keypoint>& kptsB,
                                const std::vector<Match>& matches,
                                Homography& best_H,
                                std::vector<int>& inlier_indices,
                                const Params& params) {
    if (!s_stub_warn_stage5) {
        std::cout << "[STUB] Stage 5: estimate_homography_ransac (Owner: Member B)\n";
        s_stub_warn_stage5 = true;
    }

    inlier_indices.clear();
    best_H = Homography::identity();

    if (matches.size() < 4) {
        std::cerr << "[Warning] Less than 4 matches available for RANSAC.\n";
        return false;
    }

    // TODO(Nguyễn Kim Quốc): Triển khai vòng lặp RANSAC.
    // Các bước thuật toán:
    // 1. Lặp iter từ 0 đến params.ransac_iterations - 1:
    //    a. Lấy mẫu ngẫu nhiên không hoàn lại 4 cặp điểm khớp không trùng lặp.
    //    b. Kiểm tra tính thẳng hàng (bỏ qua nếu 3 trong 4 điểm thẳng hàng - trường hợp suy biến).
    //    c. Tính ma trận H ứng viên bằng dlt_4pt(sample_ptsA, sample_ptsB, cand_H).
    //    d. Đếm số lượng điểm đồng thuận (inliers): Với mỗi cặp match m:
    //       dist = reproject_error(cand_H, kptsA[m.idxA], kptsB[m.idxB])
    //       nếu dist < params.ransac_inlier_thresh -> count++
    //    e. Nếu count > max_inliers:
    //       max_inliers = count, best_H = cand_H, cập nhật danh sách inliers tốt nhất.
    // 2. (Tinh chỉnh tùy chọn): Tính toán lại H trên toàn bộ tập điểm đồng thuận bằng SVD DLT.

    // Mã giữ chỗ an toàn: xem tất cả các cặp là inliers và trả về ma trận đơn vị H
    for (size_t i = 0; i < matches.size(); ++i) {
        inlier_indices.push_back(static_cast<int>(i));
    }
    (void)kptsA;
    (void)kptsB;
    (void)params;
    return true;
}

} // namespace tricore
