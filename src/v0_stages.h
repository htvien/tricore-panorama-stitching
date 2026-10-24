// File: v0_stages.h
// Tác giả: Nhóm 17 - TriCore
// Mục đích: Khai báo hàm cho 6 giai đoạn trong pipeline xử lý tuần tự (V0)

#pragma once

#include "common.h"
#include <vector>

namespace tricore {

// ============================================================================
// Giai đoạn 1-3: Tiền xử lý & Trích xuất đặc trưng mức thấp (Phụ trách: Cao Quốc Tuấn)
// ============================================================================

/**
 * @brief Giai đoạn 1a: Chuyển đổi ảnh RGB sang ảnh mức xám (grayscale) 8-bit 1 kênh.
 * Áp dụng trọng số chuẩn ITU-R BT.601: Y = 0.299*R + 0.587*G + 0.114*B.
 */
void to_gray(const Image& in, Image& out_gray);

/**
 * @brief Giai đoạn 1b: Làm mờ Gauss 2D bằng hai lượt lọc 1D khả tách (ngang và dọc).
 */
void gaussian_blur(const Image& in, Image& out_blur, float sigma, int radius);

/**
 * @brief Giai đoạn 2: Phát hiện góc / điểm đặc trưng kết hợp lọc cực đại cục bộ (NMS) và chọn top-K điểm tốt nhất.
 * Lựa chọn mặc định: Phản hồi góc Harris hoặc FAST.
 */
void detect_keypoints(const Image& gray_img, std::vector<Keypoint>& keypoints, const Params& params);

/**
 * @brief Giai đoạn 3: Tính toán vector mô tả đặc trưng.
 * Lựa chọn mặc định: Vector nhị phân 256-bit kiểu BRIEF/ORB dựa trên so sánh cường độ sáng cục bộ.
 */
void compute_descriptors(const Image& gray_img, const std::vector<Keypoint>& keypoints,
                         std::vector<Descriptor>& descriptors, const Params& params);

// ============================================================================
// Giai đoạn 4-5: So khớp đặc trưng & Ước lượng hình học (Phụ trách: Nguyễn Kim Quốc)
// ============================================================================

/**
 * @brief Giai đoạn 4: So khớp vector mô tả bằng khoảng cách Hamming vét cạn (brute-force), kiểm tra tỉ số Lowe và đối sánh chéo.
 */
void match_descriptors(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
                       std::vector<Match>& matches, const Params& params);

/**
 * @brief Hàm bổ trợ Giai đoạn 5: Tính sai số tái chiếu khoảng cách Euclid (theo pixel) giữa ptA và H * ptB.
 */
double reproject_error(const Homography& H, const Keypoint& ptA, const Keypoint& ptB);

/**
 * @brief Hàm bổ trợ Giai đoạn 5: Thuật toán biến đổi tuyến tính trực tiếp 4 điểm (4-Point DLT) để giải ma trận homography 3x3.
 */
// False cho mẫu suy biến/không hữu hạn; H được reset identity khi thất bại.
bool dlt_4pt(const Keypoint ptsA[4], const Keypoint ptsB[4], Homography& H);

/**
 * @brief Giai đoạn 5: Ước lượng ma trận homography bền vững bằng thuật toán RANSAC từ các cặp điểm so khớp.
 * Tìm ma trận biến đổi xạ ảnh H ánh xạ tọa độ từ ảnh B sang ảnh A.
 */
bool estimate_homography_ransac(const std::vector<Keypoint>& kptsA,
                                const std::vector<Keypoint>& kptsB,
                                const std::vector<Match>& matches,
                                Homography& best_H,
                                std::vector<int>& inlier_indices,
                                const Params& params);

// ============================================================================
// Giai đoạn 6: Biến đổi hình học khung vẽ & Hòa trộn (Phụ trách: Huỳnh Trọng Viên)
// ============================================================================

/**
 * @brief Giai đoạn 6: Cấp phát khung vẽ (canvas), biến đổi ngược kết hợp nội suy song tuyến và hòa trộn dải mềm.
 * Uốn ảnh B vào hệ tọa độ của ảnh A và làm mịn chuyển tiếp tại vùng chồng lấp.
 */
// Returns false and clears out on invalid H/canvas; never silently returns A.
bool warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params);

} // namespace tricore
