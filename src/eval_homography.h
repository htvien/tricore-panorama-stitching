// File: eval_homography.h
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo bên ngoài: Không
// Mục đích: Đánh giá độ chính xác ma trận homography so với ground truth trên tập ảnh tổng hợp và benchmark

#pragma once

#include "common.h"
#include <string>

namespace tricore {

// Cắt 2 góc nhìn chồng lấp (mỗi ảnh 75% bề rộng ảnh gốc), sau đó forward-warp B.
// warp ánh xạ B_crop -> B_warped. H_gt ánh xạ B_warped -> A và bao gồm cả offset cắt ảnh.
bool make_synthetic_pair(const Image& source, const Homography& warp,
                         Image& A, Image& B, Homography& H_gt);

struct HomographyEvalResult {
    double mean_corner_error_px = std::numeric_limits<double>::infinity();
    double max_corner_error_px  = std::numeric_limits<double>::infinity();
    double mean_grid_error_px   = std::numeric_limits<double>::infinity();
    bool success = false;
};

/**
 * @brief Tính sai số tái chiếu của ma trận H ước lượng so với ground-truth H trên 4 góc ảnh và lưới nội suy.
 * @param H_est Ma trận homography ước lượng được.
 * @param H_gt Ma trận homography chuẩn thực tế (ground truth).
 * @param width Chiều rộng ảnh theo pixel.
 * @param height Chiều cao ảnh theo pixel.
 * @return HomographyEvalResult chứa sai số góc trung bình, sai số góc lớn nhất và sai số lưới điểm.
 */
HomographyEvalResult evaluate_homography(const Homography& H_est, const Homography& H_gt,
                                         int width, int height);

/**
 * @brief Đọc ma trận homography 3x3 từ tập tin văn bản thuần (gồm 9 số thực phân tách bằng khoảng trắng).
 */
bool load_homography_file(const std::string& filepath, Homography& H);

/**
 * @brief Ghi ma trận homography 3x3 vào tập tin văn bản theo định dạng lưới 3 dòng x 3 cột.
 */
bool save_homography_file(const std::string& filepath, const Homography& H);

} // namespace tricore
