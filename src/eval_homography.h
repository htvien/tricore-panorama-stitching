// File: eval_homography.h
// Tác giả: Nhóm 17 - TriCore
// Mục đích: Đánh giá độ chính xác ma trận homography so với ground truth trên tập ảnh tổng hợp và benchmark

#pragma once

#include "common.h"
#include <string>

namespace tricore {

// Crop two overlapping views (75% source width each), then forward-warp B.
// warp maps B_crop -> B_warped. H_gt maps B_warped -> A and includes crop offset.
bool make_synthetic_pair(const Image& source, const Homography& warp,
                         Image& A, Image& B, Homography& H_gt);

struct HomographyEvalResult {
    double mean_corner_error_px = 0.0;
    double max_corner_error_px  = 0.0;
    double mean_grid_error_px   = 0.0;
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
