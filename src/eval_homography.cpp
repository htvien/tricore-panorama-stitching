// File: eval_homography.cpp
// Tác giả: Nhóm 17 - TriCore
// Mục đích: Cài đặt tính toán sai số homography và đọc/ghi tập tin phục vụ kiểm thử dữ liệu tổng hợp

#include "eval_homography.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>

namespace tricore {

HomographyEvalResult evaluate_homography(const Homography& H_est, const Homography& H_gt,
                                         int width, int height) {
    HomographyEvalResult result;
    if (width <= 0 || height <= 0) {
        result.success = false;
        return result;
    }

    // 1. Đánh giá sai số trên 4 góc của ảnh
    const double corners[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(width - 1), 0.0},
        {static_cast<double>(width - 1), static_cast<double>(height - 1)},
        {0.0, static_cast<double>(height - 1)}
    };

    double total_corner_err = 0.0;
    double max_corner_err = 0.0;

    for (int i = 0; i < 4; ++i) {
        double x_est = 0.0, y_est = 0.0;
        double x_gt = 0.0, y_gt = 0.0;

        H_est.apply(corners[i][0], corners[i][1], x_est, y_est);
        H_gt.apply(corners[i][0], corners[i][1], x_gt, y_gt);

        double dx = x_est - x_gt;
        double dy = y_est - y_gt;
        double err = std::sqrt(dx * dx + dy * dy);

        total_corner_err += err;
        max_corner_err = std::max(max_corner_err, err);
    }

    result.mean_corner_error_px = total_corner_err / 4.0;
    result.max_corner_error_px  = max_corner_err;

    // 2. Đánh giá sai số trên lưới 10x10 điểm bên trong ảnh
    const int grid_steps = 10;
    double total_grid_err = 0.0;
    int point_count = 0;

    for (int gy = 1; gy <= grid_steps; ++gy) {
        double py = (static_cast<double>(height - 1) * gy) / (grid_steps + 1);
        for (int gx = 1; gx <= grid_steps; ++gx) {
            double px = (static_cast<double>(width - 1) * gx) / (grid_steps + 1);

            double x_est = 0.0, y_est = 0.0;
            double x_gt = 0.0, y_gt = 0.0;

            H_est.apply(px, py, x_est, y_est);
            H_gt.apply(px, py, x_gt, y_gt);

            double dx = x_est - x_gt;
            double dy = y_est - y_gt;
            total_grid_err += std::sqrt(dx * dx + dy * dy);
            point_count++;
        }
    }

    result.mean_grid_error_px = (point_count > 0) ? (total_grid_err / point_count) : 0.0;
    result.success = true;
    return result;
}

bool load_homography_file(const std::string& filepath, Homography& H) {
    std::ifstream fin(filepath);
    if (!fin.is_open()) {
        std::cerr << "[Error] Cannot open homography file for reading: " << filepath << "\n";
        return false;
    }

    for (int i = 0; i < 9; ++i) {
        if (!(fin >> H.h[i])) {
            std::cerr << "[Error] Malformed homography file: expected 9 entries in " << filepath << "\n";
            return false;
        }
    }

    // Chuẩn hóa sao cho phần tử H[8] == 1.0 nếu có thể
    if (std::abs(H.h[8]) > 1e-12) {
        double scale = 1.0 / H.h[8];
        for (int i = 0; i < 9; ++i) {
            H.h[i] *= scale;
        }
    }
    return true;
}

bool save_homography_file(const std::string& filepath, const Homography& H) {
    std::ofstream fout(filepath);
    if (!fout.is_open()) {
        std::cerr << "[Error] Cannot open homography file for writing: " << filepath << "\n";
        return false;
    }

    for (int r = 0; r < 3; ++r) {
        fout << H.h[r * 3 + 0] << " "
             << H.h[r * 3 + 1] << " "
             << H.h[r * 3 + 2] << "\n";
    }
    return true;
}

} // namespace tricore
