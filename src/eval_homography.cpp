// File: eval_homography.cpp
// Tác giả: Nhóm 17 - TriCore
// Mục đích: Cài đặt tính toán sai số homography và đọc/ghi tập tin phục vụ kiểm thử dữ liệu tổng hợp

#include "eval_homography.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <iomanip>

namespace tricore {

bool make_synthetic_pair(const Image& source, const Homography& warp,
                         Image& A, Image& B, Homography& H_gt) {
    A = Image{}; B = Image{}; H_gt = Homography::identity();
    if (source.empty() || source.channels != 3 || source.width < 64 || source.height < 32) return false;
    for (double v : warp.h) if (!std::isfinite(v)) return false;
    Homography inverse;
    if (!warp.inverse(inverse)) return false;
    const int width = source.width * 3 / 4;
    const int offset = source.width - width;
    A.allocate(width, source.height, 3); B.allocate(width, source.height, 3);
    for (int y = 0; y < A.height; ++y) for (int x = 0; x < A.width; ++x)
        for (int c = 0; c < 3; ++c) A.at(x,y,c) = source.at(x,y,c);
    // T_crop maps the unwarped right crop onto the left crop.
    // H_gt = T_crop * inverse(warp), including the crop offset.
    H_gt = inverse;
    for (int c = 0; c < 3; ++c) H_gt.h[c] = inverse.h[c] + offset * inverse.h[6+c];
    for (int y = 0; y < B.height; ++y) for (int x = 0; x < B.width; ++x) {
        const double z = inverse.h[6]*x + inverse.h[7]*y + inverse.h[8];
        if (!std::isfinite(z) || std::abs(z) < 1e-12) continue;
        double bx, by; inverse.apply(x,y,bx,by);
        if (!std::isfinite(bx) || !std::isfinite(by) || bx < 0 || by < 0 || bx > width-1 || by > B.height-1) continue;
        const int x0 = static_cast<int>(std::floor(bx)), y0 = static_cast<int>(std::floor(by));
        const int x1 = std::min(x0+1,width-1), y1 = std::min(y0+1,B.height-1);
        const double fx = bx-x0, fy = by-y0;
        for (int c = 0; c < 3; ++c) {
            const double top = (1-fx)*source.at(x0+offset,y0,c) + fx*source.at(x1+offset,y0,c);
            const double bottom = (1-fx)*source.at(x0+offset,y1,c) + fx*source.at(x1+offset,y1,c);
            B.at(x,y,c) = static_cast<uint8_t>(std::lround((1-fy)*top+fy*bottom));
        }
    }
    return true;
}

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

    fout << std::setprecision(17);
    for (int r = 0; r < 3; ++r) {
        fout << H.h[r * 3 + 0] << " "
             << H.h[r * 3 + 1] << " "
             << H.h[r * 3 + 2] << "\n";
    }
    return true;
}

} // namespace tricore
