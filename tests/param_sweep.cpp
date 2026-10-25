// File: param_sweep.cpp
// Tác giả: Nhóm 17 - TriCore (Cao Quốc Tuấn, Nguyễn Kim Quốc, Huỳnh Trọng Viên)
// Tham khảo bên ngoài: Không (stb_image chỉ dùng để đọc ảnh)
// Mục đích: Thí nghiệm độ nhạy tham số (ratio, patch, K, ngưỡng RANSAC, cross-check)
//           trên một cặp ảnh, dùng đúng Stage 1-5 của V0 trong src/. Đây là công cụ
//           chẩn đoán để biện luận chọn tham số; KHÔNG dùng làm benchmark thời gian.
//
// Cách dùng: param_sweep <ảnh_trái> <ảnh_phải> <nhãn_site> <chiều_rộng> [file_dump_match]
// Nếu có file_dump_match: ghi các match của cấu hình baseline dạng CSV
// (ax,ay,bx,by,is_inlier) để vẽ phân bố không gian của inlier/outlier.
// Mỗi dòng đầu ra: SWEEP,site,width,group,config,kptsA,kptsB,matches,inliers,
//                  inlier_pct,cover_x_pct,cover_y_pct,median_err_px,h_shift_px
// h_shift_px = độ lệch tối đa của 4 góc ảnh B (chiếu qua H) so với H của cấu hình
// baseline; đo mức thay đổi căn chỉnh khi đổi tham số (không phải sai số ground truth).
#include "v0_stages.h"
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace tricore;

namespace {

Image load(const char* path) {
    int w, h, c;
    unsigned char* pixels = stbi_load(path, &w, &h, &c, 3);
    if (!pixels) return {};
    Image image(w, h, 3);
    std::memcpy(image.data.data(), pixels, image.data.size());
    stbi_image_free(pixels);
    return image;
}

struct Config {
    const char* group;
    std::string name;
    Params params;
};

bool project(const Homography& H, double x, double y, double& px, double& py) {
    const double w = H.h[6] * x + H.h[7] * y + H.h[8];
    if (!std::isfinite(w) || std::fabs(w) < 1e-12) return false;
    px = (H.h[0] * x + H.h[1] * y + H.h[2]) / w;
    py = (H.h[3] * x + H.h[4] * y + H.h[5]) / w;
    return true;
}

double median(std::vector<double> v) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: param_sweep <left> <right> <site> <width> [dump_matches.csv]\n";
        return 2;
    }
    Image a = load(argv[1]), b = load(argv[2]);
    if (a.empty() || b.empty()) return 3;
    const std::string site = argv[3];
    const int width = std::atoi(argv[4]);

    std::vector<Config> configs;
    auto add = [&](const char* group, const std::string& name, auto mutate) {
        Params p;
        mutate(p);
        configs.push_back({group, name, p});
    };
    add("baseline", "baseline", [](Params&) {});
    for (float r : {0.60f, 0.70f, 0.80f, 0.90f})
        add("ratio", "ratio=" + std::to_string(r).substr(0, 4), [r](Params& p) { p.match_ratio_threshold = r; });
    add("crosscheck", "no_cross_check", [](Params& p) { p.match_cross_check = false; });
    for (int patch : {15, 63})
        add("patch", "patch=" + std::to_string(patch), [patch](Params& p) { p.patch_size = patch; });
    for (int k : {500, 1000, 4000})
        add("K", "K=" + std::to_string(k), [k](Params& p) { p.max_keypoints = k; });
    for (double t : {1.5, 6.0})
        add("ransac_thresh", "thresh=" + std::to_string(t).substr(0, 3), [t](Params& p) { p.ransac_inlier_thresh = t; });

    const double corners[4][2] = {{0, 0}, {double(b.width), 0},
                                  {double(b.width), double(b.height)}, {0, double(b.height)}};
    Homography base;
    bool have_base = false;

    for (const Config& cfg : configs) {
        const Params& p = cfg.params;
        Image ga, gb, ba, bb;
        to_gray(a, ga);
        to_gray(b, gb);
        gaussian_blur(ga, ba, p.blur_sigma, p.blur_radius);
        gaussian_blur(gb, bb, p.blur_sigma, p.blur_radius);
        std::vector<Keypoint> ka, kb;
        std::vector<Descriptor> da, db;
        detect_keypoints(ba, ka, p);
        detect_keypoints(bb, kb, p);
        compute_descriptors(ba, ka, da, p);
        compute_descriptors(bb, kb, db, p);
        std::vector<Match> matches;
        match_descriptors(da, db, matches, p);
        Homography H;
        std::vector<int> inliers;
        const bool ok = estimate_homography_ransac(ka, kb, matches, H, inliers, p);

        double inlier_pct = 0, cx = 0, cy = 0, med = -1, shift = -1;
        if (ok && !matches.empty()) {
            inlier_pct = 100.0 * inliers.size() / matches.size();
            double lx = a.width, hx = 0, ly = a.height, hy = 0;
            std::vector<double> errors;
            for (int i : inliers) {
                const Keypoint& q = ka[matches[i].idxA];
                errors.push_back(reproject_error(H, q, kb[matches[i].idxB]));
                lx = std::min(lx, double(q.x)); hx = std::max(hx, double(q.x));
                ly = std::min(ly, double(q.y)); hy = std::max(hy, double(q.y));
            }
            cx = 100.0 * (hx - lx) / a.width;
            cy = 100.0 * (hy - ly) / a.height;
            med = median(errors);
            if (cfg.name == "baseline") {
                base = H; have_base = true;
                if (argc == 6) {
                    std::ofstream dump(argv[5]);
                    std::vector<char> is_inlier(matches.size(), 0);
                    for (int i : inliers) is_inlier[static_cast<size_t>(i)] = 1;
                    dump << "ax,ay,bx,by,inlier\n";
                    for (size_t i = 0; i < matches.size(); ++i) {
                        const Keypoint& qa = ka[matches[i].idxA];
                        const Keypoint& qb = kb[matches[i].idxB];
                        dump << qa.x << "," << qa.y << "," << qb.x << "," << qb.y << ","
                             << int(is_inlier[i]) << "\n";
                    }
                }
            }
            if (have_base) {
                shift = 0;
                for (const auto& c : corners) {
                    double x0, y0, x1, y1;
                    if (project(base, c[0], c[1], x0, y0) && project(H, c[0], c[1], x1, y1))
                        shift = std::max(shift, std::hypot(x1 - x0, y1 - y0));
                    else
                        shift = -1;
                }
            }
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "SWEEP," << site << "," << width << "," << cfg.group << "," << cfg.name << ","
                  << ka.size() << "," << kb.size() << "," << matches.size() << ","
                  << (ok ? inliers.size() : 0) << "," << inlier_pct << "," << cx << "," << cy << ","
                  << med << "," << shift << "\n";
    }
    return 0;
}
