// File: v0_stage4_5.cpp
// Tác giả: Nguyễn Kim Quốc
// Mục đích: Cài đặt tuần tự CPU giai đoạn 4 (so khớp Hamming) và giai đoạn 5 (ước lượng homography bằng normalized DLT và RANSAC).
// Tham khảo thuật toán: Hartley & Zisserman (Multiple View Geometry, 2nd ed., thuật toán 4.2 & 4.4); Lowe (2004) ratio test.

#include "v0_stages.h"
#include <array>
#include <limits>
#include <random>

namespace tricore {
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
struct Point { double x, y; };

bool finite_point(const Keypoint& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

// Chuẩn hóa Hartley: đưa trọng tâm về gốc tọa độ, khoảng cách trung bình bằng sqrt(2).
bool normalize(const std::vector<Keypoint>& input, std::vector<Point>& output,
               Homography& transform) {
    double cx = 0.0, cy = 0.0;
    for (const auto& p : input) {
        if (!finite_point(p)) return false;
        cx += p.x; cy += p.y;
    }
    cx /= input.size(); cy /= input.size();
    double distance = 0.0;
    for (const auto& p : input) distance += std::hypot(p.x - cx, p.y - cy);
    distance /= input.size();
    if (distance < 1e-12 || !std::isfinite(distance)) return false;
    const double s = std::sqrt(2.0) / distance;
    transform = Homography::identity();
    transform.h[0] = transform.h[4] = s;
    transform.h[2] = -s * cx; transform.h[5] = -s * cy;
    output.clear();
    for (const auto& p : input) output.push_back({s * (p.x - cx), s * (p.y - cy)});
    return true;
}

Homography multiply(const Homography& a, const Homography& b) {
    Homography result;
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
        result.h[3*r+c] = 0.0;
        for (int k = 0; k < 3; ++k) result.h[3*r+c] += a.h[3*r+k] * b.h[3*k+c];
    }
    return result;
}

bool general_position(const std::vector<Point>& points) {
    // Mẫu tối thiểu 4 điểm không được chứa 3 điểm thẳng hàng hoặc trùng nhau.
    for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
        for (int k = j + 1; k < 4; ++k) {
            const double area = (points[j].x - points[i].x) * (points[k].y - points[i].y)
                              - (points[j].y - points[i].y) * (points[k].x - points[i].x);
            if (std::abs(area) < 1e-6) return false;
        }
    return true;
}

// Tìm vector riêng ứng với trị riêng nhỏ nhất của A^T A bằng phép quay Jacobi.
// Lập A^T A làm bình phương số điều kiện, do đó chuẩn hóa là bắt buộc.
bool fit_homography(const std::vector<Keypoint>& ptsA,
                    const std::vector<Keypoint>& ptsB, Homography& H) {
    if (ptsA.size() < 4 || ptsA.size() != ptsB.size()) return false;
    std::vector<Point> a, b;
    Homography ta, tb;
    if (!normalize(ptsA, a, ta) || !normalize(ptsB, b, tb)) return false;
    if (a.size() == 4 && (!general_position(a) || !general_position(b))) return false;
    double ata[9][9] = {}, vectors[9][9] = {};
    for (int i = 0; i < 9; ++i) vectors[i][i] = 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = b[i].x, y = b[i].y, u = a[i].x, v = a[i].y;
        const double rows[2][9] = {
            {-x, -y, -1, 0, 0, 0, u*x, u*y, u},
            {0, 0, 0, -x, -y, -1, v*x, v*y, v}
        };
        for (const auto& row : rows) for (int r = 0; r < 9; ++r)
            for (int c = 0; c < 9; ++c) ata[r][c] += row[r] * row[c];
    }
    bool converged = false;
    for (int iteration = 0; iteration < 4096; ++iteration) {
        int p = 0, q = 1;
        double off = 0.0, scale = 0.0;
        for (int r = 0; r < 9; ++r) {
            scale = std::max(scale, std::abs(ata[r][r]));
            for (int c = r + 1; c < 9; ++c) if (std::abs(ata[r][c]) > off) {
                off = std::abs(ata[r][c]); p = r; q = c;
            }
        }
        if (off <= 1e-13 * std::max(1.0, scale)) { converged = true; break; }
        const double angle = 0.5 * std::atan2(2.0 * ata[p][q], ata[q][q] - ata[p][p]);
        const double c = std::cos(angle), s = std::sin(angle);
        const double app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                const double kp = ata[k][p], kq = ata[k][q];
                ata[k][p] = ata[p][k] = c*kp - s*kq;
                ata[k][q] = ata[q][k] = s*kp + c*kq;
            }
            const double vp = vectors[k][p], vq = vectors[k][q];
            vectors[k][p] = c*vp - s*vq; vectors[k][q] = s*vp + c*vq;
        }
        ata[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
        ata[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
        ata[p][q] = ata[q][p] = 0.0;
    }
    if (!converged) return false;
    std::array<int, 9> order{{0,1,2,3,4,5,6,7,8}};
    std::sort(order.begin(), order.end(), [&](int i, int j) { return ata[i][i] < ata[j][j]; });
    // Nếu có hơn 1 nghiệm triệt tiêu: hệ phương trình bị thiếu ràng buộc hình học.
    if (ata[order[1]][order[1]] <= 1e-10 * std::max(1.0, ata[order[8]][order[8]])) return false;
    Homography hn, inv_ta;
    for (int i = 0; i < 9; ++i) hn.h[i] = vectors[i][order[0]];
    if (!ta.inverse(inv_ta)) return false;
    Homography candidate = multiply(multiply(inv_ta, hn), tb);
    double scale = 0.0;
    for (double value : candidate.h) scale = std::max(scale, std::abs(value));
    if (!std::isfinite(scale) || scale == 0.0) return false;
    if (std::abs(candidate.h[8]) > 1e-12 * scale) scale = candidate.h[8];
    for (double& value : candidate.h) {
        value /= scale;
        if (!std::isfinite(value)) return false;
    }
    // Kiểm tra tính khả nghịch trên tọa độ đã chuẩn hóa để tránh ảnh hưởng của tỉ lệ tịnh tiến.
    Homography inverse;
    if (!hn.inverse(inverse)) return false;
    H = candidate;
    return true;
}
} // namespace

void match_descriptors(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
                       std::vector<Match>& matches, const Params& params) {
    matches.clear();
    // Kiểm định tỉ số Lowe cần ít nhất 2 ứng viên.
    if (descA.empty() || descB.size() < 2 || !std::isfinite(params.match_ratio_threshold)
        || params.match_ratio_threshold <= 0.0f || params.match_ratio_threshold > 1.0f) return;
    std::vector<int> reverse_best(descB.size(), -1), reverse_distance(descB.size(), 257);
    std::vector<Match> candidates;
    for (size_t i = 0; i < descA.size(); ++i) {
        int best = -1, first = 257, second = 257;
        for (size_t j = 0; j < descB.size(); ++j) {
            const int distance = hamming_distance(descA[i], descB[j]);
            if (distance < first) { second = first; first = distance; best = static_cast<int>(j); }
            else if (distance < second) second = distance;
            // Chọn chỉ số xuất hiện trước nếu khoảng cách bằng nhau để đảm bảo tính tất định.
            if (params.match_cross_check && distance < reverse_distance[j]) {
                reverse_distance[j] = distance; reverse_best[j] = static_cast<int>(i);
            }
        }
        // Dùng phép nhân thay cho phép chia để tránh chia cho 0; loại bỏ hai kết quả khớp tuyệt đối trùng nhau.
        if (first < params.match_ratio_threshold * second)
            candidates.emplace_back(static_cast<int>(i), best, static_cast<float>(first));
    }
    for (const auto& m : candidates)
        if (!params.match_cross_check || reverse_best[m.idxB] == m.idxA) matches.push_back(m);
}

double reproject_error(const Homography& H, const Keypoint& ptA, const Keypoint& ptB) {
    if (!finite_point(ptA) || !finite_point(ptB)) return kInf;
    const double z = H.h[6]*ptB.x + H.h[7]*ptB.y + H.h[8];
    const double scale = std::abs(H.h[6]*ptB.x) + std::abs(H.h[7]*ptB.y) + std::abs(H.h[8]);
    // Loại bỏ các điểm chiếu ra vô cực thay vì kẹp mẫu số.
    if (!std::isfinite(z) || std::abs(z) <= 1e-12 * scale || scale == 0.0) return kInf;
    const double x = (H.h[0]*ptB.x + H.h[1]*ptB.y + H.h[2]) / z;
    const double y = (H.h[3]*ptB.x + H.h[4]*ptB.y + H.h[5]) / z;
    const double error = std::hypot(x - ptA.x, y - ptA.y);
    return std::isfinite(error) ? error : kInf;
}

bool dlt_4pt(const Keypoint ptsA[4], const Keypoint ptsB[4], Homography& H) {
    H = Homography::identity();
    return fit_homography(std::vector<Keypoint>(ptsA, ptsA + 4),
                          std::vector<Keypoint>(ptsB, ptsB + 4), H);
}

bool fit_homography_inliers(const std::vector<Keypoint>& ptsA,
                            const std::vector<Keypoint>& ptsB,
                            Homography& H) {
    H = Homography::identity();
    return fit_homography(ptsA, ptsB, H);
}

bool estimate_homography_ransac(const std::vector<Keypoint>& kptsA,
                                const std::vector<Keypoint>& kptsB,
                                const std::vector<Match>& matches,
                                Homography& best_H, std::vector<int>& inlier_indices,
                                const Params& params) {
    best_H = Homography::identity(); inlier_indices.clear();
    if (matches.size() < 4 || params.ransac_iterations <= 0
        || !std::isfinite(params.ransac_inlier_thresh) || params.ransac_inlier_thresh <= 0.0
        || !std::isfinite(params.ransac_confidence) || params.ransac_confidence <= 0.0
        || params.ransac_confidence >= 1.0) return false;
    for (const auto& m : matches)
        if (m.idxA < 0 || m.idxB < 0 || static_cast<size_t>(m.idxA) >= kptsA.size()
            || static_cast<size_t>(m.idxB) >= kptsB.size()
            || !finite_point(kptsA[m.idxA]) || !finite_point(kptsB[m.idxB])) return false;
    auto score = [&](const Homography& h, std::vector<int>& inliers) {
        inliers.clear(); double error = 0.0;
        for (size_t i = 0; i < matches.size(); ++i) {
            const auto& m = matches[i];
            const double e = reproject_error(h, kptsA[m.idxA], kptsB[m.idxB]);
            if (e < params.ransac_inlier_thresh) {
                inliers.push_back(static_cast<int>(i)); error += e*e;
            }
        }
        return error;
    };
    std::mt19937 rng(0x54524943u); // Khởi tạo seed cố định để kết quả CPU tái lập được
    std::uniform_int_distribution<size_t> pick(0, matches.size() - 1);
    int limit = params.ransac_iterations;
    double best_error = kInf;
    std::vector<int> candidate_inliers;
    for (int iteration = 0; iteration < limit; ++iteration) {
        std::array<size_t, 4> sample{};
        for (int j = 0; j < 4; ++j) {
            bool duplicate;
            do {
                sample[j] = pick(rng); duplicate = false;
                for (int k = 0; k < j; ++k) if (sample[k] == sample[j]) duplicate = true;
            } while (duplicate);
        }
        Keypoint a[4], b[4];
        for (int j = 0; j < 4; ++j) {
            a[j] = kptsA[matches[sample[j]].idxA]; b[j] = kptsB[matches[sample[j]].idxB];
        }
        Homography candidate;
        if (!dlt_4pt(a, b, candidate)) continue;
        const double error = score(candidate, candidate_inliers);
        if (candidate_inliers.size() < 4) continue;
        if (candidate_inliers.size() > inlier_indices.size()
            || (candidate_inliers.size() == inlier_indices.size() && error < best_error)) {
            best_H = candidate; best_error = error; inlier_indices = candidate_inliers;
            const double ratio = static_cast<double>(inlier_indices.size()) / matches.size();
            const double miss = 1.0 - std::pow(ratio, 4);
            if (miss <= 0.0) limit = iteration + 1;
            else {
                const double needed = std::ceil(std::log1p(-params.ransac_confidence) / std::log(miss));
                if (std::isfinite(needed) && needed < limit)
                    limit = std::max(iteration + 1, static_cast<int>(needed));
            }
        }
    }
    if (inlier_indices.size() < 4) return false;
    // Tinh chỉnh lại trên toàn bộ tập inlier; chỉ nhận nếu tăng inlier hoặc giảm sai số tái chiếu.
    for (int pass = 0; pass < 5; ++pass) {
        std::vector<Keypoint> a, b;
        for (int i : inlier_indices) {
            a.push_back(kptsA[matches[i].idxA]); b.push_back(kptsB[matches[i].idxB]);
        }
        Homography refined;
        if (!fit_homography(a, b, refined)) break;
        const double error = score(refined, candidate_inliers);
        if (candidate_inliers.size() < inlier_indices.size()
            || (candidate_inliers.size() == inlier_indices.size() && error >= best_error)) break;
        best_H = refined; inlier_indices = candidate_inliers; best_error = error;
    }
    return true;
}
} // namespace tricore
