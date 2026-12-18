// Tác giả: Nguyễn Kim Quốc - TriCore. Kiểm thử hồi quy hỗ trợ bởi AI.
// Ground truth được xây dựng độc lập, không lấy từ bộ giải.
#include "v0_stages.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <random>
using namespace tricore;

static Descriptor bits(uint64_t value) {
    Descriptor d; d.words[0] = value; return d;
}

static void matching_tests() {
    Params p;
    std::vector<Match> m{{9,9,9}};
    Descriptor zero, ones;
    for (auto& w : ones.words) w = ~uint64_t{0};
    assert(hamming_distance(zero, ones) == 256);
    match_descriptors({zero, ones}, {ones, zero}, m, p);
    assert(m.size() == 2 && m[0].idxB == 1 && m[1].idxB == 0 && m[0].distance == 0);
    match_descriptors({}, {zero, ones}, m, p); assert(m.empty());
    match_descriptors({zero}, {zero}, m, p); assert(m.empty());
    match_descriptors({zero}, {zero, zero}, m, p); assert(m.empty());
    // Giá trị biên: 3/4 == 0.75 phải bị loại (bất đẳng thức nghiêm ngặt của Lowe).
    match_descriptors({zero}, {bits(7), bits(15)}, m, p); assert(m.empty());
    match_descriptors({zero}, {bits(3), bits(15)}, m, p);
    assert(m.size() == 1 && m[0].distance == 2);
    // Cả hai điểm ở A đều ưu tiên B[0], nhưng B[0] ưu tiên A[0].
    match_descriptors({zero, bits(1)}, {zero, ones}, m, p);
    assert(m.size() == 1 && m[0].idxA == 0);
    p.match_cross_check = false;
    match_descriptors({zero, bits(1)}, {zero, ones}, m, p); assert(m.size() == 2);
    p.match_ratio_threshold = std::numeric_limits<float>::quiet_NaN();
    match_descriptors({zero}, {zero, ones}, m, p); assert(m.empty());
    std::cout << "PASS matching: Hamming, ordering, ratio boundary, cross-check, empty/ties\n";
}

static Homography truth() {
    Homography h;
    const double values[9] = {1.04, 0.025, 35, -0.015, 0.98, -12, 0.00012, -0.00008, 1};
    std::copy(values, values + 9, h.h); return h;
}

static Keypoint project(const Homography& h, const Keypoint& p) {
    double x, y; h.apply(p.x, p.y, x, y);
    return Keypoint(static_cast<float>(x), static_cast<float>(y));
}

static void dlt_tests() {
    Homography h, gt = truth();
    Keypoint b[4] = {{0,0},{1000,0},{1000,700},{0,700}}, a[4];
    for (int i = 0; i < 4; ++i) a[i] = project(gt, b[i]);
    assert(dlt_4pt(a, b, h));
    // Kiểm tra trên các điểm kiểm chứng độc lập, không chỉ 4 điểm dùng để khớp.
    for (int y = 0; y <= 700; y += 70) for (int x = 0; x <= 1000; x += 100) {
        Keypoint p(static_cast<float>(x), static_cast<float>(y));
        assert(reproject_error(h, project(gt, p), p) < 0.001);
    }
    // Tọa độ lớn kiểm tra việc chuẩn hóa; Keypoint đầu vào lưu kiểu float.
    Homography translation; translation.h[2] = 80; translation.h[5] = -40;
    Keypoint large[4] = {{100000,200000},{101000,200000},{101000,201000},{100000,201000}};
    for (int i = 0; i < 4; ++i) a[i] = project(translation, large[i]);
    assert(dlt_4pt(a, large, h));
    assert(reproject_error(h, {100580,200460}, {100500,200500}) < 0.01);
    Keypoint line[4] = {{0,0},{1,1},{2,2},{3,3}};
    assert(!dlt_4pt(line, line, h));
    Keypoint duplicate[4] = {{0,0},{10,0},{10,10},{0,0}};
    assert(!dlt_4pt(duplicate, duplicate, h));
    a[0].x = std::numeric_limits<float>::infinity();
    assert(!dlt_4pt(a, b, h));
    // Ma trận homography có h[8] == 0 vẫn biểu diễn được; không gán cố định hệ số đó bằng 1.
    Homography zero_h22;
    const double zero_values[9] = {1,0,1, 0,1,2, 0.001,0.002,0};
    std::copy(zero_values, zero_values + 9, zero_h22.h);
    Keypoint positive[4] = {{100,100},{500,100},{500,400},{100,400}};
    for (int i = 0; i < 4; ++i) a[i] = project(zero_h22, positive[i]);
    assert(dlt_4pt(a, positive, h));
    assert(reproject_error(h, project(zero_h22, {250,200}), {250,200}) < 0.01);
    h = Homography::identity(); h.h[8] = 0;
    assert(std::isinf(reproject_error(h, {0,0}, {10,10})));
    std::cout << "PASS DLT: projective held-out grid, large coordinates, degeneracy, infinity\n";
}

static void ransac_tests() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> coord(0, 1000);
    std::normal_distribution<float> noise(0, 0.15f);
    const Homography gt = truth();
    std::vector<Keypoint> a, b;
    std::vector<Match> matches;
    // 60 inlier có nhiễu cộng 40 điểm không liên quan (outlier).
    for (int i = 0; i < 100; ++i) {
        b.emplace_back(coord(rng), coord(rng));
        Keypoint q = project(gt, b.back());
        if (i < 60) { q.x += noise(rng); q.y += noise(rng); }
        else q = Keypoint(coord(rng) + 2000, coord(rng) - 2000);
        a.push_back(q); matches.emplace_back(i, i, 0);
    }
    Params p; p.ransac_inlier_thresh = 1.0;
    Homography h, again;
    std::vector<int> inliers, repeated;
    assert(estimate_homography_ransac(a, b, matches, h, inliers, p));
    assert(inliers.size() == 60);
    for (int i : inliers) {
        assert(i < 60);
        assert(reproject_error(h, a[matches[i].idxA], b[matches[i].idxB]) < p.ransac_inlier_thresh);
    }
    double error = 0;
    for (int y = 0; y <= 1000; y += 100) for (int x = 0; x <= 1000; x += 100) {
        Keypoint q(static_cast<float>(x), static_cast<float>(y));
        error += reproject_error(h, project(gt, q), q);
    }
    assert(error / 121 < 0.3);
    assert(estimate_homography_ransac(a, b, matches, again, repeated, p));
    assert(inliers == repeated);
    for (int i = 0; i < 9; ++i) assert(h.h[i] == again.h[i]);
    matches[0].idxA = -1;
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p)); assert(inliers.empty());
    matches[0].idxA = 0; matches[0].idxB = 10000;
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p));
    matches.resize(3);
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p));
    a = {{0,0},{1,1},{2,2},{3,3}}; b = a;
    matches = {{0,0,0},{1,1,0},{2,2,0},{3,3,0}};
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p));
    p.ransac_iterations = 0;
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p));
    p.ransac_iterations = 10; p.ransac_confidence = 1;
    assert(!estimate_homography_ransac(a, b, matches, h, inliers, p));
    std::cout << "PASS RANSAC: 60/100 noisy inliers, held-out mean error=" << error / 121
              << " px, reproducibility, invalid input\n";
}

int main() {
    matching_tests(); dlt_tests(); ransac_tests();
    std::cout << "ALL STAGE 4-5 TESTS PASSED\n";
}
