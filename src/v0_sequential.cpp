// File: v0_sequential.cpp
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: Orchestration of the 6 sequential pipeline stages with per-stage timing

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

    // Reset timing structure
    times = StageTimes{};
    times.transfer_ms = 0.0; // V0 runs entirely on CPU: zero transfer overhead

    // Intermediate stage buffers (per-image to enable concurrent streaming in CUDA V1/V2)
    Image grayA, grayB;
    Image blurA, blurB;
    std::vector<Keypoint> kptsA, kptsB;
    std::vector<Descriptor> descA, descB;
    std::vector<Match> matches;
    Homography H;
    std::vector<int> inliers;

    // ========================================================================
    // Stage 1: Grayscale Conversion + Separable Gaussian Blur
    // ========================================================================
    auto t1_start = Clock::now();
    to_gray(A, grayA);
    gaussian_blur(grayA, blurA, params.blur_sigma, params.blur_radius);

    to_gray(B, grayB);
    gaussian_blur(grayB, blurB, params.blur_sigma, params.blur_radius);
    auto t1_end = Clock::now();
    times.stage1_gray_blur_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

    // ========================================================================
    // Stage 2: Keypoint Detection (Harris / FAST + NMS + Top-K)
    // ========================================================================
    auto t2_start = Clock::now();
    detect_keypoints(blurA, kptsA, params);
    detect_keypoints(blurB, kptsB, params);
    auto t2_end = Clock::now();
    times.stage2_keypoint_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

    // ========================================================================
    // Stage 3: Feature Descriptor Computation (BRIEF / ORB 256-bit)
    // ========================================================================
    auto t3_start = Clock::now();
    compute_descriptors(blurA, kptsA, descA, params);
    compute_descriptors(blurB, kptsB, descB, params);
    auto t3_end = Clock::now();
    times.stage3_descriptor_ms = std::chrono::duration<double, std::milli>(t3_end - t3_start).count();

    // ========================================================================
    // Stage 4: Feature Matching (Hamming Distance + Lowe Ratio Test)
    // ========================================================================
    auto t4_start = Clock::now();
    match_descriptors(descA, descB, matches, params);
    auto t4_end = Clock::now();
    times.stage4_matching_ms = std::chrono::duration<double, std::milli>(t4_end - t4_start).count();

    // ========================================================================
    // Stage 5: Homography Estimation (RANSAC with 4-Point DLT)
    // ========================================================================
    auto t5_start = Clock::now();
    bool ransac_ok = estimate_homography_ransac(kptsA, kptsB, matches, H, inliers, params);
    auto t5_end = Clock::now();
    times.stage5_homography_ms = std::chrono::duration<double, std::milli>(t5_end - t5_start).count();

    if (!ransac_ok) {
        std::cerr << "[Warning] RANSAC homography estimation did not find sufficient inliers; using identity.\n";
        H = Homography::identity();
    }

    // ========================================================================
    // Stage 6: Canvas Inverse Warping & Feathering Blend
    // ========================================================================
    auto t6_start = Clock::now();
    warp_and_blend(A, B, H, out, params);
    auto t6_end = Clock::now();
    times.stage6_warp_blend_ms = std::chrono::duration<double, std::milli>(t6_end - t6_start).count();

    // Total processing time is the sum of computational stages
    times.total_ms = times.stage1_gray_blur_ms +
                     times.stage2_keypoint_ms  +
                     times.stage3_descriptor_ms +
                     times.stage4_matching_ms  +
                     times.stage5_homography_ms +
                     times.stage6_warp_blend_ms;

    return true;
}

// Stubs for future CUDA milestones (Final Project)
bool run_v1(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Group 17 Final Project - Basic CUDA implementation
    return false;
}

bool run_v2(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Group 17 Final Project - Shared memory & memory coalescing
    return false;
}

bool run_v3(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    // TODO: Group 17 Final Project - Streams, concurrent kernels, Tensor/Warp intrinsics
    return false;
}

} // namespace tricore
