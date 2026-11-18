// File: v1_pipeline.cu
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide, Thrust Library
// Mục đích: Cài đặt hàm điều phối run_v1 cho phiên bản CUDA cơ bản (Global Memory)

#include "versions.h"
#include "v0_stages.h"
#include "cuda_utils.cuh"
#include "gpu_timer.cuh"
#include "verify_dump.h"
#include "cuda_kernels.cuh"

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>

#if TRICORE_CUDA_AVAILABLE
#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#endif

namespace tricore {

bool run_v1(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times) {
#if !TRICORE_CUDA_AVAILABLE
    std::cerr << "[Error] CUDA SDK is not available to run V1.\n";
    return false;
#else
    out = Image{};
    times = StageTimes{};
    times.gpu_name = get_current_gpu_name();

    if (A.empty() || B.empty()) {
        std::cerr << "[Error] Input image A or B is empty.\n";
        return false;
    }

    int dev_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        std::cerr << "[Error] No CUDA-capable device detected (code=" << dev_err << ").\n";
        return false;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto total_start = std::chrono::high_resolution_clock::now();

    StageTimer timer;

    GaussWeights5 gw = compute_gauss_weights(params.blur_sigma);
    int2* d_pattern = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pattern, 512 * sizeof(int2)));
    auto h_pattern = generate_brief_pattern(params.patch_size);
    CUDA_CHECK(cudaMemcpy(d_pattern, h_pattern.data(), 512 * sizeof(int2), cudaMemcpyHostToDevice));

    size_t sizeA = static_cast<size_t>(A.width) * A.height;
    size_t sizeB = static_cast<size_t>(B.width) * B.height;
    size_t max_pixels = std::max(sizeA, sizeB);

    uint8_t *d_imgA = nullptr, *d_imgB = nullptr;
    uint8_t *d_grayA = nullptr, *d_grayB = nullptr;
    uint8_t *d_blurA = nullptr, *d_blurB = nullptr;
    float *d_temp_float = nullptr;
    float *d_sxx = nullptr, *d_syy = nullptr, *d_sxy = nullptr;
    float *d_response = nullptr;

    CUDA_CHECK(cudaMalloc(&d_imgA, sizeA * 3));
    CUDA_CHECK(cudaMalloc(&d_imgB, sizeB * 3));
    CUDA_CHECK(cudaMalloc(&d_grayA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_grayB, sizeB));
    CUDA_CHECK(cudaMalloc(&d_blurA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_blurB, sizeB));

    CUDA_CHECK(cudaMalloc(&d_temp_float, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxx, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_syy, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxy, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_response, max_pixels * sizeof(float)));

    // H2D: input images
    timer.begin(0);
    CUDA_CHECK(cudaMemcpy(d_imgA, A.data.data(), sizeA * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_imgB, B.data.data(), sizeB * 3, cudaMemcpyHostToDevice));
    timer.end(0);
    times.h2d_ms = timer.elapsed_ms(0);

    // Stage 1: Grayscale + Gaussian blur
    timer.begin(1);
    dim3 block(16, 16);
    dim3 gridA((A.width + 15) / 16, (A.height + 15) / 16);
    dim3 gridB((B.width + 15) / 16, (B.height + 15) / 16);

    to_gray_kernel<<<gridA, block>>>(d_imgA, d_grayA, A.width, A.height, 3);
    to_gray_kernel<<<gridB, block>>>(d_imgB, d_grayB, B.width, B.height, 3);

    gaussian_blur_horiz_kernel<<<gridA, block>>>(d_grayA, d_temp_float, A.width, A.height, gw);
    gaussian_blur_vert_kernel<<<gridA, block>>>(d_temp_float, d_blurA, A.width, A.height, gw);

    gaussian_blur_horiz_kernel<<<gridB, block>>>(d_grayB, d_temp_float, B.width, B.height, gw);
    gaussian_blur_vert_kernel<<<gridB, block>>>(d_temp_float, d_blurB, B.width, B.height, gw);
    timer.end(1);
    times.stage1_gray_blur_ms = timer.elapsed_ms(1);

    // Stage 2: Harris + NMS + Top-K
    timer.begin(2);
    int max_cands = std::min(static_cast<int>(max_pixels), 200000);
    uint64_t *d_keys = nullptr;
    Keypoint *d_cands = nullptr;
    int *d_cand_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keys, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, max_cands * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(int)));

    Keypoint *d_kptsA = nullptr, *d_kptsB = nullptr;
    int numA = 0, numB = 0;

    auto extract_keypoints = [&](uint8_t* d_blur, int w, int h, dim3 grid, Keypoint** out_d_kpts, int& out_count) {
        out_count = 0;
        sobel_tensor_kernel<<<grid, block>>>(d_blur, d_sxx, d_syy, d_sxy, w, h);

        smooth_tensor_horiz<<<grid, block>>>(d_sxx, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxx, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_syy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_syy, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_sxy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxy, w, h);

        harris_response_kernel<<<grid, block>>>(d_sxx, d_syy, d_sxy, d_response, w, h, params.harris_k);

        thrust::device_ptr<float> dev_resp(d_response);
        float r_max = thrust::reduce(thrust::device, dev_resp, dev_resp + (static_cast<size_t>(w) * h), 0.0f, thrust::maximum<float>());

        if (r_max <= 0.0f) {
            CUDA_CHECK(cudaMalloc(out_d_kpts, sizeof(Keypoint)));
            return;
        }

        float threshold = std::max(params.corner_threshold, r_max * params.corner_threshold);
        CUDA_CHECK(cudaMemset(d_cand_count, 0, sizeof(int)));

        nms_and_compact_kernel<<<grid, block>>>(d_response, d_keys, d_cands, d_cand_count, w, h, threshold, max_cands);

        int count = 0;
        CUDA_CHECK(cudaMemcpy(&count, d_cand_count, sizeof(int), cudaMemcpyDeviceToHost));
        count = std::min(count, max_cands);

        if (count > 0) {
            thrust::device_ptr<uint64_t> dev_keys(d_keys);
            thrust::device_ptr<Keypoint> dev_cands(d_cands);
            thrust::sort_by_key(thrust::device, dev_keys, dev_keys + count, dev_cands, thrust::greater<uint64_t>());

            int keep = std::min(count, params.max_keypoints);
            out_count = keep;
            CUDA_CHECK(cudaMalloc(out_d_kpts, keep * sizeof(Keypoint)));
            CUDA_CHECK(cudaMemcpy(*out_d_kpts, d_cands, keep * sizeof(Keypoint), cudaMemcpyDeviceToDevice));
        } else {
            CUDA_CHECK(cudaMalloc(out_d_kpts, sizeof(Keypoint)));
        }
    };

    extract_keypoints(d_blurA, A.width, A.height, gridA, &d_kptsA, numA);
    extract_keypoints(d_blurB, B.width, B.height, gridB, &d_kptsB, numB);
    timer.end(2);
    times.stage2_keypoint_ms = timer.elapsed_ms(2);

    // Stage 3: BRIEF descriptors
    timer.begin(3);
    Descriptor *d_descA = nullptr, *d_descB = nullptr;
    CUDA_CHECK(cudaMalloc(&d_descA, std::max(1, numA) * sizeof(Descriptor)));
    CUDA_CHECK(cudaMalloc(&d_descB, std::max(1, numB) * sizeof(Descriptor)));

    if (numA > 0) {
        int blk = 256;
        int grd = (numA + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurA, d_kptsA, d_descA, numA, A.width, A.height, d_pattern);
    }
    if (numB > 0) {
        int blk = 256;
        int grd = (numB + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurB, d_kptsB, d_descB, numB, B.width, B.height, d_pattern);
    }
    timer.end(3);
    times.stage3_descriptor_ms = timer.elapsed_ms(3);

    // Stage 4: Hamming matching & cross-check
    timer.begin(4);
    Match *d_matches_out = nullptr;
    int match_count = 0;
    CUDA_CHECK(cudaMalloc(&d_matches_out, std::max(1, numA) * sizeof(Match)));
    if (numA > 0 && numB >= 2) {
        int *d_best_idx = nullptr, *d_best_dist = nullptr;
        int *d_rev_best = nullptr, *d_match_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_best_idx, numA * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_best_dist, numA * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rev_best, numB * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_match_count, 0, sizeof(int)));

        int blkA = 256;
        int grdA = (numA + blkA - 1) / blkA;
        match_hamming_kernel<<<grdA, blkA>>>(d_descA, numA, d_descB, numB,
                                             d_best_idx, d_best_dist, params.match_ratio_threshold);

        int blkB = 256;
        int grdB = (numB + blkB - 1) / blkB;
        match_reverse_best_kernel<<<grdB, blkB>>>(d_descB, numB, d_descA, numA, d_rev_best);

        filter_crosscheck_kernel<<<grdA, blkA>>>(d_best_idx, d_best_dist, d_rev_best,
                                                 numA, params.match_cross_check,
                                                 d_matches_out, d_match_count);

        CUDA_CHECK(cudaMemcpy(&match_count, d_match_count, sizeof(int), cudaMemcpyDeviceToHost));
        if (match_count > 1) {
            thrust::device_ptr<Match> dev_m(d_matches_out);
            thrust::sort(thrust::device, dev_m, dev_m + match_count, MatchIdxALess());
        }

        CUDA_CHECK(cudaFree(d_best_idx));
        CUDA_CHECK(cudaFree(d_best_dist));
        CUDA_CHECK(cudaFree(d_rev_best));
        CUDA_CHECK(cudaFree(d_match_count));
    }
    timer.end(4);
    times.stage4_matching_ms = timer.elapsed_ms(4);

    // Stage 5: RANSAC homography
    timer.begin(5);
    Homography H;
    std::vector<int> inliers;
    bool ransac_ok = run_gpu_stage5_ransac_device(d_kptsA, d_kptsB, d_matches_out, match_count,
                                                  H, params.dump_dir.empty() ? nullptr : &inliers, params);
    timer.end(5);
    times.stage5_homography_ms = timer.elapsed_ms(5);

    auto cleanup_all = [&]() {
        cudaFree(d_imgA); cudaFree(d_imgB); cudaFree(d_grayA); cudaFree(d_grayB);
        cudaFree(d_blurA); cudaFree(d_blurB); cudaFree(d_temp_float);
        cudaFree(d_sxx); cudaFree(d_syy); cudaFree(d_sxy); cudaFree(d_response);
        cudaFree(d_keys); cudaFree(d_cands); cudaFree(d_cand_count);
        cudaFree(d_kptsA); cudaFree(d_kptsB); cudaFree(d_descA); cudaFree(d_descB);
        cudaFree(d_matches_out); cudaFree(d_pattern);
    };

    if (!ransac_ok) {
        std::cerr << "[Error] V1 RANSAC failed; no panorama produced.\n";
        cleanup_all();
        return false;
    }

    // Stage 6: Warp & blend
    timer.begin(6);
    Homography H_norm = H;
    double scale = 0.0;
    for (double v : H_norm.h) scale = std::max(scale, std::abs(v));
    if (scale > 0.0) {
        double div = (std::abs(H_norm.h[8]) > 1e-12 * scale) ? H_norm.h[8] : scale;
        for (double& v : H_norm.h) v /= div;
    }

    const double corners[4][2] = {
        {0.0, 0.0}, {static_cast<double>(B.width - 1), 0.0},
        {0.0, static_cast<double>(B.height - 1)},
        {static_cast<double>(B.width - 1), static_cast<double>(B.height - 1)}
    };

    double min_x = 0.0, min_y = 0.0;
    double max_x = static_cast<double>(A.width - 1);
    double max_y = static_cast<double>(A.height - 1);

    const double focal = (params.focal_px == 0.0) ? static_cast<double>(A.width) : params.focal_px;
    const double cx = (A.width - 1) * 0.5;
    const double cy = (A.height - 1) * 0.5;
    if (params.cylindrical && (!std::isfinite(focal) || focal <= 0.0)) {
        std::cerr << "[Error] V1: Invalid focal length for cylindrical projection.\n";
        cleanup_all();
        return false;
    }

    bool valid = true;
    double previous_w = 0.0;
    for (const auto& c : corners) {
        double px = 0.0, py = 0.0;
        double w = H_norm.h[6] * c[0] + H_norm.h[7] * c[1] + H_norm.h[8];
        if (previous_w != 0.0 && std::signbit(w) != std::signbit(previous_w)) valid = false;
        previous_w = w;
        if (!H_norm.project_checked(c[0], c[1], px, py)) { valid = false; break; }
        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }

    double canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
    double canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
    const double max_canvas_px = std::min(100000000.0, 8.0 * static_cast<double>(A.width + B.width) * static_cast<double>(std::max(A.height, B.height)));

    Homography H_inv;
    if (!valid || !H_norm.inverse(H_inv) || !std::isfinite(canvas_w_d * canvas_h_d)
        || canvas_w_d <= 0 || canvas_h_d <= 0 || canvas_w_d * canvas_h_d > max_canvas_px) {
        std::cerr << "[Error] V1: Invalid homography or excessive canvas.\n";
        cleanup_all();
        return false;
    }

    if (params.cylindrical) {
        double nearest_x = std::max(min_x, std::min(cx, max_x));
        double scale_max = 1.0 / std::hypot(1.0, (nearest_x - cx) / focal);
        double scale_min = std::min(1.0 / std::hypot(1.0, (min_x - cx) / focal),
                                    1.0 / std::hypot(1.0, (max_x - cx) / focal));
        double ys[4] = {(min_y - cy) * scale_min, (min_y - cy) * scale_max,
                        (max_y - cy) * scale_min, (max_y - cy) * scale_max};
        min_x = cx + focal * std::atan((min_x - cx) / focal);
        max_x = cx + focal * std::atan((max_x - cx) / focal);
        min_y = cy + *std::min_element(ys, ys + 4);
        max_y = cy + *std::max_element(ys, ys + 4);
        canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
        canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
        if (!std::isfinite(canvas_w_d * canvas_h_d) || canvas_w_d <= 0 || canvas_h_d <= 0
            || canvas_w_d * canvas_h_d > max_canvas_px) {
            std::cerr << "[Error] V1: Excessive cylindrical canvas.\n";
            cleanup_all();
            return false;
        }
    }

    int canvas_w = static_cast<int>(canvas_w_d);
    int canvas_h = static_cast<int>(canvas_h_d);
    long long origin_x = static_cast<long long>(std::floor(min_x));
    long long origin_y = static_cast<long long>(std::floor(min_y));

    double *d_H_inv = nullptr;
    uint8_t *d_canvas = nullptr;
    size_t canvas_bytes = static_cast<size_t>(canvas_w) * canvas_h * 3;
    CUDA_CHECK(cudaMalloc(&d_H_inv, 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_canvas, canvas_bytes));
    CUDA_CHECK(cudaMemcpy(d_H_inv, H_inv.h, 9 * sizeof(double), cudaMemcpyHostToDevice));

    dim3 gridCanvas((canvas_w + 15) / 16, (canvas_h + 15) / 16);
    warp_and_blend_kernel<<<gridCanvas, block>>>(d_imgA, A.width, A.height,
                                                 d_imgB, B.width, B.height,
                                                 d_canvas, canvas_w, canvas_h,
                                                 origin_x, origin_y, d_H_inv, params.blend_mode,
                                                 params.cylindrical, focal, cx, cy);
    timer.end(6);
    times.stage6_warp_blend_ms = timer.elapsed_ms(6);

    // D2H: output panorama
    timer.begin(7);
    out.allocate(canvas_w, canvas_h, 3);
    CUDA_CHECK(cudaMemcpy(out.data.data(), d_canvas, canvas_bytes, cudaMemcpyDeviceToHost));
    timer.end(7);
    times.d2h_ms = timer.elapsed_ms(7);
    times.transfer_ms = times.h2d_ms + times.d2h_ms;

    CUDA_CHECK(cudaDeviceSynchronize());
    times.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - total_start).count();

    times.kernel_total_ms = times.stage1_gray_blur_ms + times.stage2_keypoint_ms +
                            times.stage3_descriptor_ms + times.stage4_matching_ms +
                            times.stage5_homography_ms + times.stage6_warp_blend_ms;

    if (!params.dump_dir.empty()) {
        Image grayA(A.width, A.height, 1), grayB(B.width, B.height, 1);
        Image blurA(A.width, A.height, 1), blurB(B.width, B.height, 1);
        std::vector<Keypoint> kptsA(numA), kptsB(numB);
        std::vector<Descriptor> descA(numA), descB(numB);
        std::vector<Match> matches(match_count);
        CUDA_CHECK(cudaMemcpy(grayA.data.data(), d_grayA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(grayB.data.data(), d_grayB, sizeB, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurA.data.data(), d_blurA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurB.data.data(), d_blurB, sizeB, cudaMemcpyDeviceToHost));
        if (numA > 0) {
            CUDA_CHECK(cudaMemcpy(kptsA.data(), d_kptsA, numA * sizeof(Keypoint), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(descA.data(), d_descA, numA * sizeof(Descriptor), cudaMemcpyDeviceToHost));
        }
        if (numB > 0) {
            CUDA_CHECK(cudaMemcpy(kptsB.data(), d_kptsB, numB * sizeof(Keypoint), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(descB.data(), d_descB, numB * sizeof(Descriptor), cudaMemcpyDeviceToHost));
        }
        if (match_count > 0) {
            CUDA_CHECK(cudaMemcpy(matches.data(), d_matches_out, match_count * sizeof(Match), cudaMemcpyDeviceToHost));
        }
        dump_pipeline_artifacts(params.dump_dir, "V1", grayA, grayB, blurA, blurB,
                                kptsA, kptsB, descA, descB, matches, H, inliers, out);
    }

    cleanup_all();
    CUDA_CHECK(cudaFree(d_H_inv)); CUDA_CHECK(cudaFree(d_canvas));

    return true;
#endif
}

} // namespace tricore
