// File: v2_pipeline.cu
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide (Shared Memory Tiling & Coalescing)
// Mục đích: Phiên bản V2 tối ưu hóa bộ nhớ: Shared Memory Tiling + Halo cho lọc không gian (Gauss, Sobel)
//           và truy cập kết hợp (Coalesced Access)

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

#define CHECK_LAST_CUDA_ERROR(msg) do { \
    cudaError_t _err = cudaGetLastError(); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA KERNEL ERROR] %s at %s:%d: %s\n", \
                     msg, __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return false; \
    } \
} while (0)

#define CHECK_SYNC_CUDA_ERROR(msg) do { \
    cudaError_t _err = cudaDeviceSynchronize(); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA SYNC ERROR] %s at %s:%d: %s\n", \
                     msg, __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return false; \
    } \
} while (0)

namespace tricore {

bool run_v2(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times) {
#if !TRICORE_CUDA_AVAILABLE
    std::cerr << "[Error] CUDA SDK is not available to run V2.\n";
    return false;
#else
    out = Image{};
    times = StageTimes{};
    times.gpu_name = get_current_gpu_name();

    if (A.empty() || B.empty()) {
        std::cerr << "[Error V2] Input image A or B is empty.\n";
        return false;
    }

    int dev_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        std::cerr << "[Error V2] No CUDA-capable device detected (code=" << dev_err << ").\n";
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

    // H2D
    timer.begin(0);
    CUDA_CHECK(cudaMemcpy(d_imgA, A.data.data(), sizeA * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_imgB, B.data.data(), sizeB * 3, cudaMemcpyHostToDevice));
    timer.end(0);
    times.h2d_ms = timer.elapsed_ms(0);

    // Stage 1 (Tiled Shared Memory Gauss)
    timer.begin(1);
    dim3 block(16, 16);
    dim3 gridA((A.width + 15) / 16, (A.height + 15) / 16);
    dim3 gridB((B.width + 15) / 16, (B.height + 15) / 16);

    to_gray_kernel<<<gridA, block>>>(d_imgA, d_grayA, A.width, A.height, 3);
    to_gray_kernel<<<gridB, block>>>(d_imgB, d_grayB, B.width, B.height, 3);
    CHECK_LAST_CUDA_ERROR("to_gray_kernel");

    gaussian_blur_tiled_horiz_kernel<<<gridA, block>>>(d_grayA, d_temp_float, A.width, A.height, gw);
    gaussian_blur_tiled_vert_kernel<<<gridA, block>>>(d_temp_float, d_blurA, A.width, A.height, gw);
    CHECK_LAST_CUDA_ERROR("gaussian_blur_tiled_A");

    gaussian_blur_tiled_horiz_kernel<<<gridB, block>>>(d_grayB, d_temp_float, B.width, B.height, gw);
    gaussian_blur_tiled_vert_kernel<<<gridB, block>>>(d_temp_float, d_blurB, B.width, B.height, gw);
    CHECK_LAST_CUDA_ERROR("gaussian_blur_tiled_B");
    CHECK_SYNC_CUDA_ERROR("Stage 1 Sync");
    timer.end(1);
    times.stage1_gray_blur_ms = timer.elapsed_ms(1);

    // Stage 2 (Tiled Sobel)
    timer.begin(2);
    int max_cands = 50000;
    uint64_t *d_keys = nullptr;
    Keypoint *d_cands = nullptr;
    int *d_cand_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keys, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, max_cands * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(int)));

    auto extract_keypoints_v2 = [&](uint8_t* d_blur, int w, int h, dim3 grid, std::vector<Keypoint>& out_kpts) -> bool {
        sobel_tensor_tiled_kernel<<<grid, block>>>(d_blur, d_sxx, d_syy, d_sxy, w, h);
        CHECK_LAST_CUDA_ERROR("sobel_tensor_tiled_kernel");

        smooth_tensor_horiz<<<grid, block>>>(d_sxx, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxx, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_syy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_syy, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_sxy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxy, w, h);
        CHECK_LAST_CUDA_ERROR("smooth_tensor");

        harris_response_kernel<<<grid, block>>>(d_sxx, d_syy, d_sxy, d_response, w, h, params.harris_k);
        CHECK_LAST_CUDA_ERROR("harris_response_kernel");

        thrust::device_ptr<float> dev_resp(d_response);
        float r_max = thrust::reduce(thrust::device, dev_resp, dev_resp + (w * h), 0.0f, thrust::maximum<float>());

        if (r_max <= 0.0f) {
            std::fprintf(stderr, "[Warn V2] Maximum Harris response <= 0.0 for %dx%d\n", w, h);
            out_kpts.clear();
            return false;
        }

        float threshold = std::max(params.corner_threshold, r_max * params.corner_threshold);
        CUDA_CHECK(cudaMemset(d_cand_count, 0, sizeof(int)));

        nms_and_compact_kernel<<<grid, block>>>(d_response, d_keys, d_cands, d_cand_count, w, h, threshold, max_cands);
        CHECK_LAST_CUDA_ERROR("nms_and_compact_kernel");

        int count = 0;
        CUDA_CHECK(cudaMemcpy(&count, d_cand_count, sizeof(int), cudaMemcpyDeviceToHost));
        count = std::min(count, max_cands);

        if (count > 0) {
            thrust::device_ptr<uint64_t> dev_keys(d_keys);
            thrust::device_ptr<Keypoint> dev_cands(d_cands);
            thrust::sort_by_key(thrust::device, dev_keys, dev_keys + count, dev_cands, thrust::greater<uint64_t>());
            int keep = std::min(count, params.max_keypoints);
            out_kpts.resize(keep);
            CUDA_CHECK(cudaMemcpy(out_kpts.data(), d_cands, keep * sizeof(Keypoint), cudaMemcpyDeviceToHost));
        } else {
            out_kpts.clear();
            return false;
        }
        return true;
    };

    std::vector<Keypoint> kptsA, kptsB;
    if (!extract_keypoints_v2(d_blurA, A.width, A.height, gridA, kptsA)) {
        std::fprintf(stderr, "[Error V2 Stage 2] Failed to extract keypoints from Image A\n");
        return false;
    }
    if (!extract_keypoints_v2(d_blurB, B.width, B.height, gridB, kptsB)) {
        std::fprintf(stderr, "[Error V2 Stage 2] Failed to extract keypoints from Image B\n");
        return false;
    }
    CHECK_SYNC_CUDA_ERROR("Stage 2 Sync");
    timer.end(2);
    times.stage2_keypoint_ms = timer.elapsed_ms(2);

    if (kptsA.empty() || kptsB.empty()) {
        std::fprintf(stderr, "[Error V2 Stage 2] Keypoints missing: kptsA=%zu, kptsB=%zu\n",
                     kptsA.size(), kptsB.size());
        return false;
    }

    // Stage 3
    timer.begin(3);
    Keypoint *d_kptsA = nullptr, *d_kptsB = nullptr;
    Descriptor *d_descA = nullptr, *d_descB = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kptsA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_kptsB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_descA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Descriptor)));
    CUDA_CHECK(cudaMalloc(&d_descB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Descriptor)));

    if (!kptsA.empty()) {
        CUDA_CHECK(cudaMemcpy(d_kptsA, kptsA.data(), kptsA.size() * sizeof(Keypoint), cudaMemcpyHostToDevice));
        int blk = 256;
        int grd = (static_cast<int>(kptsA.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurA, d_kptsA, d_descA, static_cast<int>(kptsA.size()), A.width, A.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("brief_descriptor_A");
    }
    if (!kptsB.empty()) {
        CUDA_CHECK(cudaMemcpy(d_kptsB, kptsB.data(), kptsB.size() * sizeof(Keypoint), cudaMemcpyHostToDevice));
        int blk = 256;
        int grd = (static_cast<int>(kptsB.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurB, d_kptsB, d_descB, static_cast<int>(kptsB.size()), B.width, B.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("brief_descriptor_B");
    }
    CHECK_SYNC_CUDA_ERROR("Stage 3 Sync");
    timer.end(3);
    times.stage3_descriptor_ms = timer.elapsed_ms(3);

    std::vector<Descriptor> descA(kptsA.size()), descB(kptsB.size());
    if (!kptsA.empty()) CUDA_CHECK(cudaMemcpy(descA.data(), d_descA, kptsA.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));
    if (!kptsB.empty()) CUDA_CHECK(cudaMemcpy(descB.data(), d_descB, kptsB.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));

    // Stage 4
    timer.begin(4);
    std::vector<Match> matches;
    if (kptsA.size() > 0 && kptsB.size() >= 2) {
        int *d_best_idx = nullptr, *d_best_dist = nullptr, *d_rev_best = nullptr;
        CUDA_CHECK(cudaMalloc(&d_best_idx, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_best_dist, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rev_best, kptsB.size() * sizeof(int)));

        int blkA = 256;
        int grdA = (static_cast<int>(kptsA.size()) + blkA - 1) / blkA;
        match_hamming_kernel<<<grdA, blkA>>>(d_descA, static_cast<int>(kptsA.size()),
                                             d_descB, static_cast<int>(kptsB.size()),
                                             d_best_idx, d_best_dist, params.match_ratio_threshold);
        CHECK_LAST_CUDA_ERROR("match_hamming_kernel");

        int blkB = 256;
        int grdB = (static_cast<int>(kptsB.size()) + blkB - 1) / blkB;
        match_reverse_best_kernel<<<grdB, blkB>>>(d_descB, static_cast<int>(kptsB.size()),
                                                  d_descA, static_cast<int>(kptsA.size()),
                                                  d_rev_best);
        CHECK_LAST_CUDA_ERROR("match_reverse_best_kernel");
        CHECK_SYNC_CUDA_ERROR("Stage 4 Sync");

        std::vector<int> h_best_idx(kptsA.size()), h_best_dist(kptsA.size()), h_rev_best(kptsB.size());
        CUDA_CHECK(cudaMemcpy(h_best_idx.data(), d_best_idx, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_best_dist.data(), d_best_dist, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rev_best.data(), d_rev_best, kptsB.size() * sizeof(int), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < kptsA.size(); ++i) {
            int bj = h_best_idx[i];
            if (bj >= 0 && (!params.match_cross_check || h_rev_best[bj] == static_cast<int>(i))) {
                matches.emplace_back(static_cast<int>(i), bj, static_cast<float>(h_best_dist[i]));
            }
        }
        CUDA_CHECK(cudaFree(d_best_idx)); CUDA_CHECK(cudaFree(d_best_dist)); CUDA_CHECK(cudaFree(d_rev_best));
    }
    timer.end(4);
    times.stage4_matching_ms = timer.elapsed_ms(4);

    if (matches.size() < 4) {
        std::fprintf(stderr, "[Error V2 Stage 4] Matches insufficient: matches=%zu (kptsA=%zu, kptsB=%zu)\n",
                     matches.size(), kptsA.size(), kptsB.size());
        return false;
    }

    // Stage 5
    timer.begin(5);
    Homography H;
    std::vector<int> inliers;
    bool ransac_ok = estimate_homography_ransac(kptsA, kptsB, matches, H, inliers, params);
    timer.end(5);
    times.stage5_homography_ms = timer.elapsed_ms(5);

    if (!ransac_ok) {
        std::fprintf(stderr, "[Error V2 Stage 5] RANSAC failed to estimate homography: matches=%zu, inliers=%zu\n",
                     matches.size(), inliers.size());
        return false;
    }

    // Stage 6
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

    for (const auto& c : corners) {
        double px = 0.0, py = 0.0;
        H_norm.apply(c[0], c[1], px, py);
        min_x = std::min(min_x, px); max_x = std::max(max_x, px);
        min_y = std::min(min_y, py); max_y = std::max(max_y, py);
    }

    int canvas_w = static_cast<int>(std::ceil(max_x) - std::floor(min_x) + 1.0);
    int canvas_h = static_cast<int>(std::ceil(max_y) - std::floor(min_y) + 1.0);
    long long origin_x = static_cast<long long>(std::floor(min_x));
    long long origin_y = static_cast<long long>(std::floor(min_y));

    Homography H_inv;
    if (!H_norm.inverse(H_inv)) {
        std::fprintf(stderr, "[Error V2 Stage 6] Failed to invert H matrix!\n");
        return false;
    }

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
                                                 origin_x, origin_y, d_H_inv, params.blend_mode);
    CHECK_LAST_CUDA_ERROR("warp_and_blend_kernel");
    CHECK_SYNC_CUDA_ERROR("Stage 6 Sync");
    timer.end(6);
    times.stage6_warp_blend_ms = timer.elapsed_ms(6);

    // D2H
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
        CUDA_CHECK(cudaMemcpy(grayA.data.data(), d_grayA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(grayB.data.data(), d_grayB, sizeB, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurA.data.data(), d_blurA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurB.data.data(), d_blurB, sizeB, cudaMemcpyDeviceToHost));
        dump_pipeline_artifacts(params.dump_dir, "V2", grayA, grayB, blurA, blurB,
                                kptsA, kptsB, descA, descB, matches, H, inliers, out);
    }

    CUDA_CHECK(cudaFree(d_imgA)); CUDA_CHECK(cudaFree(d_imgB));
    CUDA_CHECK(cudaFree(d_grayA)); CUDA_CHECK(cudaFree(d_grayB));
    CUDA_CHECK(cudaFree(d_blurA)); CUDA_CHECK(cudaFree(d_blurB));
    CUDA_CHECK(cudaFree(d_temp_float)); CUDA_CHECK(cudaFree(d_sxx));
    CUDA_CHECK(cudaFree(d_syy)); CUDA_CHECK(cudaFree(d_sxy));
    CUDA_CHECK(cudaFree(d_response)); CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_cands)); CUDA_CHECK(cudaFree(d_cand_count));
    CUDA_CHECK(cudaFree(d_kptsA)); CUDA_CHECK(cudaFree(d_kptsB));
    CUDA_CHECK(cudaFree(d_descA)); CUDA_CHECK(cudaFree(d_descB));
    CUDA_CHECK(cudaFree(d_pattern));
    CUDA_CHECK(cudaFree(d_H_inv)); CUDA_CHECK(cudaFree(d_canvas));

    return true;
#endif
}

} // namespace tricore
