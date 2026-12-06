// File: v1_pipeline.cu
// Tác giả: Nhóm 17 - TriCore
// Tham khảo: NVIDIA CUDA C Programming Guide, Thrust Library
// Mục đích: Cài đặt hàm điều phối run_v1 cho phiên bản CUDA cơ bản (Global Memory) - toàn bộ 6 giai đoạn chạy trên GPU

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

#define CHECK_LAST_CUDA_ERROR_V1(msg) do { \
    cudaError_t _err = cudaGetLastError(); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA KERNEL ERROR] %s at %s:%d: %s\n", \
                     msg, __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return false; \
    } \
} while (0)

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
    uint8_t *d_imgA = nullptr, *d_imgB = nullptr;
    uint8_t *d_grayA = nullptr, *d_grayB = nullptr;
    uint8_t *d_blurA = nullptr, *d_blurB = nullptr;
    float *d_temp_float = nullptr;
    float *d_sxx = nullptr, *d_syy = nullptr, *d_sxy = nullptr;
    float *d_response = nullptr;

    size_t sizeA = static_cast<size_t>(A.width) * A.height;
    size_t sizeB = static_cast<size_t>(B.width) * B.height;
    size_t max_pixels = std::max(sizeA, sizeB);
    int max_cands = compute_max_nms_candidates(max_pixels);

    uint64_t *d_keys = nullptr;
    Keypoint *d_cands = nullptr;
    int *d_cand_count = nullptr;
    Keypoint *d_kptsA = nullptr, *d_kptsB = nullptr;
    Descriptor *d_descA = nullptr, *d_descB = nullptr;
    int *d_best_idx = nullptr, *d_best_dist = nullptr, *d_rev_best = nullptr;
    double *d_H_inv = nullptr;
    uint8_t *d_canvas = nullptr;

    auto cleanup_all = [&]() {
        if (d_imgA) { cudaFree(d_imgA); d_imgA = nullptr; }
        if (d_imgB) { cudaFree(d_imgB); d_imgB = nullptr; }
        if (d_grayA) { cudaFree(d_grayA); d_grayA = nullptr; }
        if (d_grayB) { cudaFree(d_grayB); d_grayB = nullptr; }
        if (d_blurA) { cudaFree(d_blurA); d_blurA = nullptr; }
        if (d_blurB) { cudaFree(d_blurB); d_blurB = nullptr; }
        if (d_temp_float) { cudaFree(d_temp_float); d_temp_float = nullptr; }
        if (d_sxx) { cudaFree(d_sxx); d_sxx = nullptr; }
        if (d_syy) { cudaFree(d_syy); d_syy = nullptr; }
        if (d_sxy) { cudaFree(d_sxy); d_sxy = nullptr; }
        if (d_response) { cudaFree(d_response); d_response = nullptr; }
        if (d_keys) { cudaFree(d_keys); d_keys = nullptr; }
        if (d_cands) { cudaFree(d_cands); d_cands = nullptr; }
        if (d_cand_count) { cudaFree(d_cand_count); d_cand_count = nullptr; }
        if (d_kptsA) { cudaFree(d_kptsA); d_kptsA = nullptr; }
        if (d_kptsB) { cudaFree(d_kptsB); d_kptsB = nullptr; }
        if (d_descA) { cudaFree(d_descA); d_descA = nullptr; }
        if (d_descB) { cudaFree(d_descB); d_descB = nullptr; }
        if (d_best_idx) { cudaFree(d_best_idx); d_best_idx = nullptr; }
        if (d_best_dist) { cudaFree(d_best_dist); d_best_dist = nullptr; }
        if (d_rev_best) { cudaFree(d_rev_best); d_rev_best = nullptr; }
        if (d_pattern) { cudaFree(d_pattern); d_pattern = nullptr; }
        if (d_H_inv) { cudaFree(d_H_inv); d_H_inv = nullptr; }
        if (d_canvas) { cudaFree(d_canvas); d_canvas = nullptr; }
    };

    struct CleanupGuard {
        decltype(cleanup_all)& fn;
        ~CleanupGuard() { fn(); }
    } guard{cleanup_all};

    CUDA_CHECK(cudaMalloc(&d_pattern, 512 * sizeof(int2)));
    auto h_pattern = generate_brief_pattern(params.patch_size);
    CUDA_CHECK(cudaMemcpy(d_pattern, h_pattern.data(), 512 * sizeof(int2), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_imgA, sizeA * A.channels));
    CUDA_CHECK(cudaMalloc(&d_imgB, sizeB * B.channels));
    CUDA_CHECK(cudaMalloc(&d_grayA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_grayB, sizeB));
    CUDA_CHECK(cudaMalloc(&d_blurA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_blurB, sizeB));

    CUDA_CHECK(cudaMalloc(&d_temp_float, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxx, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_syy, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxy, max_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_response, max_pixels * sizeof(float)));

    // -------------------------------------------------------------------------
    // Sao chép H2D: Ảnh đầu vào A & B
    // -------------------------------------------------------------------------
    timer.begin(0);
    CUDA_CHECK(cudaMemcpy(d_imgA, A.data.data(), sizeA * A.channels, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_imgB, B.data.data(), sizeB * B.channels, cudaMemcpyHostToDevice));
    timer.end(0);
    times.h2d_ms = timer.elapsed_ms(0);

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 1: Grayscale & Gaussian Blur (Global Memory)
    // -------------------------------------------------------------------------
    timer.begin(1);
    dim3 block(16, 16);
    dim3 gridA((A.width + 15) / 16, (A.height + 15) / 16);
    dim3 gridB((B.width + 15) / 16, (B.height + 15) / 16);

    to_gray_kernel<<<gridA, block>>>(d_imgA, d_grayA, A.width, A.height, A.channels);
    to_gray_kernel<<<gridB, block>>>(d_imgB, d_grayB, B.width, B.height, B.channels);
    CHECK_LAST_CUDA_ERROR_V1("to_gray_kernel");

    launch_gaussian_blur_v1(d_grayA, d_temp_float, d_blurA, A.width, A.height, gridA, block,
                            params.blur_sigma, params.blur_radius, gw);
    CHECK_LAST_CUDA_ERROR_V1("gaussian_blur_A");

    launch_gaussian_blur_v1(d_grayB, d_temp_float, d_blurB, B.width, B.height, gridB, block,
                            params.blur_sigma, params.blur_radius, gw);
    CHECK_LAST_CUDA_ERROR_V1("gaussian_blur_B");
    timer.end(1);
    times.stage1_gray_blur_ms = timer.elapsed_ms(1);

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 2: Phát hiện đặc trưng Harris + Top-K 2000
    // -------------------------------------------------------------------------
    timer.begin(2);
    CUDA_CHECK(cudaMalloc(&d_keys, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, max_cands * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(int)));

    const int nms_window = std::max(1, params.nms_window_size | 1);
    const int nms_radius = nms_window / 2;
    const int desc_margin = std::max(1, params.patch_size / 2);
    const int margin = std::max(1 + nms_radius, desc_margin);

    auto extract_keypoints = [&](uint8_t* d_blur, int w, int h, dim3 grid, std::vector<Keypoint>& out_kpts) -> bool {
        if (params.max_keypoints <= 0) {
            out_kpts.clear();
            return false;
        }
        sobel_tensor_kernel<<<grid, block>>>(d_blur, d_sxx, d_syy, d_sxy, w, h);
        CHECK_LAST_CUDA_ERROR_V1("sobel_tensor_kernel");

        smooth_tensor_horiz<<<grid, block>>>(d_sxx, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxx, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_syy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_syy, w, h);
        smooth_tensor_horiz<<<grid, block>>>(d_sxy, d_temp_float, w, h);
        smooth_tensor_vert<<<grid, block>>>(d_temp_float, d_sxy, w, h);
        CHECK_LAST_CUDA_ERROR_V1("smooth_tensor");

        harris_response_kernel<<<grid, block>>>(d_sxx, d_syy, d_sxy, d_response, w, h, params.harris_k);
        CHECK_LAST_CUDA_ERROR_V1("harris_response_kernel");

        // Tham khảo: Thrust Library (NVIDIA CUDA Toolkit) cho phép tìm cực đại và sắp xếp khóa 64-bit
        thrust::device_ptr<float> dev_resp(d_response);
        float r_max = thrust::reduce(thrust::device, dev_resp, dev_resp + (static_cast<size_t>(w) * h), 0.0f, thrust::maximum<float>());

        if (r_max <= 0.0f) {
            out_kpts.clear();
            return false;
        }

        float thresh_frac = std::max(0.0f, params.corner_threshold);
        float threshold = std::max(thresh_frac, r_max * thresh_frac);
        CUDA_CHECK(cudaMemset(d_cand_count, 0, sizeof(int)));

        nms_and_compact_kernel<<<grid, block>>>(
            d_response, d_keys, d_cands, d_cand_count,
            w, h, threshold, max_cands, nms_radius, margin);
        CHECK_LAST_CUDA_ERROR_V1("nms_and_compact_kernel");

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
    if (!extract_keypoints(d_blurA, A.width, A.height, gridA, kptsA) ||
        !extract_keypoints(d_blurB, B.width, B.height, gridB, kptsB)) {
        std::cerr << "[Error] V1 Stage 2 failed to extract keypoints.\n";
        return false;
    }
    timer.end(2);
    times.stage2_keypoint_ms = timer.elapsed_ms(2);

    if (kptsA.empty() || kptsB.empty()) {
        std::cerr << "[Error] V1 Stage 2 failed to extract keypoints.\n";
        return false;
    }

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 3: Vector mô tả BRIEF-256
    // -------------------------------------------------------------------------
    timer.begin(3);
    CUDA_CHECK(cudaMalloc(&d_kptsA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_kptsB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_descA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Descriptor)));
    CUDA_CHECK(cudaMalloc(&d_descB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Descriptor)));

    const int bit_count = std::max(0, std::min(256, params.descriptor_bits));

    if (!kptsA.empty()) {
        CUDA_CHECK(cudaMemcpy(d_kptsA, kptsA.data(), kptsA.size() * sizeof(Keypoint), cudaMemcpyHostToDevice));
        int blk = 256;
        int grd = (static_cast<int>(kptsA.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurA, d_kptsA, d_descA, static_cast<int>(kptsA.size()), A.width, A.height, d_pattern, bit_count);
        CHECK_LAST_CUDA_ERROR_V1("brief_descriptor_A");
    }
    if (!kptsB.empty()) {
        CUDA_CHECK(cudaMemcpy(d_kptsB, kptsB.data(), kptsB.size() * sizeof(Keypoint), cudaMemcpyHostToDevice));
        int blk = 256;
        int grd = (static_cast<int>(kptsB.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk>>>(d_blurB, d_kptsB, d_descB, static_cast<int>(kptsB.size()), B.width, B.height, d_pattern, bit_count);
        CHECK_LAST_CUDA_ERROR_V1("brief_descriptor_B");
    }
    timer.end(3);
    times.stage3_descriptor_ms = timer.elapsed_ms(3);

    std::vector<Descriptor> descA(kptsA.size()), descB(kptsB.size());
    if (!kptsA.empty()) CUDA_CHECK(cudaMemcpy(descA.data(), d_descA, kptsA.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));
    if (!kptsB.empty()) CUDA_CHECK(cudaMemcpy(descB.data(), d_descB, kptsB.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 4: So khớp đặc trưng Hamming & Cross-check (Global Memory)
    // -------------------------------------------------------------------------
    timer.begin(4);
    std::vector<Match> matches;
    const bool ratio_valid = std::isfinite(params.match_ratio_threshold) &&
                             params.match_ratio_threshold > 0.0f &&
                             params.match_ratio_threshold <= 1.0f;
    if (ratio_valid && kptsA.size() > 0 && kptsB.size() >= 2) {
        CUDA_CHECK(cudaMalloc(&d_best_idx, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_best_dist, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rev_best, kptsB.size() * sizeof(int)));

        int blkA = 256;
        int grdA = (static_cast<int>(kptsA.size()) + blkA - 1) / blkA;
        match_hamming_kernel<<<grdA, blkA>>>(d_descA, static_cast<int>(kptsA.size()),
                                             d_descB, static_cast<int>(kptsB.size()),
                                             d_best_idx, d_best_dist, params.match_ratio_threshold);
        CHECK_LAST_CUDA_ERROR_V1("match_hamming_kernel");

        int blkB = 256;
        int grdB = (static_cast<int>(kptsB.size()) + blkB - 1) / blkB;
        match_reverse_best_kernel<<<grdB, blkB>>>(d_descB, static_cast<int>(kptsB.size()),
                                                  d_descA, static_cast<int>(kptsA.size()),
                                                  d_rev_best);
        CHECK_LAST_CUDA_ERROR_V1("match_reverse_best_kernel");

        std::vector<int> h_best_idx(kptsA.size()), h_best_dist(kptsA.size());
        std::vector<int> h_rev_best(kptsB.size());
        CUDA_CHECK(cudaMemcpy(h_best_idx.data(), d_best_idx, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_best_dist.data(), d_best_dist, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rev_best.data(), d_rev_best, kptsB.size() * sizeof(int), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < kptsA.size(); ++i) {
            int bj = h_best_idx[i];
            if (bj >= 0) {
                if (!params.match_cross_check || h_rev_best[bj] == static_cast<int>(i)) {
                    matches.emplace_back(static_cast<int>(i), bj, static_cast<float>(h_best_dist[i]));
                }
            }
        }
        CUDA_CHECK(cudaFree(d_best_idx)); d_best_idx = nullptr;
        CUDA_CHECK(cudaFree(d_best_dist)); d_best_dist = nullptr;
        CUDA_CHECK(cudaFree(d_rev_best)); d_rev_best = nullptr;
    }
    timer.end(4);
    times.stage4_matching_ms = timer.elapsed_ms(4);

    if (matches.size() < 4) {
        std::cerr << "[Error] V1 Stage 4 insufficient matches: " << matches.size() << "\n";
        return false;
    }

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 5: Ước lượng Homography RANSAC trên GPU
    // -------------------------------------------------------------------------
    timer.begin(5);
    Homography H;
    std::vector<int> inliers;
    bool ransac_ok = estimate_homography_ransac_gpu(
        kptsA, kptsB, matches, d_kptsA, d_kptsB, H, inliers, params);
    timer.end(5);
    times.stage5_homography_ms = timer.elapsed_ms(5);

    if (!ransac_ok) {
        std::cerr << "[Error] V1 RANSAC failed; no panorama produced.\n";
        return false;
    }

    // -------------------------------------------------------------------------
    // GIAI ĐOẠN 6: Warp & Blend trên GPU (Hỗ trợ cả Planar & Cylindrical)
    // -------------------------------------------------------------------------
    timer.begin(6);
    Homography H_inv;
    int canvas_w = 0, canvas_h = 0;
    long long origin_x = 0, origin_y = 0;
    double focal = 0.0, cx = 0.0, cy = 0.0;

    if (!compute_canvas_geometry(A, B, H, params, H_inv, canvas_w, canvas_h,
                                 origin_x, origin_y, focal, cx, cy)) {
        return false;
    }

    size_t canvas_bytes = static_cast<size_t>(canvas_w) * canvas_h * 3;
    CUDA_CHECK(cudaMalloc(&d_H_inv, 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_canvas, canvas_bytes));
    CUDA_CHECK(cudaMemcpy(d_H_inv, H_inv.h, 9 * sizeof(double), cudaMemcpyHostToDevice));

    dim3 gridCanvas((canvas_w + 15) / 16, (canvas_h + 15) / 16);
    warp_and_blend_kernel<<<gridCanvas, block>>>(
        d_imgA, A.width, A.height,
        d_imgB, B.width, B.height,
        d_canvas, canvas_w, canvas_h,
        origin_x, origin_y, d_H_inv, params.blend_mode,
        params.cylindrical, focal, cx, cy, A.channels, B.channels);
    CHECK_LAST_CUDA_ERROR_V1("warp_and_blend_kernel");
    timer.end(6);
    times.stage6_warp_blend_ms = timer.elapsed_ms(6);

    // -------------------------------------------------------------------------
    // Sao chép D2H: Panorama từ Device về Host
    // -------------------------------------------------------------------------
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

    std::cout << "[Geometry] keypoints=" << kptsA.size() << "/" << kptsB.size()
              << " matches=" << matches.size() << " inliers=" << inliers.size() << "\n";
    std::cout << "[Geometry] H (B -> A):";
    for (double value : H.h) std::cout << " " << value;
    std::cout << "\n";

    if (!params.dump_dir.empty()) {
        Image grayA(A.width, A.height, 1), grayB(B.width, B.height, 1);
        Image blurA(A.width, A.height, 1), blurB(B.width, B.height, 1);
        CUDA_CHECK(cudaMemcpy(grayA.data.data(), d_grayA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(grayB.data.data(), d_grayB, sizeB, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurA.data.data(), d_blurA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurB.data.data(), d_blurB, sizeB, cudaMemcpyDeviceToHost));
        dump_pipeline_artifacts(params.dump_dir, "V1", grayA, grayB, blurA, blurB,
                                kptsA, kptsB, descA, descB, matches, H, inliers, out);
    }

    cleanup_all();
    return true;
#endif
}

} // namespace tricore
