// File: v3_pipeline.cu
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide (Asynchronous Concurrent Execution & Streams)
// Mục đích: Phiên bản V3 tối ưu nâng cao: Đa luồng CUDA Streams xử lý đồng thời 2 ảnh A & B,
//           bộ nhớ Pinned Host Memory tăng tốc PCIe H2D, gối đầu truyền dữ liệu với tính toán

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

#define CHECK_STREAM_CUDA_ERROR(stream, msg) do { \
    cudaError_t _err = cudaStreamSynchronize(stream); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA STREAM SYNC ERROR] %s at %s:%d: %s\n", \
                     msg, __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return false; \
    } \
} while (0)

namespace tricore {

bool run_v3(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times) {
#if !TRICORE_CUDA_AVAILABLE
    std::cerr << "[Error] CUDA SDK is not available to run V3.\n";
    return false;
#else
    out = Image{};
    times = StageTimes{};
    times.gpu_name = get_current_gpu_name();

    if (A.empty() || B.empty()) {
        std::cerr << "[Error V3] Input image A or B is empty.\n";
        return false;
    }

    int dev_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        std::cerr << "[Error V3] No CUDA-capable device detected (code=" << dev_err << ").\n";
        return false;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto total_start = std::chrono::high_resolution_clock::now();

    // Khởi tạo 2 CUDA Streams độc lập để xử lý song song ảnh A và ảnh B
    cudaStream_t streamA, streamB;
    CUDA_CHECK(cudaStreamCreate(&streamA));
    CUDA_CHECK(cudaStreamCreate(&streamB));

    StageTimer timer;

    GaussWeights5 gw = compute_gauss_weights(params.blur_sigma);
    int2* d_pattern = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pattern, 512 * sizeof(int2)));
    auto h_pattern = generate_brief_pattern(params.patch_size);
    CUDA_CHECK(cudaMemcpyAsync(d_pattern, h_pattern.data(), 512 * sizeof(int2), cudaMemcpyHostToDevice, streamA));

    size_t sizeA = static_cast<size_t>(A.width) * A.height;
    size_t sizeB = static_cast<size_t>(B.width) * B.height;

    // Phân bổ bộ nhớ Pinned Host Memory cho ảnh đầu vào để tối ưu hóa băng thông truyền PCIe
    uint8_t *pinned_A = nullptr, *pinned_B = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinned_A, sizeA * 3, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinned_B, sizeB * 3, cudaHostAllocDefault));
    std::memcpy(pinned_A, A.data.data(), sizeA * 3);
    std::memcpy(pinned_B, B.data.data(), sizeB * 3);

    uint8_t *d_imgA = nullptr, *d_imgB = nullptr;
    uint8_t *d_grayA = nullptr, *d_grayB = nullptr;
    uint8_t *d_blurA = nullptr, *d_blurB = nullptr;
    float *d_tempA = nullptr, *d_tempB = nullptr;
    float *d_sxxA = nullptr, *d_syyA = nullptr, *d_sxyA = nullptr;
    float *d_sxxB = nullptr, *d_syyB = nullptr, *d_sxyB = nullptr;
    float *d_respA = nullptr, *d_respB = nullptr;

    CUDA_CHECK(cudaMalloc(&d_imgA, sizeA * 3));
    CUDA_CHECK(cudaMalloc(&d_imgB, sizeB * 3));
    CUDA_CHECK(cudaMalloc(&d_grayA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_grayB, sizeB));
    CUDA_CHECK(cudaMalloc(&d_blurA, sizeA));
    CUDA_CHECK(cudaMalloc(&d_blurB, sizeB));
    CUDA_CHECK(cudaMalloc(&d_tempA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tempB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxxA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_syyA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxyA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxxB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_syyB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sxyB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_respA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_respB, sizeB * sizeof(float)));

    cudaEvent_t evB_done{};
    CUDA_CHECK(cudaEventCreate(&evB_done));

    // H2D async on 2 streams
    timer.begin(0, streamA);
    CUDA_CHECK(cudaMemcpyAsync(d_imgA, pinned_A, sizeA * 3, cudaMemcpyHostToDevice, streamA));
    CUDA_CHECK(cudaMemcpyAsync(d_imgB, pinned_B, sizeB * 3, cudaMemcpyHostToDevice, streamB));
    CUDA_CHECK(cudaEventRecord(evB_done, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamA, evB_done, 0));
    timer.end(0, streamA);

    // Stage 1: Grayscale + tiled blur (2 streams)
    timer.begin(1, streamA);
    dim3 block(16, 16);
    dim3 gridA((A.width + 15) / 16, (A.height + 15) / 16);
    dim3 gridB((B.width + 15) / 16, (B.height + 15) / 16);

    // Stream A: Grayscale + Gauss
    to_gray_kernel<<<gridA, block, 0, streamA>>>(d_imgA, d_grayA, A.width, A.height, 3);
    gaussian_blur_tiled_horiz_kernel<<<gridA, block, 0, streamA>>>(d_grayA, d_tempA, A.width, A.height, gw);
    gaussian_blur_tiled_vert_kernel<<<gridA, block, 0, streamA>>>(d_tempA, d_blurA, A.width, A.height, gw);

    // Stream B: Grayscale + Gauss song song
    to_gray_kernel<<<gridB, block, 0, streamB>>>(d_imgB, d_grayB, B.width, B.height, 3);
    gaussian_blur_tiled_horiz_kernel<<<gridB, block, 0, streamB>>>(d_grayB, d_tempB, B.width, B.height, gw);
    gaussian_blur_tiled_vert_kernel<<<gridB, block, 0, streamB>>>(d_tempB, d_blurB, B.width, B.height, gw);
    CHECK_LAST_CUDA_ERROR("v3_stage1_kernels");

    CUDA_CHECK(cudaEventRecord(evB_done, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamA, evB_done, 0));
    timer.end(1, streamA);
    times.stage1_gray_blur_ms = timer.elapsed_ms(1);

    // Stage 2: Tiled Sobel + Harris + Top-K (2 streams)
    timer.begin(2, streamA);
    int max_cands = std::min(static_cast<int>(std::max(sizeA, sizeB)), 200000);
    uint64_t *d_keysA = nullptr, *d_keysB = nullptr;
    Keypoint *d_candsA = nullptr, *d_candsB = nullptr;
    int *d_countA = nullptr, *d_countB = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keysA, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_keysB, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_candsA, max_cands * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_candsB, max_cands * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_countA, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_countB, sizeof(int)));

    // Xử lý Harris trên streamA
    sobel_tensor_tiled_kernel<<<gridA, block, 0, streamA>>>(d_blurA, d_sxxA, d_syyA, d_sxyA, A.width, A.height);
    smooth_tensor_horiz<<<gridA, block, 0, streamA>>>(d_sxxA, d_tempA, A.width, A.height);
    smooth_tensor_vert<<<gridA, block, 0, streamA>>>(d_tempA, d_sxxA, A.width, A.height);
    smooth_tensor_horiz<<<gridA, block, 0, streamA>>>(d_syyA, d_tempA, A.width, A.height);
    smooth_tensor_vert<<<gridA, block, 0, streamA>>>(d_tempA, d_syyA, A.width, A.height);
    smooth_tensor_horiz<<<gridA, block, 0, streamA>>>(d_sxyA, d_tempA, A.width, A.height);
    smooth_tensor_vert<<<gridA, block, 0, streamA>>>(d_tempA, d_sxyA, A.width, A.height);
    harris_response_kernel<<<gridA, block, 0, streamA>>>(d_sxxA, d_syyA, d_sxyA, d_respA, A.width, A.height, params.harris_k);

    // Xử lý Harris trên streamB
    sobel_tensor_tiled_kernel<<<gridB, block, 0, streamB>>>(d_blurB, d_sxxB, d_syyB, d_sxyB, B.width, B.height);
    smooth_tensor_horiz<<<gridB, block, 0, streamB>>>(d_sxxB, d_tempB, B.width, B.height);
    smooth_tensor_vert<<<gridB, block, 0, streamB>>>(d_tempB, d_sxxB, B.width, B.height);
    smooth_tensor_horiz<<<gridB, block, 0, streamB>>>(d_syyB, d_tempB, B.width, B.height);
    smooth_tensor_vert<<<gridB, block, 0, streamB>>>(d_tempB, d_syyB, B.width, B.height);
    smooth_tensor_horiz<<<gridB, block, 0, streamB>>>(d_sxyB, d_tempB, B.width, B.height);
    smooth_tensor_vert<<<gridB, block, 0, streamB>>>(d_tempB, d_sxyB, B.width, B.height);
    harris_response_kernel<<<gridB, block, 0, streamB>>>(d_sxxB, d_syyB, d_sxyB, d_respB, B.width, B.height, params.harris_k);
    CHECK_LAST_CUDA_ERROR("v3_stage2_harris_kernels");

    Keypoint *d_kptsA = nullptr, *d_kptsB = nullptr;
    Descriptor *d_descA = nullptr, *d_descB = nullptr;
    Match *d_matches_out = nullptr;
    double *d_H_inv = nullptr;
    uint8_t *d_canvas = nullptr;

    auto cleanup_all = [&]() {
        cudaEventDestroy(evB_done);
        cudaFreeHost(pinned_A); cudaFreeHost(pinned_B);
        cudaStreamDestroy(streamA); cudaStreamDestroy(streamB);
        if (d_imgA) cudaFree(d_imgA); if (d_imgB) cudaFree(d_imgB);
        if (d_grayA) cudaFree(d_grayA); if (d_grayB) cudaFree(d_grayB);
        if (d_blurA) cudaFree(d_blurA); if (d_blurB) cudaFree(d_blurB);
        if (d_tempA) cudaFree(d_tempA); if (d_tempB) cudaFree(d_tempB);
        if (d_sxxA) cudaFree(d_sxxA); if (d_syyA) cudaFree(d_syyA); if (d_sxyA) cudaFree(d_sxyA);
        if (d_sxxB) cudaFree(d_sxxB); if (d_syyB) cudaFree(d_syyB); if (d_sxyB) cudaFree(d_sxyB);
        if (d_respA) cudaFree(d_respA); if (d_respB) cudaFree(d_respB);
        if (d_keysA) cudaFree(d_keysA); if (d_keysB) cudaFree(d_keysB);
        if (d_candsA) cudaFree(d_candsA); if (d_candsB) cudaFree(d_candsB);
        if (d_countA) cudaFree(d_countA); if (d_countB) cudaFree(d_countB);
        if (d_kptsA) cudaFree(d_kptsA); if (d_kptsB) cudaFree(d_kptsB);
        if (d_descA) cudaFree(d_descA); if (d_descB) cudaFree(d_descB);
        if (d_matches_out) cudaFree(d_matches_out);
        if (d_pattern) cudaFree(d_pattern);
        if (d_H_inv) cudaFree(d_H_inv); if (d_canvas) cudaFree(d_canvas);
    };

    int numA = 0, numB = 0;
    {
        thrust::device_ptr<float> dev_respA(d_respA);
        float r_maxA = thrust::reduce(thrust::cuda::par.on(streamA), dev_respA, dev_respA + sizeA, 0.0f, thrust::maximum<float>());
        if (r_maxA > 0.0f) {
            float threshA = std::max(params.corner_threshold, r_maxA * params.corner_threshold);
            CUDA_CHECK(cudaMemsetAsync(d_countA, 0, sizeof(int), streamA));
            nms_and_compact_kernel<<<gridA, block, 0, streamA>>>(d_respA, d_keysA, d_candsA, d_countA, A.width, A.height, threshA, max_cands);
            int countA = 0;
            CUDA_CHECK(cudaMemcpyAsync(&countA, d_countA, sizeof(int), cudaMemcpyDeviceToHost, streamA));
            CUDA_CHECK(cudaStreamSynchronize(streamA));
            countA = std::min(countA, max_cands);
            if (countA > 0) {
                thrust::device_ptr<uint64_t> dev_keys(d_keysA);
                thrust::device_ptr<Keypoint> dev_cands(d_candsA);
                thrust::sort_by_key(thrust::cuda::par.on(streamA), dev_keys, dev_keys + countA, dev_cands, thrust::greater<uint64_t>());
                numA = std::min(countA, params.max_keypoints);
                CUDA_CHECK(cudaMalloc(&d_kptsA, numA * sizeof(Keypoint)));
                CUDA_CHECK(cudaMemcpyAsync(d_kptsA, d_candsA, numA * sizeof(Keypoint), cudaMemcpyDeviceToDevice, streamA));
            }
        }
    }
    {
        thrust::device_ptr<float> dev_respB(d_respB);
        float r_maxB = thrust::reduce(thrust::cuda::par.on(streamB), dev_respB, dev_respB + sizeB, 0.0f, thrust::maximum<float>());
        if (r_maxB > 0.0f) {
            float threshB = std::max(params.corner_threshold, r_maxB * params.corner_threshold);
            CUDA_CHECK(cudaMemsetAsync(d_countB, 0, sizeof(int), streamB));
            nms_and_compact_kernel<<<gridB, block, 0, streamB>>>(d_respB, d_keysB, d_candsB, d_countB, B.width, B.height, threshB, max_cands);
            int countB = 0;
            CUDA_CHECK(cudaMemcpyAsync(&countB, d_countB, sizeof(int), cudaMemcpyDeviceToHost, streamB));
            CUDA_CHECK(cudaStreamSynchronize(streamB));
            countB = std::min(countB, max_cands);
            if (countB > 0) {
                thrust::device_ptr<uint64_t> dev_keys(d_keysB);
                thrust::device_ptr<Keypoint> dev_cands(d_candsB);
                thrust::sort_by_key(thrust::cuda::par.on(streamB), dev_keys, dev_keys + countB, dev_cands, thrust::greater<uint64_t>());
                numB = std::min(countB, params.max_keypoints);
                CUDA_CHECK(cudaMalloc(&d_kptsB, numB * sizeof(Keypoint)));
                CUDA_CHECK(cudaMemcpyAsync(d_kptsB, d_candsB, numB * sizeof(Keypoint), cudaMemcpyDeviceToDevice, streamB));
            }
        }
    }

    CUDA_CHECK(cudaEventRecord(evB_done, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamA, evB_done, 0));
    timer.end(2, streamA);
    times.stage2_keypoint_ms = timer.elapsed_ms(2);

    if (numA <= 0 || numB <= 0) {
        std::fprintf(stderr, "[Error V3 Stage 2] Keypoints missing: numA=%d, numB=%d\n", numA, numB);
        cleanup_all();
        return false;
    }

    // Stage 3: BRIEF descriptors (2 streams)
    timer.begin(3, streamA);
    CUDA_CHECK(cudaMalloc(&d_descA, numA * sizeof(Descriptor)));
    CUDA_CHECK(cudaMalloc(&d_descB, numB * sizeof(Descriptor)));

    {
        int blk = 256;
        brief_descriptor_kernel<<<(numA + blk - 1) / blk, blk, 0, streamA>>>(d_blurA, d_kptsA, d_descA, numA, A.width, A.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("v3_brief_descriptor_A");
        brief_descriptor_kernel<<<(numB + blk - 1) / blk, blk, 0, streamB>>>(d_blurB, d_kptsB, d_descB, numB, B.width, B.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("v3_brief_descriptor_B");
    }
    CUDA_CHECK(cudaEventRecord(evB_done, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamA, evB_done, 0));
    timer.end(3, streamA);
    times.stage3_descriptor_ms = timer.elapsed_ms(3);

    // Stage 4: Hamming matching & cross-check
    timer.begin(4, streamA);
    int match_count = 0;
    CUDA_CHECK(cudaMalloc(&d_matches_out, numA * sizeof(Match)));
    if (numA > 0 && numB >= 2) {
        int *d_best_idx = nullptr, *d_best_dist = nullptr, *d_rev_best = nullptr, *d_match_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_best_idx, numA * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_best_dist, numA * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rev_best, numB * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_match_count, 0, sizeof(int), streamA));

        int blkA = 256, grdA = (numA + blkA - 1) / blkA;
        match_hamming_kernel<<<grdA, blkA, 0, streamA>>>(d_descA, numA, d_descB, numB, d_best_idx, d_best_dist, params.match_ratio_threshold);
        CHECK_LAST_CUDA_ERROR("v3_match_hamming_kernel");

        int blkB = 256, grdB = (numB + blkB - 1) / blkB;
        match_reverse_best_kernel<<<grdB, blkB, 0, streamA>>>(d_descB, numB, d_descA, numA, d_rev_best);
        CHECK_LAST_CUDA_ERROR("v3_match_reverse_best_kernel");

        filter_crosscheck_kernel<<<grdA, blkA, 0, streamA>>>(d_best_idx, d_best_dist, d_rev_best, numA, params.match_cross_check, d_matches_out, d_match_count);
        CHECK_LAST_CUDA_ERROR("v3_filter_crosscheck_kernel");

        CUDA_CHECK(cudaMemcpyAsync(&match_count, d_match_count, sizeof(int), cudaMemcpyDeviceToHost, streamA));
        CUDA_CHECK(cudaStreamSynchronize(streamA));
        if (match_count > 1) {
            thrust::device_ptr<Match> dev_m(d_matches_out);
            thrust::sort(thrust::cuda::par.on(streamA), dev_m, dev_m + match_count, MatchIdxALess());
        }
        CUDA_CHECK(cudaFree(d_best_idx)); CUDA_CHECK(cudaFree(d_best_dist));
        CUDA_CHECK(cudaFree(d_rev_best)); CUDA_CHECK(cudaFree(d_match_count));
    }
    timer.end(4, streamA);
    times.stage4_matching_ms = timer.elapsed_ms(4);

    if (match_count < 4) {
        std::fprintf(stderr, "[Error V3 Stage 4] Matches insufficient: matches=%d (numA=%d, numB=%d)\n", match_count, numA, numB);
        cleanup_all();
        return false;
    }

    // Stage 5: RANSAC homography
    timer.begin(5, streamA);
    Homography H;
    std::vector<int> inliers;
    bool ransac_ok = run_gpu_stage5_ransac_device(d_kptsA, d_kptsB, d_matches_out, match_count,
                                                  H, params.dump_dir.empty() ? nullptr : &inliers, params);
    timer.end(5, streamA);
    times.stage5_homography_ms = timer.elapsed_ms(5);

    if (!ransac_ok) {
        std::fprintf(stderr, "[Error V3 Stage 5] RANSAC failed to estimate homography: matches=%d\n", match_count);
        cleanup_all();
        return false;
    }

    // Giai đoạn 6: Warp & Blend
    timer.begin(6, streamA);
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
        std::fprintf(stderr, "[Error V3 Stage 6] Failed to invert H matrix or excessive canvas!\n");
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
            cleanup_all();
            return false;
        }
    }

    int canvas_w = static_cast<int>(canvas_w_d);
    int canvas_h = static_cast<int>(canvas_h_d);
    long long origin_x = static_cast<long long>(std::floor(min_x));
    long long origin_y = static_cast<long long>(std::floor(min_y));

    size_t canvas_bytes = static_cast<size_t>(canvas_w) * canvas_h * 3;
    CUDA_CHECK(cudaMalloc(&d_H_inv, 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_canvas, canvas_bytes));
    CUDA_CHECK(cudaMemcpyAsync(d_H_inv, H_inv.h, 9 * sizeof(double), cudaMemcpyHostToDevice, streamA));

    dim3 gridCanvas((canvas_w + 15) / 16, (canvas_h + 15) / 16);
    warp_and_blend_kernel<<<gridCanvas, block, 0, streamA>>>(d_imgA, A.width, A.height,
                                                             d_imgB, B.width, B.height,
                                                             d_canvas, canvas_w, canvas_h,
                                                             origin_x, origin_y, d_H_inv, params.blend_mode,
                                                             params.cylindrical, focal, cx, cy);
    CHECK_LAST_CUDA_ERROR("v3_warp_and_blend_kernel");
    CHECK_STREAM_CUDA_ERROR(streamA, "v3_stage6_streamA_sync");
    timer.end(6, streamA);
    times.stage6_warp_blend_ms = timer.elapsed_ms(6);

    // D2H
    timer.begin(7, streamA);
    out.allocate(canvas_w, canvas_h, 3);
    CUDA_CHECK(cudaMemcpyAsync(out.data.data(), d_canvas, canvas_bytes, cudaMemcpyDeviceToHost, streamA));
    CUDA_CHECK(cudaStreamSynchronize(streamA));
    timer.end(7, streamA);
    times.d2h_ms = timer.elapsed_ms(7);
    times.h2d_ms = timer.elapsed_ms(0);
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
        CUDA_CHECK(cudaMemcpy(kptsA.data(), d_kptsA, numA * sizeof(Keypoint), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kptsB.data(), d_kptsB, numB * sizeof(Keypoint), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(descA.data(), d_descA, numA * sizeof(Descriptor), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(descB.data(), d_descB, numB * sizeof(Descriptor), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(matches.data(), d_matches_out, match_count * sizeof(Match), cudaMemcpyDeviceToHost));
        dump_pipeline_artifacts(params.dump_dir, "V3", grayA, grayB, blurA, blurB,
                                kptsA, kptsB, descA, descB, matches, H, inliers, out);
    }

    cleanup_all();

    return true;
#endif
}

} // namespace tricore
