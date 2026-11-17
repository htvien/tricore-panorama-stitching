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

    // -------------------------------------------------------------------------
    // H2D Asynchronous Streams: Gối đầu truyền dữ liệu và tính toán
    // -------------------------------------------------------------------------
    timer.begin(0, streamA);
    CUDA_CHECK(cudaMemcpyAsync(d_imgA, pinned_A, sizeA * 3, cudaMemcpyHostToDevice, streamA));
    CUDA_CHECK(cudaMemcpyAsync(d_imgB, pinned_B, sizeB * 3, cudaMemcpyHostToDevice, streamB));
    timer.end(0, streamA);

    // -------------------------------------------------------------------------
    // Giai đoạn 1 & 2 chạy đồng thời trên 2 streams
    // -------------------------------------------------------------------------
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

    CHECK_STREAM_CUDA_ERROR(streamA, "v3_stage1_streamA_sync");
    CHECK_STREAM_CUDA_ERROR(streamB, "v3_stage1_streamB_sync");
    timer.end(1, streamA);
    times.stage1_gray_blur_ms = timer.elapsed_ms(1);

    // Giai đoạn 2: Trích xuất đặc trưng Harris Top-K
    timer.begin(2, streamA);
    int max_cands = 50000;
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

    CHECK_STREAM_CUDA_ERROR(streamA, "v3_stage2_streamA_sync");
    CHECK_STREAM_CUDA_ERROR(streamB, "v3_stage2_streamB_sync");

    // NMS & Top-K cho A
    std::vector<Keypoint> kptsA, kptsB;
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
                int keep = std::min(countA, params.max_keypoints);
                kptsA.resize(keep);
                CUDA_CHECK(cudaMemcpyAsync(kptsA.data(), d_candsA, keep * sizeof(Keypoint), cudaMemcpyDeviceToHost, streamA));
            }
        }
    }
    // NMS & Top-K cho B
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
                int keep = std::min(countB, params.max_keypoints);
                kptsB.resize(keep);
                CUDA_CHECK(cudaMemcpyAsync(kptsB.data(), d_candsB, keep * sizeof(Keypoint), cudaMemcpyDeviceToHost, streamB));
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(streamA));
    CUDA_CHECK(cudaStreamSynchronize(streamB));
    timer.end(2, streamA);
    times.stage2_keypoint_ms = timer.elapsed_ms(2);

    if (kptsA.empty() || kptsB.empty()) {
        std::fprintf(stderr, "[Error V3 Stage 2] Keypoints missing: kptsA=%zu, kptsB=%zu\n",
                     kptsA.size(), kptsB.size());
        if (d_pattern) cudaFree(d_pattern);
        cudaFreeHost(pinned_A); cudaFreeHost(pinned_B);
        cudaStreamDestroy(streamA); cudaStreamDestroy(streamB);
        return false;
    }

    // Giai đoạn 3: BRIEF Descriptors trên 2 streams song song
    timer.begin(3, streamA);
    Keypoint *d_kptsA = nullptr, *d_kptsB = nullptr;
    Descriptor *d_descA = nullptr, *d_descB = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kptsA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_kptsB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc(&d_descA, std::max(1, static_cast<int>(kptsA.size())) * sizeof(Descriptor)));
    CUDA_CHECK(cudaMalloc(&d_descB, std::max(1, static_cast<int>(kptsB.size())) * sizeof(Descriptor)));

    if (!kptsA.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_kptsA, kptsA.data(), kptsA.size() * sizeof(Keypoint), cudaMemcpyHostToDevice, streamA));
        int blk = 256;
        int grd = (static_cast<int>(kptsA.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk, 0, streamA>>>(d_blurA, d_kptsA, d_descA, static_cast<int>(kptsA.size()), A.width, A.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("v3_brief_descriptor_A");
    }
    if (!kptsB.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_kptsB, kptsB.data(), kptsB.size() * sizeof(Keypoint), cudaMemcpyHostToDevice, streamB));
        int blk = 256;
        int grd = (static_cast<int>(kptsB.size()) + blk - 1) / blk;
        brief_descriptor_kernel<<<grd, blk, 0, streamB>>>(d_blurB, d_kptsB, d_descB, static_cast<int>(kptsB.size()), B.width, B.height, d_pattern);
        CHECK_LAST_CUDA_ERROR("v3_brief_descriptor_B");
    }
    CHECK_STREAM_CUDA_ERROR(streamA, "v3_stage3_streamA_sync");
    CHECK_STREAM_CUDA_ERROR(streamB, "v3_stage3_streamB_sync");
    timer.end(3, streamA);
    times.stage3_descriptor_ms = timer.elapsed_ms(3);

    std::vector<Descriptor> descA(kptsA.size()), descB(kptsB.size());
    if (!kptsA.empty()) CUDA_CHECK(cudaMemcpy(descA.data(), d_descA, kptsA.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));
    if (!kptsB.empty()) CUDA_CHECK(cudaMemcpy(descB.data(), d_descB, kptsB.size() * sizeof(Descriptor), cudaMemcpyDeviceToHost));

    // Giai đoạn 4: So khớp đặc trưng
    timer.begin(4, streamA);
    std::vector<Match> matches;
    if (kptsA.size() > 0 && kptsB.size() >= 2) {
        int *d_best_idx = nullptr, *d_best_dist = nullptr, *d_rev_best = nullptr;
        CUDA_CHECK(cudaMalloc(&d_best_idx, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_best_dist, kptsA.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rev_best, kptsB.size() * sizeof(int)));

        int blkA = 256;
        int grdA = (static_cast<int>(kptsA.size()) + blkA - 1) / blkA;
        match_hamming_kernel<<<grdA, blkA, 0, streamA>>>(d_descA, static_cast<int>(kptsA.size()),
                                                         d_descB, static_cast<int>(kptsB.size()),
                                                         d_best_idx, d_best_dist, params.match_ratio_threshold);
        CHECK_LAST_CUDA_ERROR("v3_match_hamming_kernel");

        int blkB = 256;
        int grdB = (static_cast<int>(kptsB.size()) + blkB - 1) / blkB;
        match_reverse_best_kernel<<<grdB, blkB, 0, streamA>>>(d_descB, static_cast<int>(kptsB.size()),
                                                              d_descA, static_cast<int>(kptsA.size()),
                                                              d_rev_best);
        CHECK_LAST_CUDA_ERROR("v3_match_reverse_best_kernel");
        CHECK_STREAM_CUDA_ERROR(streamA, "v3_stage4_streamA_sync");

        std::vector<int> h_best_idx(kptsA.size()), h_best_dist(kptsA.size()), h_rev_best(kptsB.size());
        CUDA_CHECK(cudaMemcpyAsync(h_best_idx.data(), d_best_idx, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost, streamA));
        CUDA_CHECK(cudaMemcpyAsync(h_best_dist.data(), d_best_dist, kptsA.size() * sizeof(int), cudaMemcpyDeviceToHost, streamA));
        CUDA_CHECK(cudaMemcpyAsync(h_rev_best.data(), d_rev_best, kptsB.size() * sizeof(int), cudaMemcpyDeviceToHost, streamA));
        CUDA_CHECK(cudaStreamSynchronize(streamA));

        for (size_t i = 0; i < kptsA.size(); ++i) {
            int bj = h_best_idx[i];
            if (bj >= 0 && (!params.match_cross_check || h_rev_best[bj] == static_cast<int>(i))) {
                matches.emplace_back(static_cast<int>(i), bj, static_cast<float>(h_best_dist[i]));
            }
        }
        CUDA_CHECK(cudaFree(d_best_idx)); CUDA_CHECK(cudaFree(d_best_dist)); CUDA_CHECK(cudaFree(d_rev_best));
    }
    timer.end(4, streamA);
    times.stage4_matching_ms = timer.elapsed_ms(4);

    if (matches.size() < 4) {
        std::fprintf(stderr, "[Error V3 Stage 4] Matches insufficient: matches=%zu (kptsA=%zu, kptsB=%zu)\n",
                     matches.size(), kptsA.size(), kptsB.size());
        if (d_pattern) cudaFree(d_pattern);
        cudaFreeHost(pinned_A); cudaFreeHost(pinned_B);
        cudaStreamDestroy(streamA); cudaStreamDestroy(streamB);
        return false;
    }

    // Giai đoạn 5: RANSAC Homography
    timer.begin(5, streamA);
    Homography H;
    std::vector<int> inliers;
    bool ransac_ok = estimate_homography_ransac(kptsA, kptsB, matches, H, inliers, params);
    timer.end(5, streamA);
    times.stage5_homography_ms = timer.elapsed_ms(5);

    if (!ransac_ok) {
        std::fprintf(stderr, "[Error V3 Stage 5] RANSAC failed to estimate homography: matches=%zu, inliers=%zu\n",
                     matches.size(), inliers.size());
        if (d_pattern) cudaFree(d_pattern);
        cudaFreeHost(pinned_A); cudaFreeHost(pinned_B);
        cudaStreamDestroy(streamA); cudaStreamDestroy(streamB);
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

    for (const auto& c : corners) {
        double px = 0.0, py = 0.0;
        H_norm.apply(c[0], c[1], px, py);
        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }

    int canvas_w = static_cast<int>(std::ceil(max_x) - std::floor(min_x) + 1.0);
    int canvas_h = static_cast<int>(std::ceil(max_y) - std::floor(min_y) + 1.0);
    long long origin_x = static_cast<long long>(std::floor(min_x));
    long long origin_y = static_cast<long long>(std::floor(min_y));

    Homography H_inv;
    if (!H_norm.inverse(H_inv)) {
        std::fprintf(stderr, "[Error V3 Stage 6] Failed to invert H matrix!\n");
        cudaFreeHost(pinned_A); cudaFreeHost(pinned_B);
        cudaStreamDestroy(streamA); cudaStreamDestroy(streamB);
        return false;
    }

    double *d_H_inv = nullptr;
    uint8_t *d_canvas = nullptr;
    size_t canvas_bytes = static_cast<size_t>(canvas_w) * canvas_h * 3;
    CUDA_CHECK(cudaMalloc(&d_H_inv, 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_canvas, canvas_bytes));
    CUDA_CHECK(cudaMemcpyAsync(d_H_inv, H_inv.h, 9 * sizeof(double), cudaMemcpyHostToDevice, streamA));

    dim3 gridCanvas((canvas_w + 15) / 16, (canvas_h + 15) / 16);
    warp_and_blend_kernel<<<gridCanvas, block, 0, streamA>>>(d_imgA, A.width, A.height,
                                                             d_imgB, B.width, B.height,
                                                             d_canvas, canvas_w, canvas_h,
                                                             origin_x, origin_y, d_H_inv, params.blend_mode);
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
        CUDA_CHECK(cudaMemcpy(grayA.data.data(), d_grayA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(grayB.data.data(), d_grayB, sizeB, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurA.data.data(), d_blurA, sizeA, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blurB.data.data(), d_blurB, sizeB, cudaMemcpyDeviceToHost));
        dump_pipeline_artifacts(params.dump_dir, "V3", grayA, grayB, blurA, blurB,
                                kptsA, kptsB, descA, descB, matches, H, inliers, out);
    }

    CUDA_CHECK(cudaFreeHost(pinned_A)); CUDA_CHECK(cudaFreeHost(pinned_B));
    CUDA_CHECK(cudaStreamDestroy(streamA)); CUDA_CHECK(cudaStreamDestroy(streamB));
    CUDA_CHECK(cudaFree(d_imgA)); CUDA_CHECK(cudaFree(d_imgB));
    CUDA_CHECK(cudaFree(d_grayA)); CUDA_CHECK(cudaFree(d_grayB));
    CUDA_CHECK(cudaFree(d_blurA)); CUDA_CHECK(cudaFree(d_blurB));
    CUDA_CHECK(cudaFree(d_tempA)); CUDA_CHECK(cudaFree(d_tempB));
    CUDA_CHECK(cudaFree(d_sxxA)); CUDA_CHECK(cudaFree(d_syyA)); CUDA_CHECK(cudaFree(d_sxyA));
    CUDA_CHECK(cudaFree(d_sxxB)); CUDA_CHECK(cudaFree(d_syyB)); CUDA_CHECK(cudaFree(d_sxyB));
    CUDA_CHECK(cudaFree(d_respA)); CUDA_CHECK(cudaFree(d_respB));
    CUDA_CHECK(cudaFree(d_keysA)); CUDA_CHECK(cudaFree(d_keysB));
    CUDA_CHECK(cudaFree(d_candsA)); CUDA_CHECK(cudaFree(d_candsB));
    CUDA_CHECK(cudaFree(d_countA)); CUDA_CHECK(cudaFree(d_countB));
    CUDA_CHECK(cudaFree(d_kptsA)); CUDA_CHECK(cudaFree(d_kptsB));
    CUDA_CHECK(cudaFree(d_descA)); CUDA_CHECK(cudaFree(d_descB));
    CUDA_CHECK(cudaFree(d_pattern));
    CUDA_CHECK(cudaFree(d_H_inv)); CUDA_CHECK(cudaFree(d_canvas));

    return true;
#endif
}

} // namespace tricore
