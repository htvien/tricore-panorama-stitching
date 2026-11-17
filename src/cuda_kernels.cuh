// File: cuda_kernels.cuh
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide (Internal Linkage Kernels)
// Mục đích: Định nghĩa toàn bộ các kernel CUDA (V1, V2) dùng chung với internal linkage (static __global__)
//           giúp tránh lỗi liên kết extern và bảo đảm tương thích tối đa trên mọi phiên bản nvcc

#pragma once

#include "common.h"
#include "cuda_utils.cuh"

#if TRICORE_CUDA_AVAILABLE

namespace tricore {

// -----------------------------------------------------------------------------
// Quản lý hằng số độc lập Translation Unit (Tránh xung đột Fatbinary trên CUDA)
// -----------------------------------------------------------------------------

inline void upload_cuda_constants(float /*blur_sigma*/, int /*patch_size*/) {
    // Giữ hàm này để tương thích ngược API mà không phụ thuộc static constant memory
}

// -----------------------------------------------------------------------------
// Hàm tiện ích trên thiết bị (Device Helpers)
// -----------------------------------------------------------------------------

__device__ inline uint8_t clamp_u8_dev(float val) {
    val = fmaxf(0.0f, fminf(255.0f, val));
    return static_cast<uint8_t>(roundf(val));
}

__device__ inline uint32_t sortable_float(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline uint64_t make_topk_key(float response, int x, int y, int width) {
    uint32_t s = sortable_float(response);
    uint32_t idx = static_cast<uint32_t>(y * width + x);
    return (static_cast<uint64_t>(s) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - idx);
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 1: Grayscale & Gaussian Blur (Global Memory - V1)
// -----------------------------------------------------------------------------

static __global__ void to_gray_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                      int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    size_t in_idx = (static_cast<size_t>(y) * width + x) * channels;
    size_t out_idx = static_cast<size_t>(y) * width + x;

    if (channels >= 3) {
        float r = src[in_idx];
        float g = src[in_idx + 1];
        float b = src[in_idx + 2];
        dst[out_idx] = clamp_u8_dev(0.299f * r + 0.587f * g + 0.114f * b);
    } else {
        dst[out_idx] = src[in_idx];
    }
}

static __global__ void gaussian_blur_horiz_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                                  int width, int height, GaussWeights5 gw) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        int sx = max(0, min(x + k, width - 1));
        sum += gw.w[k + 2] * static_cast<float>(src[y * width + sx]);
    }
    dst[y * width + x] = sum;
}

static __global__ void gaussian_blur_vert_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst,
                                                 int width, int height, GaussWeights5 gw) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        int sy = max(0, min(y + k, height - 1));
        sum += gw.w[k + 2] * src[sy * width + x];
    }
    dst[y * width + x] = clamp_u8_dev(sum);
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 2: Sobel + Tensor + Harris + NMS (Global Memory - V1)
// -----------------------------------------------------------------------------

static __global__ void sobel_tensor_kernel(const uint8_t* __restrict__ gray,
                                           float* __restrict__ sxx, float* __restrict__ syy, float* __restrict__ sxy,
                                           int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    size_t idx = static_cast<size_t>(y) * width + x;
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        sxx[idx] = 0.0f; syy[idx] = 0.0f; sxy[idx] = 0.0f;
        return;
    }

    float I_xm1_ym1 = gray[(y - 1) * width + (x - 1)];
    float I_xp1_ym1 = gray[(y - 1) * width + (x + 1)];
    float I_xm1_y0  = gray[y * width + (x - 1)];
    float I_xp1_y0  = gray[y * width + (x + 1)];
    float I_xm1_yp1 = gray[(y + 1) * width + (x - 1)];
    float I_xp1_yp1 = gray[(y + 1) * width + (x + 1)];

    float I_x0_ym1  = gray[(y - 1) * width + x];
    float I_x0_yp1  = gray[(y + 1) * width + x];

    float gx = -I_xm1_ym1 + I_xp1_ym1 - 2.0f * I_xm1_y0 + 2.0f * I_xp1_y0 - I_xm1_yp1 + I_xp1_yp1;
    float gy = -I_xm1_ym1 - 2.0f * I_x0_ym1 - I_xp1_ym1 + I_xm1_yp1 + 2.0f * I_x0_yp1 + I_xp1_yp1;

    sxx[idx] = gx * gx;
    syy[idx] = gy * gy;
    sxy[idx] = gx * gy;
}

static __global__ void smooth_tensor_horiz(const float* __restrict__ src, float* __restrict__ dst,
                                           int width, int height) {
    const float tw[3] = {0.25f, 0.5f, 0.25f};
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -1; k <= 1; ++k) {
        int sx = max(0, min(x + k, width - 1));
        sum += tw[k + 1] * src[y * width + sx];
    }
    dst[y * width + x] = sum;
}

static __global__ void smooth_tensor_vert(const float* __restrict__ src, float* __restrict__ dst,
                                          int width, int height) {
    const float tw[3] = {0.25f, 0.5f, 0.25f};
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -1; k <= 1; ++k) {
        int sy = max(0, min(y + k, height - 1));
        sum += tw[k + 1] * src[sy * width + x];
    }
    dst[y * width + x] = sum;
}

static __global__ void harris_response_kernel(const float* __restrict__ sxx, const float* __restrict__ syy,
                                              const float* __restrict__ sxy, float* __restrict__ response,
                                              int width, int height, float harris_k) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    size_t idx = static_cast<size_t>(y) * width + x;
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        response[idx] = 0.0f;
        return;
    }

    float vx = sxx[idx];
    float vy = syy[idx];
    float vxy = sxy[idx];
    float det = vx * vy - vxy * vxy;
    float trace = vx + vy;
    response[idx] = det - harris_k * trace * trace;
}

static __global__ void nms_and_compact_kernel(const float* __restrict__ response,
                                              uint64_t* __restrict__ keys,
                                              Keypoint* __restrict__ cands,
                                              int* __restrict__ cand_count,
                                              int width, int height, float threshold, int max_candidates) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    const int margin = 15;
    if (x < margin || x >= width - margin || y < margin || y >= height - margin) return;

    float curr = response[y * width + x];
    if (curr <= threshold) return;

    bool is_max = true;
    for (int dy = -2; dy <= 2 && is_max; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float nbr = response[(y + dy) * width + (x + dx)];
            if (nbr > curr) {
                is_max = false;
                break;
            }
        }
    }

    if (is_max) {
        int slot = atomicAdd(cand_count, 1);
        if (slot < max_candidates) {
            keys[slot] = make_topk_key(curr, x, y, width);
            Keypoint kp;
            kp.x = static_cast<float>(x);
            kp.y = static_cast<float>(y);
            kp.response = curr;
            kp.angle = 0.0f;
            cands[slot] = kp;
        }
    }
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 3: Vector mô tả BRIEF-256 (V1)
// -----------------------------------------------------------------------------

static __global__ void brief_descriptor_kernel(const uint8_t* __restrict__ blur,
                                               const Keypoint* __restrict__ kpts,
                                               Descriptor* __restrict__ desc,
                                               int num_kpts, int width, int height,
                                               const int2* __restrict__ pattern) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_kpts) return;

    Keypoint kp = kpts[idx];
    int cx = static_cast<int>(roundf(kp.x));
    int cy = static_cast<int>(roundf(kp.y));

    Descriptor d;
    d.words[0] = 0;
    d.words[1] = 0;
    d.words[2] = 0;
    d.words[3] = 0;

    for (int bit = 0; bit < 256; ++bit) {
        int2 p1 = pattern[2 * bit];
        int2 p2 = pattern[2 * bit + 1];

        int x1 = max(0, min(cx + p1.x, width - 1));
        int y1 = max(0, min(cy + p1.y, height - 1));
        int x2 = max(0, min(cx + p2.x, width - 1));
        int y2 = max(0, min(cy + p2.y, height - 1));

        if (blur[y1 * width + x1] < blur[y2 * width + x2]) {
            d.words[bit / 64] |= (1ULL << (bit % 64));
        }
    }
    desc[idx] = d;
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 4: So khớp Hamming & Lowe's Ratio (V1)
// -----------------------------------------------------------------------------

static __global__ void match_hamming_kernel(const Descriptor* __restrict__ descA, int numA,
                                            const Descriptor* __restrict__ descB, int numB,
                                            int* __restrict__ best_idx_A,
                                            int* __restrict__ best_dist_A,
                                            float ratio_threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numA) return;

    Descriptor a = descA[i];
    int first = 257;
    int second = 257;
    int best_j = -1;

    for (int j = 0; j < numB; ++j) {
        Descriptor b = descB[j];
        int dist = __popcll(a.words[0] ^ b.words[0]) +
                   __popcll(a.words[1] ^ b.words[1]) +
                   __popcll(a.words[2] ^ b.words[2]) +
                   __popcll(a.words[3] ^ b.words[3]);

        if (dist < first) {
            second = first;
            first = dist;
            best_j = j;
        } else if (dist < second) {
            second = dist;
        }
    }

    if (first < ratio_threshold * static_cast<float>(second)) {
        best_idx_A[i] = best_j;
        best_dist_A[i] = first;
    } else {
        best_idx_A[i] = -1;
        best_dist_A[i] = 257;
    }
}

static __global__ void match_reverse_best_kernel(const Descriptor* __restrict__ descB, int numB,
                                                 const Descriptor* __restrict__ descA, int numA,
                                                 int* __restrict__ reverse_best_B) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= numB) return;

    Descriptor b = descB[j];
    int min_dist = 257;
    int best_i = -1;

    for (int i = 0; i < numA; ++i) {
        Descriptor a = descA[i];
        int dist = __popcll(a.words[0] ^ b.words[0]) +
                   __popcll(a.words[1] ^ b.words[1]) +
                   __popcll(a.words[2] ^ b.words[2]) +
                   __popcll(a.words[3] ^ b.words[3]);

        if (dist < min_dist) {
            min_dist = dist;
            best_i = i;
        }
    }
    reverse_best_B[j] = best_i;
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 6: Warp & Blend (V1)
// -----------------------------------------------------------------------------

__device__ inline float sample_bilinear_dev(const uint8_t* __restrict__ img,
                                            int width, int height,
                                            double x, double y, int c) {
    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float fx = static_cast<float>(x - x0);
    float fy = static_cast<float>(y - y0);

    float c00 = img[(y0 * width + x0) * 3 + c];
    float c10 = img[(y0 * width + x1) * 3 + c];
    float c01 = img[(y1 * width + x0) * 3 + c];
    float c11 = img[(y1 * width + x1) * 3 + c];

    float top = (1.0f - fx) * c00 + fx * c10;
    float bot = (1.0f - fx) * c01 + fx * c11;
    return (1.0f - fy) * top + fy * bot;
}

__device__ inline float border_distance_dev(double x, double y, int w, int h) {
    double dx = fmin(x, static_cast<double>(w - 1) - x);
    double dy = fmin(y, static_cast<double>(h - 1) - y);
    return static_cast<float>(fmin(dx, dy)) + 1.0f;
}

static __global__ void warp_and_blend_kernel(const uint8_t* __restrict__ imgA, int wA, int hA,
                                             const uint8_t* __restrict__ imgB, int wB, int hB,
                                             uint8_t* __restrict__ out, int canvas_w, int canvas_h,
                                             long long origin_x, long long origin_y,
                                             const double* __restrict__ H_inv, int blend_mode) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= canvas_w || dy >= canvas_h) return;

    double ax = static_cast<double>(origin_x + dx);
    double ay = static_cast<double>(origin_y + dy);

    bool in_a = (ax >= 0.0 && ax <= static_cast<double>(wA - 1) &&
                 ay >= 0.0 && ay <= static_cast<double>(hA - 1));

    double w = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
    double bound = fabs(H_inv[6] * ax) + fabs(H_inv[7] * ay) + fabs(H_inv[8]);
    bool in_b = false;
    double bx = 0.0, by = 0.0;

    if (isfinite(w) && bound > 0.0 && fabs(w) > 1e-12 * bound) {
        bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) / w;
        by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) / w;
        in_b = (bx >= 0.0 && bx <= static_cast<double>(wB - 1) &&
                by >= 0.0 && by <= static_cast<double>(hB - 1));
    }

    size_t out_idx = (static_cast<size_t>(dy) * canvas_w + dx) * 3;

    if (!in_a && !in_b) {
        out[out_idx] = 0;
        out[out_idx + 1] = 0;
        out[out_idx + 2] = 0;
        return;
    }

    float wa = 0.0f, wb = 0.0f;
    if (in_a) wa = (blend_mode == 1) ? 1.0f : border_distance_dev(ax, ay, wA, hA);
    if (in_b) wb = (blend_mode == 1) ? 1.0f : border_distance_dev(bx, by, wB, hB);

    float sum_w = wa + wb;

    for (int c = 0; c < 3; ++c) {
        float val = 0.0f;
        if (in_a) {
            val += wa * static_cast<float>(imgA[(static_cast<int>(ay) * wA + static_cast<int>(ax)) * 3 + c]);
        }
        if (in_b) {
            val += wb * sample_bilinear_dev(imgB, wB, hB, bx, by, c);
        }
        out[out_idx + c] = clamp_u8_dev(val / sum_w);
    }
}

// -----------------------------------------------------------------------------
// TỐI ƯU V2: Tiled Shared Memory Kernels cho Gauss và Sobel
// -----------------------------------------------------------------------------

#define TILE_W 16
#define TILE_H 16
#define HALO_R 2
#define SMEM_W (TILE_W + 2 * HALO_R) // 20
#define SMEM_H (TILE_H + 2 * HALO_R) // 20

static __global__ void gaussian_blur_tiled_horiz_kernel(const uint8_t* __restrict__ src,
                                                        float* __restrict__ dst,
                                                        int width, int height, GaussWeights5 gw) {
    __shared__ float s_data[TILE_H][SMEM_W];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    int sx_center = max(0, min(gx, width - 1));
    int sy_center = max(0, min(gy, height - 1));
    s_data[ty][tx + HALO_R] = static_cast<float>(src[sy_center * width + sx_center]);

    if (tx < HALO_R) {
        int left_gx = blockIdx.x * TILE_W - HALO_R + tx;
        int sx_left = max(0, min(left_gx, width - 1));
        s_data[ty][tx] = static_cast<float>(src[sy_center * width + sx_left]);
    }
    if (tx >= TILE_W - HALO_R) {
        int right_gx = blockIdx.x * TILE_W + TILE_W + (tx - (TILE_W - HALO_R));
        int sx_right = max(0, min(right_gx, width - 1));
        s_data[ty][tx + 2 * HALO_R] = static_cast<float>(src[sy_center * width + sx_right]);
    }

    __syncthreads();

    if (gx < width && gy < height) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            sum += gw.w[k + 2] * s_data[ty][tx + HALO_R + k];
        }
        dst[gy * width + gx] = sum;
    }
}

static __global__ void gaussian_blur_tiled_vert_kernel(const float* __restrict__ src,
                                                       uint8_t* __restrict__ dst,
                                                       int width, int height, GaussWeights5 gw) {
    __shared__ float s_data[SMEM_H][TILE_W];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    int sx_center = max(0, min(gx, width - 1));
    int sy_center = max(0, min(gy, height - 1));
    s_data[ty + HALO_R][tx] = src[sy_center * width + sx_center];

    if (ty < HALO_R) {
        int top_gy = blockIdx.y * TILE_H - HALO_R + ty;
        int sy_top = max(0, min(top_gy, height - 1));
        s_data[ty][tx] = src[sy_top * width + sx_center];
    }
    if (ty >= TILE_H - HALO_R) {
        int bot_gy = blockIdx.y * TILE_H + TILE_H + (ty - (TILE_H - HALO_R));
        int sy_bot = max(0, min(bot_gy, height - 1));
        s_data[ty + 2 * HALO_R][tx] = src[sy_bot * width + sx_center];
    }

    __syncthreads();

    if (gx < width && gy < height) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            sum += gw.w[k + 2] * s_data[ty + HALO_R + k][tx];
        }
        dst[gy * width + gx] = clamp_u8_dev(sum);
    }
}

__device__ inline float load_pixel_clamped(const uint8_t* __restrict__ gray, int x, int y, int width, int height) {
    x = max(0, min(x, width - 1));
    y = max(0, min(y, height - 1));
    return static_cast<float>(gray[y * width + x]);
}

static __global__ void sobel_tensor_tiled_kernel(const uint8_t* __restrict__ gray,
                                                 float* __restrict__ sxx,
                                                 float* __restrict__ syy,
                                                 float* __restrict__ sxy,
                                                 int width, int height) {
    __shared__ float s_tile[18][18];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * 16 + tx;
    int gy = blockIdx.y * 16 + ty;

    s_tile[ty + 1][tx + 1] = load_pixel_clamped(gray, gx, gy, width, height);

    if (tx == 0) s_tile[ty + 1][0] = load_pixel_clamped(gray, gx - 1, gy, width, height);
    if (tx == 15) s_tile[ty + 1][17] = load_pixel_clamped(gray, gx + 1, gy, width, height);
    if (ty == 0) s_tile[0][tx + 1] = load_pixel_clamped(gray, gx, gy - 1, width, height);
    if (ty == 15) s_tile[17][tx + 1] = load_pixel_clamped(gray, gx, gy + 1, width, height);

    if (tx == 0 && ty == 0) s_tile[0][0] = load_pixel_clamped(gray, gx - 1, gy - 1, width, height);
    if (tx == 15 && ty == 0) s_tile[0][17] = load_pixel_clamped(gray, gx + 1, gy - 1, width, height);
    if (tx == 0 && ty == 15) s_tile[17][0] = load_pixel_clamped(gray, gx - 1, gy + 1, width, height);
    if (tx == 15 && ty == 15) s_tile[17][17] = load_pixel_clamped(gray, gx + 1, gy + 1, width, height);

    __syncthreads();

    if (gx >= width || gy >= height) return;
    size_t idx = static_cast<size_t>(gy) * width + gx;

    if (gx < 1 || gx >= width - 1 || gy < 1 || gy >= height - 1) {
        sxx[idx] = 0.0f; syy[idx] = 0.0f; sxy[idx] = 0.0f;
        return;
    }

    int lx = tx + 1;
    int ly = ty + 1;

    float I_xm1_ym1 = s_tile[ly - 1][lx - 1];
    float I_xp1_ym1 = s_tile[ly - 1][lx + 1];
    float I_xm1_y0  = s_tile[ly][lx - 1];
    float I_xp1_y0  = s_tile[ly][lx + 1];
    float I_xm1_yp1 = s_tile[ly + 1][lx - 1];
    float I_xp1_yp1 = s_tile[ly + 1][lx + 1];

    float I_x0_ym1  = s_tile[ly - 1][lx];
    float I_x0_yp1  = s_tile[ly + 1][lx];

    float gx_val = -I_xm1_ym1 + I_xp1_ym1 - 2.0f * I_xm1_y0 + 2.0f * I_xp1_y0 - I_xm1_yp1 + I_xp1_yp1;
    float gy_val = -I_xm1_ym1 - 2.0f * I_x0_ym1 - I_xp1_ym1 + I_xm1_yp1 + 2.0f * I_x0_yp1 + I_xp1_yp1;

    sxx[idx] = gx_val * gx_val;
    syy[idx] = gy_val * gy_val;
    sxy[idx] = gx_val * gy_val;
}

} // namespace tricore

#endif // TRICORE_CUDA_AVAILABLE
