// File: cuda_kernels.cuh
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide (Internal Linkage Kernels)
// Mục đích: Định nghĩa toàn bộ các kernel CUDA (V1, V2) dùng chung với internal linkage (static __global__)
//           dùng internal linkage (static __global__) cho các bản V1, V2, V3

#pragma once

#include "common.h"
#include "cuda_utils.cuh"
#include <array>
#include <random>

#if TRICORE_CUDA_AVAILABLE

namespace tricore {

// Quản lý hằng số độc lập Translation Unit (Tránh xung đột Fatbinary trên CUDA)

inline void upload_cuda_constants(float /*blur_sigma*/, int /*patch_size*/) {
    // Giữ hàm này để tương thích ngược API mà không phụ thuộc static constant memory
}

// Hàm tiện ích trên thiết bị (Device Helpers)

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

// Stage 1: Grayscale & Gaussian Blur (V1)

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

// Stage 2: Sobel + Harris + NMS (V1)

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

// Stage 3: BRIEF-256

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

// Stage 4: Hamming matching & cross-check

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

static __global__ void filter_crosscheck_kernel(const int* __restrict__ best_idx_A,
                                                const int* __restrict__ best_dist_A,
                                                const int* __restrict__ reverse_best_B,
                                                int numA, bool cross_check,
                                                Match* __restrict__ out_matches,
                                                int* __restrict__ out_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numA) return;
    int bj = best_idx_A[i];
    if (bj >= 0 && (!cross_check || reverse_best_B[bj] == i)) {
        int slot = atomicAdd(out_count, 1);
        out_matches[slot] = Match(i, bj, static_cast<float>(best_dist_A[i]));
    }
}

// Stage 5: RANSAC & Normalized 4-point DLT

__device__ inline bool invert_3x3_dev(const double h[9], double inv[9]) {
    double scale = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(h[i])) return false;
        scale = fmax(scale, fabs(h[i]));
    }
    if (scale == 0.0) return false;
    double a[9], co[9];
    for (int i = 0; i < 9; ++i) a[i] = h[i] / scale;
    co[0] = a[4] * a[8] - a[5] * a[7]; co[1] = a[2] * a[7] - a[1] * a[8];
    co[2] = a[1] * a[5] - a[2] * a[4]; co[3] = a[5] * a[6] - a[3] * a[8];
    co[4] = a[0] * a[8] - a[2] * a[6]; co[5] = a[2] * a[3] - a[0] * a[5];
    co[6] = a[3] * a[7] - a[4] * a[6]; co[7] = a[1] * a[6] - a[0] * a[7];
    co[8] = a[0] * a[4] - a[1] * a[3];
    double det = a[0] * co[0] + a[1] * co[3] + a[2] * co[6];
    double bound = fabs(a[0] * a[4] * a[8]) + fabs(a[0] * a[5] * a[7])
                 + fabs(a[1] * a[3] * a[8]) + fabs(a[1] * a[5] * a[6])
                 + fabs(a[2] * a[3] * a[7]) + fabs(a[2] * a[4] * a[6]);
    if (!isfinite(det) || bound == 0.0 || fabs(det) <= 1e-12 * bound) return false;
    for (int i = 0; i < 9; ++i) {
        inv[i] = (co[i] / det) / scale;
        if (!isfinite(inv[i])) return false;
    }
    return true;
}

__device__ inline void mul_3x3_dev(const double a[9], const double b[9], double out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += a[3 * r + k] * b[3 * k + c];
            out[3 * r + c] = s;
        }
    }
}

__device__ inline bool normalize_4pt_dev(const Keypoint pts[4], double nx[4], double ny[4], double T[9]) {
    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (!isfinite(pts[i].x) || !isfinite(pts[i].y)) return false;
        cx += pts[i].x; cy += pts[i].y;
    }
    cx *= 0.25; cy *= 0.25;
    double dist = 0.0;
    for (int i = 0; i < 4; ++i) dist += hypot(pts[i].x - cx, pts[i].y - cy);
    dist *= 0.25;
    if (dist < 1e-12 || !isfinite(dist)) return false;
    double s = 1.4142135623730950488 / dist;
    T[0] = s;   T[1] = 0.0; T[2] = -s * cx;
    T[3] = 0.0; T[4] = s;   T[5] = -s * cy;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;
    for (int i = 0; i < 4; ++i) {
        nx[i] = s * (pts[i].x - cx);
        ny[i] = s * (pts[i].y - cy);
    }
    return true;
}

__device__ inline bool general_pos_4pt_dev(const double x[4], const double y[4]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int k = j + 1; k < 4; ++k) {
                double area = (x[j] - x[i]) * (y[k] - y[i]) - (y[j] - y[i]) * (x[k] - x[i]);
                if (fabs(area) < 1e-6) return false;
            }
        }
    }
    return true;
}

__device__ inline bool dlt_4pt_dev(const Keypoint ptsA[4], const Keypoint ptsB[4], double H_out[9]) {
    double ax[4], ay[4], bx[4], by[4], ta[9], tb[9];
    if (!normalize_4pt_dev(ptsA, ax, ay, ta) || !normalize_4pt_dev(ptsB, bx, by, tb)) return false;
    if (!general_pos_4pt_dev(ax, ay) || !general_pos_4pt_dev(bx, by)) return false;

    double ata[9][9];
    double vecs[9][9];
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            ata[r][c] = 0.0;
            vecs[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int i = 0; i < 4; ++i) {
        double x = bx[i], y = by[i], u = ax[i], v = ay[i];
        double r0[9] = {-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u};
        double r1[9] = {0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v};
        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                ata[r][c] += r0[r] * r0[c] + r1[r] * r1[c];
            }
        }
    }

    bool converged = false;
    for (int it = 0; it < 4096; ++it) {
        int p = 0, q = 1;
        double off = 0.0, scale = 0.0;
        for (int r = 0; r < 9; ++r) {
            scale = fmax(scale, fabs(ata[r][r]));
            for (int c = r + 1; c < 9; ++c) {
                if (fabs(ata[r][c]) > off) { off = fabs(ata[r][c]); p = r; q = c; }
            }
        }
        if (off <= 1e-13 * fmax(1.0, scale)) { converged = true; break; }
        double angle = 0.5 * atan2(2.0 * ata[p][q], ata[q][q] - ata[p][p]);
        double c = cos(angle), s = sin(angle);
        double app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                double kp = ata[k][p], kq = ata[k][q];
                ata[k][p] = ata[p][k] = c * kp - s * kq;
                ata[k][q] = ata[q][k] = s * kp + c * kq;
            }
            double vp = vecs[k][p], vq = vecs[k][q];
            vecs[k][p] = c * vp - s * vq;
            vecs[k][q] = s * vp + c * vq;
        }
        ata[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        ata[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        ata[p][q] = ata[q][p] = 0.0;
    }
    if (!converged) return false;

    int order[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (ata[order[j]][order[j]] < ata[order[i]][order[i]]) {
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    if (ata[order[1]][order[1]] <= 1e-10 * fmax(1.0, ata[order[8]][order[8]])) return false;

    double hn[9], inv_ta[9], tmp_h[9], cand[9];
    for (int i = 0; i < 9; ++i) hn[i] = vecs[i][order[0]];
    if (!invert_3x3_dev(ta, inv_ta)) return false;
    mul_3x3_dev(inv_ta, hn, tmp_h);
    mul_3x3_dev(tmp_h, tb, cand);

    double scale = 0.0;
    for (int i = 0; i < 9; ++i) scale = fmax(scale, fabs(cand[i]));
    if (!isfinite(scale) || scale == 0.0) return false;
    if (fabs(cand[8]) > 1e-12 * scale) scale = cand[8];
    for (int i = 0; i < 9; ++i) {
        cand[i] /= scale;
        if (!isfinite(cand[i])) return false;
    }
    double dummy_inv[9];
    if (!invert_3x3_dev(hn, dummy_inv)) return false;
    for (int i = 0; i < 9; ++i) H_out[i] = cand[i];
    return true;
}

__device__ inline double reproject_error_dev(const double H[9], const Keypoint& ptA, const Keypoint& ptB) {
    if (!isfinite(ptA.x) || !isfinite(ptA.y) || !isfinite(ptB.x) || !isfinite(ptB.y)) return 1e300;
    double z = H[6] * ptB.x + H[7] * ptB.y + H[8];
    double scale = fabs(H[6] * ptB.x) + fabs(H[7] * ptB.y) + fabs(H[8]);
    if (!isfinite(z) || fabs(z) <= 1e-12 * scale || scale == 0.0) return 1e300;
    double x = (H[0] * ptB.x + H[1] * ptB.y + H[2]) / z;
    double y = (H[3] * ptB.x + H[4] * ptB.y + H[5]) / z;
    double err = hypot(x - ptA.x, y - ptA.y);
    return isfinite(err) ? err : 1e300;
}

static __global__ void ransac_evaluate_kernel(const Keypoint* __restrict__ kptsA,
                                              const Keypoint* __restrict__ kptsB,
                                              const Match* __restrict__ matches,
                                              int num_matches,
                                              const int* __restrict__ samples,
                                              int num_iters,
                                              double inlier_thresh,
                                              double* __restrict__ cand_H,
                                              int* __restrict__ cand_inliers,
                                              double* __restrict__ cand_err) {
    int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= num_iters) return;

    Keypoint a[4], b[4];
    for (int j = 0; j < 4; ++j) {
        int m_idx = samples[iter * 4 + j];
        Match m = matches[m_idx];
        a[j] = kptsA[m.idxA];
        b[j] = kptsB[m.idxB];
    }

    double H[9];
    if (!dlt_4pt_dev(a, b, H)) {
        cand_inliers[iter] = 0;
        cand_err[iter] = 1e300;
        return;
    }

    int inl = 0;
    double err_sum = 0.0;
    for (int i = 0; i < num_matches; ++i) {
        Match m = matches[i];
        double e = reproject_error_dev(H, kptsA[m.idxA], kptsB[m.idxB]);
        if (e < inlier_thresh) {
            ++inl;
            err_sum += e * e;
        }
    }

    for (int i = 0; i < 9; ++i) cand_H[iter * 9 + i] = H[i];
    cand_inliers[iter] = inl;
    cand_err[iter] = err_sum;
}

inline bool fit_homography_npt_host(const std::vector<Keypoint>& ptsA,
                                    const std::vector<Keypoint>& ptsB,
                                    Homography& H) {
    const size_t n = ptsA.size();
    if (n < 4 || n != ptsB.size()) return false;
    auto norm_pts = [](const std::vector<Keypoint>& in, std::vector<double>& ox, std::vector<double>& oy, Homography& T) {
        double cx = 0.0, cy = 0.0;
        for (const auto& p : in) { cx += p.x; cy += p.y; }
        cx /= in.size(); cy /= in.size();
        double dist = 0.0;
        for (const auto& p : in) dist += std::hypot(p.x - cx, p.y - cy);
        dist /= in.size();
        if (dist < 1e-12 || !std::isfinite(dist)) return false;
        double s = std::sqrt(2.0) / dist;
        T = Homography::identity();
        T.h[0] = T.h[4] = s; T.h[2] = -s * cx; T.h[5] = -s * cy;
        ox.resize(in.size()); oy.resize(in.size());
        for (size_t i = 0; i < in.size(); ++i) { ox[i] = s * (in[i].x - cx); oy[i] = s * (in[i].y - cy); }
        return true;
    };
    std::vector<double> ax, ay, bx, by;
    Homography ta, tb;
    if (!norm_pts(ptsA, ax, ay, ta) || !norm_pts(ptsB, bx, by, tb)) return false;
    double ata[9][9] = {}, vectors[9][9] = {};
    for (int i = 0; i < 9; ++i) vectors[i][i] = 1.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = bx[i], y = by[i], u = ax[i], v = ay[i];
        const double rows[2][9] = {{-x, -y, -1, 0, 0, 0, u*x, u*y, u}, {0, 0, 0, -x, -y, -1, v*x, v*y, v}};
        for (const auto& row : rows) for (int r = 0; r < 9; ++r) for (int c = 0; c < 9; ++c) ata[r][c] += row[r] * row[c];
    }
    bool converged = false;
    for (int it = 0; it < 4096; ++it) {
        int p = 0, q = 1; double off = 0.0, scale = 0.0;
        for (int r = 0; r < 9; ++r) {
            scale = std::max(scale, std::abs(ata[r][r]));
            for (int c = r + 1; c < 9; ++c) if (std::abs(ata[r][c]) > off) { off = std::abs(ata[r][c]); p = r; q = c; }
        }
        if (off <= 1e-13 * std::max(1.0, scale)) { converged = true; break; }
        double angle = 0.5 * std::atan2(2.0 * ata[p][q], ata[q][q] - ata[p][p]);
        double c = std::cos(angle), s = std::sin(angle), app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                double kp = ata[k][p], kq = ata[k][q];
                ata[k][p] = ata[p][k] = c * kp - s * kq;
                ata[k][q] = ata[q][k] = s * kp + c * kq;
            }
            double vp = vectors[k][p], vq = vectors[k][q];
            vectors[k][p] = c * vp - s * vq; vectors[k][q] = s * vp + c * vq;
        }
        ata[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
        ata[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
        ata[p][q] = ata[q][p] = 0.0;
    }
    if (!converged) return false;
    std::array<int, 9> order{{0,1,2,3,4,5,6,7,8}};
    std::sort(order.begin(), order.end(), [&](int i, int j) { return ata[i][i] < ata[j][j]; });
    if (ata[order[1]][order[1]] <= 1e-10 * std::max(1.0, ata[order[8]][order[8]])) return false;
    Homography hn, inv_ta;
    for (int i = 0; i < 9; ++i) hn.h[i] = vectors[i][order[0]];
    if (!ta.inverse(inv_ta)) return false;
    auto mul = [](const Homography& a, const Homography& b) {
        Homography res;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
            res.h[3*r+c] = 0.0;
            for (int k = 0; k < 3; ++k) res.h[3*r+c] += a.h[3*r+k] * b.h[3*k+c];
        }
        return res;
    };
    Homography cand = mul(mul(inv_ta, hn), tb);
    double scale = 0.0;
    for (double v : cand.h) scale = std::max(scale, std::abs(v));
    if (!std::isfinite(scale) || scale == 0.0) return false;
    if (std::abs(cand.h[8]) > 1e-12 * scale) scale = cand.h[8];
    for (double& v : cand.h) { v /= scale; if (!std::isfinite(v)) return false; }
    Homography dummy_inv;
    if (!hn.inverse(dummy_inv)) return false;
    H = cand;
    return true;
}

inline bool run_gpu_stage5_ransac(const Keypoint* d_kptsA, const Keypoint* d_kptsB,
                                  const std::vector<Keypoint>& kptsA,
                                  const std::vector<Keypoint>& kptsB,
                                  const std::vector<Match>& matches,
                                  Homography& best_H,
                                  std::vector<int>& inlier_indices,
                                  const Params& params) {
    best_H = Homography::identity();
    inlier_indices.clear();
    const int num_matches = static_cast<int>(matches.size());
    if (num_matches < 4 || params.ransac_iterations <= 0) return false;

    const int num_iters = params.ransac_iterations;
    std::vector<int> h_samples(static_cast<size_t>(num_iters) * 4);
    std::mt19937 rng(0x54524943u);
    std::uniform_int_distribution<int> pick(0, num_matches - 1);
    for (int it = 0; it < num_iters; ++it) {
        int s[4];
        for (int j = 0; j < 4; ++j) {
            bool dup;
            do {
                s[j] = pick(rng);
                dup = false;
                for (int k = 0; k < j; ++k) if (s[k] == s[j]) dup = true;
            } while (dup);
            h_samples[it * 4 + j] = s[j];
        }
    }

    Match* d_matches = nullptr;
    int* d_samples = nullptr;
    double* d_cand_H = nullptr;
    int* d_cand_inliers = nullptr;
    double* d_cand_err = nullptr;
    CUDA_CHECK(cudaMalloc(&d_matches, num_matches * sizeof(Match)));
    CUDA_CHECK(cudaMalloc(&d_samples, h_samples.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_H, static_cast<size_t>(num_iters) * 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cand_inliers, num_iters * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_err, num_iters * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_matches, matches.data(), num_matches * sizeof(Match), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_samples, h_samples.data(), h_samples.size() * sizeof(int), cudaMemcpyHostToDevice));

    int blk = 64;
    int grd = (num_iters + blk - 1) / blk;
    ransac_evaluate_kernel<<<grd, blk>>>(d_kptsA, d_kptsB, d_matches, num_matches,
                                         d_samples, num_iters, params.ransac_inlier_thresh,
                                         d_cand_H, d_cand_inliers, d_cand_err);

    std::vector<int> h_cand_inliers(num_iters);
    std::vector<double> h_cand_err(num_iters);
    CUDA_CHECK(cudaMemcpy(h_cand_inliers.data(), d_cand_inliers, num_iters * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cand_err.data(), d_cand_err, num_iters * sizeof(double), cudaMemcpyDeviceToHost));

    // Phát lại logic dừng sớm & tie-break của V0
    int limit = num_iters;
    int best_iter = -1;
    int best_inl = 0;
    double best_err = std::numeric_limits<double>::infinity();
    for (int it = 0; it < limit; ++it) {
        int inl = h_cand_inliers[it];
        double err = h_cand_err[it];
        if (inl < 4) continue;
        if (inl > best_inl || (inl == best_inl && err < best_err)) {
            best_inl = inl;
            best_err = err;
            best_iter = it;
            double ratio = static_cast<double>(best_inl) / num_matches;
            double miss = 1.0 - std::pow(ratio, 4);
            if (miss <= 0.0) limit = it + 1;
            else {
                double needed = std::ceil(std::log1p(-params.ransac_confidence) / std::log(miss));
                if (std::isfinite(needed) && needed < limit)
                    limit = std::max(it + 1, static_cast<int>(needed));
            }
        }
    }

    if (best_iter >= 0) {
        CUDA_CHECK(cudaMemcpy(best_H.h, d_cand_H + best_iter * 9, 9 * sizeof(double), cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaFree(d_matches));
    CUDA_CHECK(cudaFree(d_samples));
    CUDA_CHECK(cudaFree(d_cand_H));
    CUDA_CHECK(cudaFree(d_cand_inliers));
    CUDA_CHECK(cudaFree(d_cand_err));

    if (best_iter < 0) return false;

    auto score_host = [&](const Homography& H_test, std::vector<int>& out_inl) {
        out_inl.clear();
        double err_sum = 0.0;
        for (int i = 0; i < num_matches; ++i) {
            const auto& m = matches[i];
            const auto& ptA = kptsA[m.idxA];
            const auto& ptB = kptsB[m.idxB];
            double z = H_test.h[6] * ptB.x + H_test.h[7] * ptB.y + H_test.h[8];
            double sc = std::abs(H_test.h[6] * ptB.x) + std::abs(H_test.h[7] * ptB.y) + std::abs(H_test.h[8]);
            if (!std::isfinite(z) || std::abs(z) <= 1e-12 * sc || sc == 0.0) continue;
            double x = (H_test.h[0] * ptB.x + H_test.h[1] * ptB.y + H_test.h[2]) / z;
            double y = (H_test.h[3] * ptB.x + H_test.h[4] * ptB.y + H_test.h[5]) / z;
            double e = std::hypot(x - ptA.x, y - ptA.y);
            if (std::isfinite(e) && e < params.ransac_inlier_thresh) {
                out_inl.push_back(i);
                err_sum += e * e;
            }
        }
        return err_sum;
    };

    best_err = score_host(best_H, inlier_indices);
    std::vector<int> cand_inl;
    for (int pass = 0; pass < 5; ++pass) {
        std::vector<Keypoint> a, b;
        a.reserve(inlier_indices.size()); b.reserve(inlier_indices.size());
        for (int idx : inlier_indices) {
            a.push_back(kptsA[matches[idx].idxA]);
            b.push_back(kptsB[matches[idx].idxB]);
        }
        Homography refined;
        if (!fit_homography_npt_host(a, b, refined)) break;
        double err = score_host(refined, cand_inl);
        if (cand_inl.size() < inlier_indices.size()
            || (cand_inl.size() == inlier_indices.size() && err >= best_err)) break;
        best_H = refined;
        inlier_indices = cand_inl;
        best_err = err;
    }
    return inlier_indices.size() >= 4;
}

struct MatchIdxALess {
    __host__ __device__ bool operator()(const Match& a, const Match& b) const {
        return a.idxA < b.idxA;
    }
};

__device__ inline bool fit_homography_npt_dev(const Keypoint* __restrict__ kptsA,
                                              const Keypoint* __restrict__ kptsB,
                                              const Match* __restrict__ matches,
                                              const int* __restrict__ inl_idx,
                                              int n,
                                              double H_out[9]) {
    if (n < 4) return false;
    auto norm_side = [&](bool useA, double& cx, double& cy, double& s, double T[9]) -> bool {
        cx = 0.0; cy = 0.0;
        for (int i = 0; i < n; ++i) {
            const Keypoint& p = useA ? kptsA[matches[inl_idx[i]].idxA] : kptsB[matches[inl_idx[i]].idxB];
            if (!isfinite(p.x) || !isfinite(p.y)) return false;
            cx += p.x; cy += p.y;
        }
        cx /= n; cy /= n;
        double dist = 0.0;
        for (int i = 0; i < n; ++i) {
            const Keypoint& p = useA ? kptsA[matches[inl_idx[i]].idxA] : kptsB[matches[inl_idx[i]].idxB];
            dist += hypot(p.x - cx, p.y - cy);
        }
        dist /= n;
        if (dist < 1e-12 || !isfinite(dist)) return false;
        s = 1.4142135623730950488 / dist;
        T[0] = s;   T[1] = 0.0; T[2] = -s * cx;
        T[3] = 0.0; T[4] = s;   T[5] = -s * cy;
        T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;
        return true;
    };

    double cax, cay, sa, cbx, cby, sb, ta[9], tb[9];
    if (!norm_side(true, cax, cay, sa, ta) || !norm_side(false, cbx, cby, sb, tb)) return false;

    double ata[9][9], vecs[9][9];
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            ata[r][c] = 0.0;
            vecs[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int i = 0; i < n; ++i) {
        const Match& m = matches[inl_idx[i]];
        double u = sa * (kptsA[m.idxA].x - cax);
        double v = sa * (kptsA[m.idxA].y - cay);
        double x = sb * (kptsB[m.idxB].x - cbx);
        double y = sb * (kptsB[m.idxB].y - cby);
        double r0[9] = {-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u};
        double r1[9] = {0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v};
        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                ata[r][c] += r0[r] * r0[c] + r1[r] * r1[c];
            }
        }
    }

    bool converged = false;
    for (int it = 0; it < 4096; ++it) {
        int p = 0, q = 1;
        double off = 0.0, scale = 0.0;
        for (int r = 0; r < 9; ++r) {
            scale = fmax(scale, fabs(ata[r][r]));
            for (int c = r + 1; c < 9; ++c) {
                if (fabs(ata[r][c]) > off) { off = fabs(ata[r][c]); p = r; q = c; }
            }
        }
        if (off <= 1e-13 * fmax(1.0, scale)) { converged = true; break; }
        double angle = 0.5 * atan2(2.0 * ata[p][q], ata[q][q] - ata[p][p]);
        double c = cos(angle), s = sin(angle);
        double app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                double kp = ata[k][p], kq = ata[k][q];
                ata[k][p] = ata[p][k] = c * kp - s * kq;
                ata[k][q] = ata[q][k] = s * kp + c * kq;
            }
            double vp = vecs[k][p], vq = vecs[k][q];
            vecs[k][p] = c * vp - s * vq;
            vecs[k][q] = s * vp + c * vq;
        }
        ata[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        ata[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        ata[p][q] = ata[q][p] = 0.0;
    }
    if (!converged) return false;

    int order[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (ata[order[j]][order[j]] < ata[order[i]][order[i]]) {
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    if (ata[order[1]][order[1]] <= 1e-10 * fmax(1.0, ata[order[8]][order[8]])) return false;

    double hn[9], inv_ta[9], tmp_h[9], cand[9];
    for (int i = 0; i < 9; ++i) hn[i] = vecs[i][order[0]];
    if (!invert_3x3_dev(ta, inv_ta)) return false;
    mul_3x3_dev(inv_ta, hn, tmp_h);
    mul_3x3_dev(tmp_h, tb, cand);

    double scale = 0.0;
    for (int i = 0; i < 9; ++i) scale = fmax(scale, fabs(cand[i]));
    if (!isfinite(scale) || scale == 0.0) return false;
    if (fabs(cand[8]) > 1e-12 * scale) scale = cand[8];
    for (int i = 0; i < 9; ++i) {
        cand[i] /= scale;
        if (!isfinite(cand[i])) return false;
    }
    double dummy_inv[9];
    if (!invert_3x3_dev(hn, dummy_inv)) return false;
    for (int i = 0; i < 9; ++i) H_out[i] = cand[i];
    return true;
}

static __global__ void ransac_select_and_refine_kernel(const Keypoint* __restrict__ kptsA,
                                                       const Keypoint* __restrict__ kptsB,
                                                       const Match* __restrict__ matches,
                                                       int num_matches,
                                                       const double* __restrict__ cand_H,
                                                       const int* __restrict__ cand_inliers,
                                                       const double* __restrict__ cand_err,
                                                       int num_iters,
                                                       double inlier_thresh,
                                                       double confidence,
                                                       int* __restrict__ inl_buf,
                                                       int* __restrict__ cand_inl_buf,
                                                       double* __restrict__ out_H,
                                                       int* __restrict__ out_inl_count) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int limit = num_iters;
    int best_iter = -1;
    int best_inl = 0;
    double best_err = 1e300;
    for (int it = 0; it < limit; ++it) {
        int inl = cand_inliers[it];
        double err = cand_err[it];
        if (inl < 4) continue;
        if (inl > best_inl || (inl == best_inl && err < best_err)) {
            best_inl = inl;
            best_err = err;
            best_iter = it;
            double ratio = static_cast<double>(best_inl) / num_matches;
            double miss = 1.0 - pow(ratio, 4.0);
            if (miss <= 0.0) limit = it + 1;
            else {
                double needed = ceil(log1p(-confidence) / log(miss));
                if (isfinite(needed) && needed < limit) {
                    int n_lim = static_cast<int>(needed);
                    limit = (it + 1 > n_lim) ? (it + 1) : n_lim;
                }
            }
        }
    }

    if (best_iter < 0) {
        *out_inl_count = 0;
        return;
    }

    double H_cur[9];
    for (int i = 0; i < 9; ++i) H_cur[i] = cand_H[best_iter * 9 + i];

    auto score_dev = [&](const double H_test[9], int* buf, int& out_cnt) -> double {
        out_cnt = 0;
        double err_sum = 0.0;
        for (int i = 0; i < num_matches; ++i) {
            Match m = matches[i];
            double e = reproject_error_dev(H_test, kptsA[m.idxA], kptsB[m.idxB]);
            if (e < inlier_thresh) {
                buf[out_cnt++] = i;
                err_sum += e * e;
            }
        }
        return err_sum;
    };

    int cur_cnt = 0;
    best_err = score_dev(H_cur, inl_buf, cur_cnt);

    for (int pass = 0; pass < 5; ++pass) {
        double H_ref[9];
        if (!fit_homography_npt_dev(kptsA, kptsB, matches, inl_buf, cur_cnt, H_ref)) break;
        int new_cnt = 0;
        double new_err = score_dev(H_ref, cand_inl_buf, new_cnt);
        if (new_cnt < cur_cnt || (new_cnt == cur_cnt && new_err >= best_err)) break;
        for (int i = 0; i < 9; ++i) H_cur[i] = H_ref[i];
        for (int i = 0; i < new_cnt; ++i) inl_buf[i] = cand_inl_buf[i];
        cur_cnt = new_cnt;
        best_err = new_err;
    }

    for (int i = 0; i < 9; ++i) out_H[i] = H_cur[i];
    *out_inl_count = cur_cnt;
}

inline bool run_gpu_stage5_ransac_device(const Keypoint* d_kptsA,
                                         const Keypoint* d_kptsB,
                                         const Match* d_matches,
                                         int num_matches,
                                         Homography& best_H,
                                         std::vector<int>* out_inliers_opt,
                                         const Params& params) {
    best_H = Homography::identity();
    if (out_inliers_opt) out_inliers_opt->clear();
    if (num_matches < 4 || params.ransac_iterations <= 0) return false;

    const int num_iters = params.ransac_iterations;
    std::vector<int> h_samples(static_cast<size_t>(num_iters) * 4);
    std::mt19937 rng(0x54524943u);
    std::uniform_int_distribution<int> pick(0, num_matches - 1);
    for (int it = 0; it < num_iters; ++it) {
        int s[4];
        for (int j = 0; j < 4; ++j) {
            bool dup;
            do {
                s[j] = pick(rng);
                dup = false;
                for (int k = 0; k < j; ++k) if (s[k] == s[j]) dup = true;
            } while (dup);
            h_samples[it * 4 + j] = s[j];
        }
    }

    int *d_samples = nullptr, *d_cand_inliers = nullptr, *d_inl_buf = nullptr, *d_cand_inl_buf = nullptr, *d_out_inl_count = nullptr;
    double *d_cand_H = nullptr, *d_cand_err = nullptr, *d_out_H = nullptr;
    CUDA_CHECK(cudaMalloc(&d_samples, h_samples.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_H, static_cast<size_t>(num_iters) * 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cand_inliers, num_iters * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_err, num_iters * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_inl_buf, num_matches * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_inl_buf, num_matches * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out_H, 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_inl_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_samples, h_samples.data(), h_samples.size() * sizeof(int), cudaMemcpyHostToDevice));

    int blk = 64;
    int grd = (num_iters + blk - 1) / blk;
    ransac_evaluate_kernel<<<grd, blk>>>(d_kptsA, d_kptsB, d_matches, num_matches,
                                         d_samples, num_iters, params.ransac_inlier_thresh,
                                         d_cand_H, d_cand_inliers, d_cand_err);

    ransac_select_and_refine_kernel<<<1, 1>>>(d_kptsA, d_kptsB, d_matches, num_matches,
                                              d_cand_H, d_cand_inliers, d_cand_err,
                                              num_iters, params.ransac_inlier_thresh, params.ransac_confidence,
                                              d_inl_buf, d_cand_inl_buf, d_out_H, d_out_inl_count);

    int inl_count = 0;
    CUDA_CHECK(cudaMemcpy(&inl_count, d_out_inl_count, sizeof(int), cudaMemcpyDeviceToHost));
    if (inl_count >= 4) {
        CUDA_CHECK(cudaMemcpy(best_H.h, d_out_H, 9 * sizeof(double), cudaMemcpyDeviceToHost));
        if (out_inliers_opt) {
            out_inliers_opt->resize(inl_count);
            CUDA_CHECK(cudaMemcpy(out_inliers_opt->data(), d_inl_buf, inl_count * sizeof(int), cudaMemcpyDeviceToHost));
        }
    }

    CUDA_CHECK(cudaFree(d_samples));
    CUDA_CHECK(cudaFree(d_cand_H));
    CUDA_CHECK(cudaFree(d_cand_inliers));
    CUDA_CHECK(cudaFree(d_cand_err));
    CUDA_CHECK(cudaFree(d_inl_buf));
    CUDA_CHECK(cudaFree(d_cand_inl_buf));
    CUDA_CHECK(cudaFree(d_out_H));
    CUDA_CHECK(cudaFree(d_out_inl_count));

    return inl_count >= 4;
}

// Stage 6: Warp & Blend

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
                                             const double* __restrict__ H_inv, int blend_mode,
                                             bool cylindrical = false, double focal_px = 0.0,
                                             double cx = 0.0, double cy = 0.0) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= canvas_w || dy >= canvas_h) return;

    double ax = static_cast<double>(origin_x + dx);
    double ay = static_cast<double>(origin_y + dy);
    size_t out_idx = (static_cast<size_t>(dy) * canvas_w + dx) * 3;

    if (cylindrical) {
        double theta = (ax - cx) / focal_px;
        if (fabs(theta) >= 1.57079632679489661923) {
            out[out_idx] = 0; out[out_idx + 1] = 0; out[out_idx + 2] = 0;
            return;
        }
        ax = cx + focal_px * tan(theta);
        ay = cy + (ay - cy) / cos(theta);
    }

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
            float pixA = cylindrical
                ? sample_bilinear_dev(imgA, wA, hA, ax, ay, c)
                : static_cast<float>(imgA[(static_cast<int>(ay) * wA + static_cast<int>(ax)) * 3 + c]);
            val += wa * pixA;
        }
        if (in_b) {
            val += wb * sample_bilinear_dev(imgB, wB, hB, bx, by, c);
        }
        out[out_idx + c] = clamp_u8_dev(val / sum_w);
    }
}

// V2: Tiled Shared Memory kernels (Gauss & Sobel)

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
