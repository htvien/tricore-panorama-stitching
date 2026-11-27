// File: cuda_kernels.cuh
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA C Programming Guide (Internal Linkage Kernels)
// Mục đích: Định nghĩa toàn bộ các kernel CUDA (V1, V2, V3) dùng chung với internal linkage (static __global__)
//           giúp tránh lỗi liên kết extern và bảo đảm tương thích tối đa trên mọi phiên bản nvcc

#pragma once

#include "common.h"
#include "cuda_utils.cuh"
#include "v0_stages.h"
#include <random>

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

static constexpr int kMaxGpuBlurRadius = 32;

struct GaussWeightsVar {
    int radius = 0;
    float w[2 * kMaxGpuBlurRadius + 1]{};
};

inline GaussWeightsVar compute_gauss_weights_var(float blur_sigma, int blur_radius) {
    GaussWeightsVar gw{};
    int r = std::max(1, std::min(blur_radius, kMaxGpuBlurRadius));
    gw.radius = r;
    float sum = 0.0f;
    float inv_two_sigma2 = 1.0f / (2.0f * blur_sigma * blur_sigma);
    for (int i = -r; i <= r; ++i) {
        float weight = std::exp(-static_cast<float>(i * i) * inv_two_sigma2);
        gw.w[i + r] = weight;
        sum += weight;
    }
    for (int i = 0; i <= 2 * r; ++i) {
        gw.w[i] /= sum;
    }
    return gw;
}

static __global__ void gaussian_blur_var_horiz_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                                      int width, int height, GaussWeightsVar gw) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    int r = gw.radius;
    for (int k = -r; k <= r; ++k) {
        int sx = max(0, min(x + k, width - 1));
        sum += gw.w[k + r] * static_cast<float>(src[static_cast<size_t>(y) * width + sx]);
    }
    dst[static_cast<size_t>(y) * width + x] = sum;
}

static __global__ void gaussian_blur_var_vert_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst,
                                                     int width, int height, GaussWeightsVar gw) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    int r = gw.radius;
    for (int k = -r; k <= r; ++k) {
        int sy = max(0, min(y + k, height - 1));
        sum += gw.w[k + r] * src[static_cast<size_t>(sy) * width + x];
    }
    dst[static_cast<size_t>(y) * width + x] = clamp_u8_dev(sum);
}

inline int compute_max_nms_candidates(size_t num_pixels) {
    size_t scaled = std::max<size_t>(65536, num_pixels / 4);
    scaled = std::min<size_t>(scaled, 4000000);
    return static_cast<int>(scaled);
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
                                              int width, int height, float threshold,
                                              int max_candidates, int nms_radius, int margin) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < margin || x >= width - margin || y < margin || y >= height - margin) return;

    float curr = response[y * width + x];
    if (curr <= threshold) return;

    bool is_max = true;
    for (int dy = -nms_radius; dy <= nms_radius && is_max; ++dy) {
        for (int dx = -nms_radius; dx <= nms_radius; ++dx) {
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
                                               const int2* __restrict__ pattern, int bit_count) {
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

    for (int bit = 0; bit < bit_count; ++bit) {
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
// GIAI ĐOẠN 4: So khớp Hamming & Lowe's Ratio (V1: Global Memory)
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
// GIAI ĐOẠN 5: Ước lượng Homography RANSAC trên GPU (Khớp tuyệt đối V0 CPU)
// Tham khảo: Hartley & Zisserman (2004), Normalized 4-Point DLT + Jacobi 9x9
// -----------------------------------------------------------------------------

__device__ inline bool normalize_4pt_dev(const double px[4], const double py[4],
                                         double nx[4], double ny[4], double T[9]) {
    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (!isfinite(px[i]) || !isfinite(py[i])) return false;
        cx += px[i];
        cy += py[i];
    }
    cx *= 0.25;
    cy *= 0.25;

    double dist = 0.0;
    for (int i = 0; i < 4; ++i) {
        dist += hypot(px[i] - cx, py[i] - cy);
    }
    dist *= 0.25;
    if (dist < 1e-12 || !isfinite(dist)) return false;

    double s = 1.4142135623730950488 / dist; // sqrt(2.0) / dist
    for (int i = 0; i < 9; ++i) T[i] = 0.0;
    T[0] = s; T[4] = s; T[8] = 1.0;
    T[2] = -s * cx;
    T[5] = -s * cy;

    for (int i = 0; i < 4; ++i) {
        nx[i] = s * (px[i] - cx);
        ny[i] = s * (py[i] - cy);
    }
    return true;
}

__device__ inline bool general_position_4pt_dev(const double px[4], const double py[4]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int k = j + 1; k < 4; ++k) {
                double area = (px[j] - px[i]) * (py[k] - py[i]) -
                              (py[j] - py[i]) * (px[k] - px[i]);
                if (fabs(area) < 1e-6) return false;
            }
        }
    }
    return true;
}

__device__ inline bool invert3x3_dev(const double h[9], double inv[9]) {
    double scale = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(h[i])) return false;
        scale = fmax(scale, fabs(h[i]));
    }
    if (scale == 0.0) return false;

    double a[9], co[9];
    for (int i = 0; i < 9; ++i) a[i] = h[i] / scale;

    co[0] = a[4]*a[8] - a[5]*a[7]; co[1] = a[2]*a[7] - a[1]*a[8]; co[2] = a[1]*a[5] - a[2]*a[4];
    co[3] = a[5]*a[6] - a[3]*a[8]; co[4] = a[0]*a[8] - a[2]*a[6]; co[5] = a[2]*a[3] - a[0]*a[5];
    co[6] = a[3]*a[7] - a[4]*a[6]; co[7] = a[1]*a[6] - a[0]*a[7]; co[8] = a[0]*a[4] - a[1]*a[3];

    double det = a[0]*co[0] + a[1]*co[3] + a[2]*co[6];
    double bound = fabs(a[0]*a[4]*a[8]) + fabs(a[0]*a[5]*a[7]) +
                   fabs(a[1]*a[3]*a[8]) + fabs(a[1]*a[5]*a[6]) +
                   fabs(a[2]*a[3]*a[7]) + fabs(a[2]*a[4]*a[6]);
    if (!isfinite(det) || bound == 0.0 || fabs(det) <= 1e-12 * bound) return false;

    for (int i = 0; i < 9; ++i) {
        inv[i] = (co[i] / det) / scale;
        if (!isfinite(inv[i])) return false;
    }
    return true;
}

__device__ inline void matmul3x3_dev(const double a[9], const double b[9], double out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += a[3*r + k] * b[3*k + c];
            out[3*r + c] = s;
        }
    }
}

__device__ inline bool dlt_4pt_dev(const double ax[4], const double ay[4],
                                   const double bx[4], const double by[4],
                                   double H_out[9]) {
    double nax[4], nay[4], nbx[4], nby[4];
    double ta[9], tb[9];
    if (!normalize_4pt_dev(ax, ay, nax, nay, ta) ||
        !normalize_4pt_dev(bx, by, nbx, nby, tb)) return false;

    if (!general_position_4pt_dev(nax, nay) ||
        !general_position_4pt_dev(nbx, nby)) return false;

    double ata[9][9];
    double vectors[9][9];
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            ata[r][c] = 0.0;
            vectors[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int i = 0; i < 4; ++i) {
        double x = nbx[i], y = nby[i], u = nax[i], v = nay[i];
        double row0[9] = {-x, -y, -1.0, 0.0, 0.0, 0.0, u*x, u*y, u};
        double row1[9] = {0.0, 0.0, 0.0, -x, -y, -1.0, v*x, v*y, v};
        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                ata[r][c] += row0[r] * row0[c] + row1[r] * row1[c];
            }
        }
    }

    bool converged = false;
    for (int iter = 0; iter < 4096; ++iter) {
        int p = 0, q = 1;
        double off = 0.0, scale = 0.0;
        for (int r = 0; r < 9; ++r) {
            scale = fmax(scale, fabs(ata[r][r]));
            for (int c = r + 1; c < 9; ++c) {
                if (fabs(ata[r][c]) > off) {
                    off = fabs(ata[r][c]);
                    p = r; q = c;
                }
            }
        }
        if (off <= 1e-13 * fmax(1.0, scale)) {
            converged = true;
            break;
        }
        double angle = 0.5 * atan2(2.0 * ata[p][q], ata[q][q] - ata[p][p]);
        double c = cos(angle), s = sin(angle);
        double app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                double kp = ata[k][p], kq = ata[k][q];
                ata[k][p] = ata[p][k] = c * kp - s * kq;
                ata[k][q] = ata[q][k] = s * kp + c * kq;
            }
            double vp = vectors[k][p], vq = vectors[k][q];
            vectors[k][p] = c * vp - s * vq;
            vectors[k][q] = s * vp + c * vq;
        }
        ata[p][p] = c*c*app - 2.0*s*c*apq + s*s*aqq;
        ata[q][q] = s*s*app + 2.0*s*c*apq + c*c*aqq;
        ata[p][q] = ata[q][p] = 0.0;
    }
    if (!converged) return false;

    int order[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (ata[order[j]][order[j]] < ata[order[i]][order[i]]) {
                int tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    if (ata[order[1]][order[1]] <= 1e-10 * fmax(1.0, ata[order[8]][order[8]])) return false;

    double hn[9], inv_ta[9], tmp[9], cand[9];
    for (int i = 0; i < 9; ++i) hn[i] = vectors[i][order[0]];
    if (!invert3x3_dev(ta, inv_ta)) return false;

    matmul3x3_dev(inv_ta, hn, tmp);
    matmul3x3_dev(tmp, tb, cand);

    double scale = 0.0;
    for (int i = 0; i < 9; ++i) scale = fmax(scale, fabs(cand[i]));
    if (!isfinite(scale) || scale == 0.0) return false;
    if (fabs(cand[8]) > 1e-12 * scale) scale = cand[8];

    for (int i = 0; i < 9; ++i) {
        cand[i] /= scale;
        if (!isfinite(cand[i])) return false;
    }

    double inv_hn[9];
    if (!invert3x3_dev(hn, inv_hn)) return false;

    for (int i = 0; i < 9; ++i) H_out[i] = cand[i];
    return true;
}

static __global__ void ransac_hypotheses_kernel(const Keypoint* __restrict__ kptsA,
                                                const Keypoint* __restrict__ kptsB,
                                                const Match* __restrict__ matches,
                                                int num_matches,
                                                const int4* __restrict__ samples,
                                                int num_iterations,
                                                double inlier_thresh,
                                                int* __restrict__ out_inliers,
                                                double* __restrict__ out_errors,
                                                double* __restrict__ out_H) {
    int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= num_iterations) return;

    int4 s = samples[iter];
    int idx[4] = {s.x, s.y, s.z, s.w};

    double ax[4], ay[4], bx[4], by[4];
    for (int j = 0; j < 4; ++j) {
        Match m = matches[idx[j]];
        ax[j] = static_cast<double>(kptsA[m.idxA].x);
        ay[j] = static_cast<double>(kptsA[m.idxA].y);
        bx[j] = static_cast<double>(kptsB[m.idxB].x);
        by[j] = static_cast<double>(kptsB[m.idxB].y);
    }

    double H[9];
    if (!dlt_4pt_dev(ax, ay, bx, by, H)) {
        out_inliers[iter] = 0;
        out_errors[iter] = 1e30;
        return;
    }

    int count = 0;
    double err_sum = 0.0;
    for (int i = 0; i < num_matches; ++i) {
        Match m = matches[i];
        double pxA = static_cast<double>(kptsA[m.idxA].x);
        double pyA = static_cast<double>(kptsA[m.idxA].y);
        double pxB = static_cast<double>(kptsB[m.idxB].x);
        double pyB = static_cast<double>(kptsB[m.idxB].y);

        double z = H[6] * pxB + H[7] * pyB + H[8];
        double sc = fabs(H[6] * pxB) + fabs(H[7] * pyB) + fabs(H[8]);
        if (!isfinite(z) || sc == 0.0 || fabs(z) <= 1e-12 * sc) continue;

        double rx = (H[0] * pxB + H[1] * pyB + H[2]) / z;
        double ry = (H[3] * pxB + H[4] * pyB + H[5]) / z;
        double e = hypot(rx - pxA, ry - pyA);
        if (isfinite(e) && e < inlier_thresh) {
            count++;
            err_sum += e * e;
        }
    }

    out_inliers[iter] = count;
    out_errors[iter] = err_sum;
    for (int i = 0; i < 9; ++i) {
        out_H[iter * 9 + i] = H[i];
    }
}

/**
 * @brief Điều phối RANSAC trên GPU:
 *  1. Sinh mẫu từ RNG seed 0x54524943u giống V0.
 *  2. Chạy kernel đánh giá đồng thời 2000 giả thuyết trên GPU.
 *  3. Phát lại đúng quy tắc dừng sớm (confidence 0.99) của V0 để chọn mô hình tốt nhất.
 *  4. Tinh chỉnh trên toàn bộ tập Inlier.
 */
inline bool estimate_homography_ransac_gpu(
    const std::vector<Keypoint>& kptsA,
    const std::vector<Keypoint>& kptsB,
    const std::vector<Match>& matches,
    const Keypoint* d_kptsA,
    const Keypoint* d_kptsB,
    Homography& best_H,
    std::vector<int>& inlier_indices,
    const Params& params,
    cudaStream_t stream = 0) {

    best_H = Homography::identity();
    inlier_indices.clear();

    if (matches.size() < 4 || params.ransac_iterations <= 0 ||
        !std::isfinite(params.ransac_inlier_thresh) || params.ransac_inlier_thresh <= 0.0 ||
        !std::isfinite(params.ransac_confidence) || params.ransac_confidence <= 0.0 ||
        params.ransac_confidence >= 1.0) {
        return false;
    }

    for (const auto& m : matches) {
        if (m.idxA < 0 || m.idxB < 0 ||
            static_cast<size_t>(m.idxA) >= kptsA.size() ||
            static_cast<size_t>(m.idxB) >= kptsB.size() ||
            !std::isfinite(kptsA[m.idxA].x) || !std::isfinite(kptsA[m.idxA].y) ||
            !std::isfinite(kptsB[m.idxB].x) || !std::isfinite(kptsB[m.idxB].y)) {
            return false;
        }
    }

    const int num_matches = static_cast<int>(matches.size());
    const int num_iters = params.ransac_iterations;

    std::mt19937 rng(0x54524943u);
    std::uniform_int_distribution<size_t> pick(0, matches.size() - 1);
    std::vector<int4> h_samples(num_iters);

    for (int iter = 0; iter < num_iters; ++iter) {
        int s[4] = {};
        for (int j = 0; j < 4; ++j) {
            bool dup;
            do {
                s[j] = static_cast<int>(pick(rng));
                dup = false;
                for (int k = 0; k < j; ++k) {
                    if (s[k] == s[j]) dup = true;
                }
            } while (dup);
        }
        h_samples[iter] = make_int4(s[0], s[1], s[2], s[3]);
    }

    Match* d_matches = nullptr;
    int4* d_samples = nullptr;
    int* d_inliers = nullptr;
    double* d_errors = nullptr;
    double* d_H_all = nullptr;

    struct RansacDeviceCleanup {
        Match*& m; int4*& s; int*& inl; double*& err; double*& h;
        ~RansacDeviceCleanup() {
            if (m) cudaFree(m);
            if (s) cudaFree(s);
            if (inl) cudaFree(inl);
            if (err) cudaFree(err);
            if (h) cudaFree(h);
        }
    } ransac_cleanup{d_matches, d_samples, d_inliers, d_errors, d_H_all};

    CUDA_CHECK(cudaMalloc(&d_matches, num_matches * sizeof(Match)));
    CUDA_CHECK(cudaMalloc(&d_samples, num_iters * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_inliers, num_iters * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_errors, num_iters * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_H_all, num_iters * 9 * sizeof(double)));

    CUDA_CHECK(cudaMemcpyAsync(d_matches, matches.data(), num_matches * sizeof(Match), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_samples, h_samples.data(), num_iters * sizeof(int4), cudaMemcpyHostToDevice, stream));

    int blk = 128;
    int grd = (num_iters + blk - 1) / blk;
    ransac_hypotheses_kernel<<<grd, blk, 0, stream>>>(
        d_kptsA, d_kptsB, d_matches, num_matches,
        d_samples, num_iters, params.ransac_inlier_thresh,
        d_inliers, d_errors, d_H_all);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA KERNEL ERROR] ransac_hypotheses_kernel: %s\n", cudaGetErrorString(launch_err));
        return false;
    }

    std::vector<int> h_inliers(num_iters, 0);
    std::vector<double> h_errors(num_iters, 1e30);
    std::vector<double> h_H_all(num_iters * 9, 0.0);

    CUDA_CHECK(cudaMemcpyAsync(h_inliers.data(), d_inliers, num_iters * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_errors.data(), d_errors, num_iters * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_H_all.data(), d_H_all, num_iters * 9 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFree(d_matches)); d_matches = nullptr;
    CUDA_CHECK(cudaFree(d_samples)); d_samples = nullptr;
    CUDA_CHECK(cudaFree(d_inliers)); d_inliers = nullptr;
    CUDA_CHECK(cudaFree(d_errors)); d_errors = nullptr;
    CUDA_CHECK(cudaFree(d_H_all)); d_H_all = nullptr;

    // Phát lại vòng lặp dừng sớm của V0 trên kết quả GPU
    int limit = num_iters;
    int best_count = 0;
    double best_error = std::numeric_limits<double>::infinity();

    for (int iter = 0; iter < limit; ++iter) {
        int c = h_inliers[iter];
        double err = h_errors[iter];
        if (c < 4) continue;
        if (c > best_count || (c == best_count && err < best_error)) {
            best_count = c;
            best_error = err;
            for (int i = 0; i < 9; ++i) best_H.h[i] = h_H_all[iter * 9 + i];

            double ratio = static_cast<double>(best_count) / matches.size();
            double miss = 1.0 - std::pow(ratio, 4);
            if (miss <= 0.0) {
                limit = iter + 1;
            } else {
                double needed = std::ceil(std::log1p(-params.ransac_confidence) / std::log(miss));
                if (std::isfinite(needed) && needed < limit) {
                    limit = std::max(iter + 1, static_cast<int>(needed));
                }
            }
        }
    }

    if (best_count < 4) return false;

    auto score_host = [&](const Homography& h, std::vector<int>& inliers) {
        inliers.clear();
        double error = 0.0;
        for (size_t i = 0; i < matches.size(); ++i) {
            const auto& m = matches[i];
            double e = reproject_error(h, kptsA[m.idxA], kptsB[m.idxB]);
            if (e < params.ransac_inlier_thresh) {
                inliers.push_back(static_cast<int>(i));
                error += e * e;
            }
        }
        return error;
    };

    best_error = score_host(best_H, inlier_indices);
    if (inlier_indices.size() < 4) return false;

    std::vector<int> candidate_inliers;
    for (int pass = 0; pass < 5; ++pass) {
        std::vector<Keypoint> a, b;
        a.reserve(inlier_indices.size());
        b.reserve(inlier_indices.size());
        for (int idx : inlier_indices) {
            a.push_back(kptsA[matches[idx].idxA]);
            b.push_back(kptsB[matches[idx].idxB]);
        }
        Homography refined;
        if (!fit_homography_inliers(a, b, refined)) break;
        double error = score_host(refined, candidate_inliers);
        if (candidate_inliers.size() < inlier_indices.size() ||
            (candidate_inliers.size() == inlier_indices.size() && error >= best_error)) {
            break;
        }
        best_H = refined;
        inlier_indices = candidate_inliers;
        best_error = error;
    }

    return true;
}

/**
 * @brief Tính toán và kiểm tra an toàn hộp bao Canvas cho Stage 6 (Planar & Cylindrical)
 *        khớp hoàn toàn với v0_stage6.cpp.
 */
inline bool compute_canvas_geometry(
    const Image& A, const Image& B, const Homography& H, const Params& params,
    Homography& H_inv, int& canvas_w, int& canvas_h,
    long long& origin_x, long long& origin_y,
    double& focal, double& cx, double& cy) {

    if (A.empty() || B.empty() || (params.blend_mode != 0 && params.blend_mode != 1)) {
        return false;
    }
    focal = (params.focal_px == 0.0) ? static_cast<double>(A.width) : params.focal_px;
    if (params.cylindrical && (!std::isfinite(focal) || focal <= 0.0)) {
        return false;
    }
    cx = (A.width - 1) * 0.5;
    cy = (A.height - 1) * 0.5;

    Homography H_norm = H;
    double scale = 0.0;
    for (double v : H_norm.h) {
        if (!std::isfinite(v)) return false;
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0.0) return false;
    double div = (std::abs(H_norm.h[8]) > 1e-12 * scale) ? H_norm.h[8] : scale;
    for (double& v : H_norm.h) v /= div;

    const double corners[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(B.width - 1), 0.0},
        {0.0, static_cast<double>(B.height - 1)},
        {static_cast<double>(B.width - 1), static_cast<double>(B.height - 1)}
    };

    double min_x = 0.0, min_y = 0.0;
    double max_x = static_cast<double>(A.width - 1);
    double max_y = static_cast<double>(A.height - 1);
    bool valid = true;
    double prev_w = 0.0;

    for (const auto& c : corners) {
        double px = 0.0, py = 0.0;
        double w = H_norm.h[6] * c[0] + H_norm.h[7] * c[1] + H_norm.h[8];
        if (prev_w != 0.0 && std::signbit(w) != std::signbit(prev_w)) valid = false;
        prev_w = w;
        if (!H_norm.project_checked(c[0], c[1], px, py) || !std::isfinite(px) || !std::isfinite(py)) {
            valid = false;
            break;
        }
        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }

    double canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
    double canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
    const double max_allowed_pixels = std::min(
        kMaxCanvasPixels,
        kMaxCanvasScale * static_cast<double>(A.width + B.width) *
        static_cast<double>(std::max(A.height, B.height)));

    if (!valid || !H_norm.inverse(H_inv) || !std::isfinite(canvas_w_d * canvas_h_d) ||
        canvas_w_d <= 0.0 || canvas_h_d <= 0.0 || canvas_w_d * canvas_h_d > max_allowed_pixels) {
        std::cerr << "[Error] Stage 6: invalid homography or excessive canvas; no panorama.\n";
        return false;
    }

    if (params.cylindrical) {
        double nearest_x = std::max(min_x, std::min(cx, max_x));
        double scale_max = 1.0 / std::hypot(1.0, (nearest_x - cx) / focal);
        double scale_min = std::min(1.0 / std::hypot(1.0, (min_x - cx) / focal),
                                    1.0 / std::hypot(1.0, (max_x - cx) / focal));
        double ys[4] = {
            (min_y - cy) * scale_min, (min_y - cy) * scale_max,
            (max_y - cy) * scale_min, (max_y - cy) * scale_max
        };
        min_x = cx + focal * std::atan((min_x - cx) / focal);
        max_x = cx + focal * std::atan((max_x - cx) / focal);
        min_y = cy + *std::min_element(ys, ys + 4);
        max_y = cy + *std::max_element(ys, ys + 4);
        canvas_w_d = std::ceil(max_x) - std::floor(min_x) + 1.0;
        canvas_h_d = std::ceil(max_y) - std::floor(min_y) + 1.0;
        if (!std::isfinite(canvas_w_d * canvas_h_d) || canvas_w_d <= 0.0 || canvas_h_d <= 0.0 ||
            canvas_w_d * canvas_h_d > max_allowed_pixels) {
            return false;
        }
    }

    origin_x = static_cast<long long>(std::floor(min_x));
    origin_y = static_cast<long long>(std::floor(min_y));
    canvas_w = static_cast<int>(canvas_w_d);
    canvas_h = static_cast<int>(canvas_h_d);
    return true;
}

// -----------------------------------------------------------------------------
// GIAI ĐOẠN 6: Warp & Blend (Hỗ trợ cả Planar và Cylindrical giống V0)
// -----------------------------------------------------------------------------

__device__ inline float sample_bilinear_dev(const uint8_t* __restrict__ img,
                                            int width, int height, int channels,
                                            double x, double y, int c) {
    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);
    int ch = min(c, channels - 1);

    float fx = static_cast<float>(x - x0);
    float fy = static_cast<float>(y - y0);

    float c00 = img[(static_cast<size_t>(y0) * width + x0) * channels + ch];
    float c10 = img[(static_cast<size_t>(y0) * width + x1) * channels + ch];
    float c01 = img[(static_cast<size_t>(y1) * width + x0) * channels + ch];
    float c11 = img[(static_cast<size_t>(y1) * width + x1) * channels + ch];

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
                                             bool cylindrical, double focal, double cx, double cy,
                                             int chA = 3, int chB = 3) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= canvas_w || dy >= canvas_h) return;

    size_t out_idx = (static_cast<size_t>(dy) * canvas_w + dx) * 3;

    double ax = static_cast<double>(origin_x + dx);
    double ay = static_cast<double>(origin_y + dy);

    if (cylindrical) {
        double theta = (ax - cx) / focal;
        if (fabs(theta) >= 1.57079632679489661923) { // pi / 2
            out[out_idx] = 0;
            out[out_idx + 1] = 0;
            out[out_idx + 2] = 0;
            return;
        }
        ax = cx + focal * tan(theta);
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
            int ca = min(c, chA - 1);
            val += wa * (cylindrical
                         ? sample_bilinear_dev(imgA, wA, hA, chA, ax, ay, c)
                         : static_cast<float>(imgA[(static_cast<size_t>(static_cast<int>(ay)) * wA + static_cast<int>(ax)) * chA + ca]));
        }
        if (in_b) {
            val += wb * sample_bilinear_dev(imgB, wB, hB, chB, bx, by, c);
        }
        out[out_idx + c] = clamp_u8_dev(val / sum_w);
    }
}

// -----------------------------------------------------------------------------
// TỐI ƯU V2: Tiled Shared Memory Kernels cho Gauss, Sobel và Hamming Matching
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

// -----------------------------------------------------------------------------
// TỐI ƯU V2 CHO STAGE 4: Shared Memory Tiling cho All-Pairs Hamming Matching
// Mỗi block (256 threads) nạp từng khối 256 descriptors của ảnh B vào Shared Memory
// giúp cắt giảm 256 lần số lượt đọc Global Memory cho mảng descriptor B.
// -----------------------------------------------------------------------------

#define MATCH_TILE_SIZE 256

static __global__ void match_hamming_tiled_kernel(const Descriptor* __restrict__ descA, int numA,
                                                  const Descriptor* __restrict__ descB, int numB,
                                                  int* __restrict__ best_idx_A,
                                                  int* __restrict__ best_dist_A,
                                                  float ratio_threshold) {
    // Dùng mảng uint64_t thuần (trivial type) để tránh warning #20054-D của nvcc với __shared__
    __shared__ uint64_t s_descB[MATCH_TILE_SIZE][4];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tx = threadIdx.x;

    Descriptor a;
    if (i < numA) {
        a = descA[i];
    }

    int first = 257;
    int second = 257;
    int best_j = -1;

    for (int tile_base = 0; tile_base < numB; tile_base += MATCH_TILE_SIZE) {
        int b_idx = tile_base + tx;
        if (b_idx < numB) {
            Descriptor tmp = descB[b_idx];
            s_descB[tx][0] = tmp.words[0];
            s_descB[tx][1] = tmp.words[1];
            s_descB[tx][2] = tmp.words[2];
            s_descB[tx][3] = tmp.words[3];
        }
        __syncthreads();

        if (i < numA) {
            int tile_limit = min(MATCH_TILE_SIZE, numB - tile_base);
            for (int k = 0; k < tile_limit; ++k) {
                int dist = __popcll(a.words[0] ^ s_descB[k][0]) +
                           __popcll(a.words[1] ^ s_descB[k][1]) +
                           __popcll(a.words[2] ^ s_descB[k][2]) +
                           __popcll(a.words[3] ^ s_descB[k][3]);

                if (dist < first) {
                    second = first;
                    first = dist;
                    best_j = tile_base + k;
                } else if (dist < second) {
                    second = dist;
                }
            }
        }
        __syncthreads();
    }

    if (i < numA) {
        if (first < ratio_threshold * static_cast<float>(second)) {
            best_idx_A[i] = best_j;
            best_dist_A[i] = first;
        } else {
            best_idx_A[i] = -1;
            best_dist_A[i] = 257;
        }
    }
}

static __global__ void match_reverse_best_tiled_kernel(const Descriptor* __restrict__ descB, int numB,
                                                       const Descriptor* __restrict__ descA, int numA,
                                                       int* __restrict__ reverse_best_B) {
    // Dùng mảng uint64_t thuần (trivial type) để tránh warning #20054-D của nvcc với __shared__
    __shared__ uint64_t s_descA[MATCH_TILE_SIZE][4];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int tx = threadIdx.x;

    Descriptor b;
    if (j < numB) {
        b = descB[j];
    }

    int min_dist = 257;
    int best_i = -1;

    for (int tile_base = 0; tile_base < numA; tile_base += MATCH_TILE_SIZE) {
        int a_idx = tile_base + tx;
        if (a_idx < numA) {
            Descriptor tmp = descA[a_idx];
            s_descA[tx][0] = tmp.words[0];
            s_descA[tx][1] = tmp.words[1];
            s_descA[tx][2] = tmp.words[2];
            s_descA[tx][3] = tmp.words[3];
        }
        __syncthreads();

        if (j < numB) {
            int tile_limit = min(MATCH_TILE_SIZE, numA - tile_base);
            for (int k = 0; k < tile_limit; ++k) {
                int dist = __popcll(b.words[0] ^ s_descA[k][0]) +
                           __popcll(b.words[1] ^ s_descA[k][1]) +
                           __popcll(b.words[2] ^ s_descA[k][2]) +
                           __popcll(b.words[3] ^ s_descA[k][3]);

                if (dist < min_dist) {
                    min_dist = dist;
                    best_i = tile_base + k;
                }
            }
        }
        __syncthreads();
    }

    if (j < numB) {
        reverse_best_B[j] = best_i;
    }
}

static __global__ void smooth_tensor_tiled_horiz(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int width, int height) {
    __shared__ float s_data[TILE_H][TILE_W + 2];
    const float tw[3] = {0.25f, 0.5f, 0.25f};

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    int sx_center = max(0, min(gx, width - 1));
    int sy_center = max(0, min(gy, height - 1));
    s_data[ty][tx + 1] = src[static_cast<size_t>(sy_center) * width + sx_center];

    if (tx == 0) {
        int sx_left = max(0, min(gx - 1, width - 1));
        s_data[ty][0] = src[static_cast<size_t>(sy_center) * width + sx_left];
    }
    if (tx == TILE_W - 1) {
        int sx_right = max(0, min(gx + 1, width - 1));
        s_data[ty][TILE_W + 1] = src[static_cast<size_t>(sy_center) * width + sx_right];
    }
    __syncthreads();

    if (gx < width && gy < height) {
        dst[static_cast<size_t>(gy) * width + gx] =
            tw[0] * s_data[ty][tx] + tw[1] * s_data[ty][tx + 1] + tw[2] * s_data[ty][tx + 2];
    }
}

static __global__ void smooth_tensor_tiled_vert(const float* __restrict__ src,
                                                float* __restrict__ dst,
                                                int width, int height) {
    __shared__ float s_data[TILE_H + 2][TILE_W];
    const float tw[3] = {0.25f, 0.5f, 0.25f};

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    int sx_center = max(0, min(gx, width - 1));
    int sy_center = max(0, min(gy, height - 1));
    s_data[ty + 1][tx] = src[static_cast<size_t>(sy_center) * width + sx_center];

    if (ty == 0) {
        int sy_top = max(0, min(gy - 1, height - 1));
        s_data[0][tx] = src[static_cast<size_t>(sy_top) * width + sx_center];
    }
    if (ty == TILE_H - 1) {
        int sy_bot = max(0, min(gy + 1, height - 1));
        s_data[TILE_H + 1][tx] = src[static_cast<size_t>(sy_bot) * width + sx_center];
    }
    __syncthreads();

    if (gx < width && gy < height) {
        dst[static_cast<size_t>(gy) * width + gx] =
            tw[0] * s_data[ty][tx] + tw[1] * s_data[ty + 1][tx] + tw[2] * s_data[ty + 2][tx];
    }
}

inline void launch_gaussian_blur_v1(const uint8_t* d_gray, float* d_temp, uint8_t* d_blur,
                                    int width, int height, dim3 grid, dim3 block,
                                    float blur_sigma, int blur_radius, GaussWeights5 gw,
                                    cudaStream_t stream = 0) {
    if (!std::isfinite(blur_sigma) || blur_sigma <= 0.0f || blur_radius <= 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_blur, d_gray, static_cast<size_t>(width) * height,
                                   cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (blur_radius == 2) {
        gaussian_blur_horiz_kernel<<<grid, block, 0, stream>>>(d_gray, d_temp, width, height, gw);
        gaussian_blur_vert_kernel<<<grid, block, 0, stream>>>(d_temp, d_blur, width, height, gw);
    } else {
        GaussWeightsVar gw_var = compute_gauss_weights_var(blur_sigma, blur_radius);
        gaussian_blur_var_horiz_kernel<<<grid, block, 0, stream>>>(d_gray, d_temp, width, height, gw_var);
        gaussian_blur_var_vert_kernel<<<grid, block, 0, stream>>>(d_temp, d_blur, width, height, gw_var);
    }
}

inline void launch_gaussian_blur_tiled(const uint8_t* d_gray, float* d_temp, uint8_t* d_blur,
                                       int width, int height, dim3 grid, dim3 block,
                                       float blur_sigma, int blur_radius, GaussWeights5 gw,
                                       cudaStream_t stream = 0) {
    if (!std::isfinite(blur_sigma) || blur_sigma <= 0.0f || blur_radius <= 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_blur, d_gray, static_cast<size_t>(width) * height,
                                   cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (blur_radius == 2) {
        gaussian_blur_tiled_horiz_kernel<<<grid, block, 0, stream>>>(d_gray, d_temp, width, height, gw);
        gaussian_blur_tiled_vert_kernel<<<grid, block, 0, stream>>>(d_temp, d_blur, width, height, gw);
    } else {
        GaussWeightsVar gw_var = compute_gauss_weights_var(blur_sigma, blur_radius);
        gaussian_blur_var_horiz_kernel<<<grid, block, 0, stream>>>(d_gray, d_temp, width, height, gw_var);
        gaussian_blur_var_vert_kernel<<<grid, block, 0, stream>>>(d_temp, d_blur, width, height, gw_var);
    }
}

} // namespace tricore

#endif // TRICORE_CUDA_AVAILABLE
