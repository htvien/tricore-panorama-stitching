// File: v0_stage1_3.cpp
// Authors: <TODO: Member A name>
// External sources adapted from: none
// Purpose: Sequential implementation stubs for Stages 1 to 3 (Preprocess, Keypoints, Descriptors)

// ============================================================================
// METHOD CHOICES (Baseline Proposal - Member A to refine / justify in report):
// Stage 1: Grayscale conversion using luminance weighting (0.299 R + 0.587 G + 0.114 B)
//          followed by separable 1D Gaussian horizontal and vertical blur kernels.
// Stage 2: Harris Corner Detector (or FAST-9) with 2D spatial gradients (Sobel),
//          local structure tensor eigenvalues, non-maximum suppression (NMS 5x5),
//          and selection of top-K keypoints by response score.
// Stage 3: BRIEF / ORB-inspired 256-bit binary descriptor computed by comparing
//          smoothed pixel intensity pairs within a 31x31 patch centered at each keypoint.
// ============================================================================

#include "v0_stages.h"
#include <iostream>
#include <cmath>

namespace tricore {

static bool s_stub_warn_stage1a = false;
static bool s_stub_warn_stage1b = false;
static bool s_stub_warn_stage2  = false;
static bool s_stub_warn_stage3  = false;

// ============================================================================
// STAGE 1a: Grayscale Conversion
// ============================================================================
/**
 * @param in Input multi-channel RGB (3 channels) or single-channel image.
 * @param out_gray Output 1-channel 8-bit image of same width and height.
 */
void to_gray(const Image& in, Image& out_gray) {
    if (!s_stub_warn_stage1a) {
        std::cout << "[STUB] Stage 1a: to_gray (Owner: Member A)\n";
        s_stub_warn_stage1a = true;
    }

    out_gray.allocate(in.width, in.height, 1);

    // TODO(Member A): Implement proper RGB to grayscale conversion.
    // Algorithm outline:
    // 1. Iterate over all pixel locations (y, x):
    //    idx_in = (y * in.width + x) * in.channels
    //    idx_out = y * in.width + x
    // 2. If in.channels >= 3:
    //    gray = round(0.299f * in.data[idx_in] + 0.587f * in.data[idx_in + 1] + 0.114f * in.data[idx_in + 2])
    // 3. Store clamp_cast<uint8_t>(gray) into out_gray.data[idx_out].

    // Safe placeholder: copy green or first channel so pipeline can execute
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            int in_idx = (y * in.width + x) * in.channels;
            int out_idx = y * in.width + x;
            out_gray.data[out_idx] = (in.channels >= 3) ? in.data[in_idx + 1] : in.data[in_idx];
        }
    }
}

// ============================================================================
// STAGE 1b: Gaussian Blur (Separable 1D)
// ============================================================================
/**
 * @param in Input grayscale image.
 * @param out_blur Smoothed grayscale output image.
 * @param sigma Standard deviation of Gaussian distribution.
 * @param radius Kernel radius (kernel length = 2 * radius + 1).
 */
void gaussian_blur(const Image& in, Image& out_blur, float sigma, int radius) {
    if (!s_stub_warn_stage1b) {
        std::cout << "[STUB] Stage 1b: gaussian_blur (Owner: Member A)\n";
        s_stub_warn_stage1b = true;
    }

    out_blur = in; // Placeholder copy

    // TODO(Member A): Implement 2-pass separable 1D Gaussian convolution.
    // Algorithm outline:
    // 1. Precompute 1D kernel weights: G(i) = exp(-i^2 / (2 * sigma^2)), normalize sum to 1.0.
    // 2. Horizontal pass: convolve each row of 'in' with the 1D kernel -> temp_buffer.
    //    Handle image boundary clamping (replicate border pixels).
    // 3. Vertical pass: convolve each column of temp_buffer with 1D kernel -> out_blur.
    // 4. Verify no floating-point truncation artifacts; cast result safely to uint8_t.
    (void)sigma;
    (void)radius;
}

// ============================================================================
// STAGE 2: Keypoint Detection (Harris / FAST + NMS + Top-K)
// ============================================================================
/**
 * @param gray_img Smoothed grayscale image.
 * @param keypoints Detected keypoints list with spatial (x, y) coordinates and response.
 * @param params Algorithm parameters (params.max_keypoints, params.nms_window_size, etc.)
 */
void detect_keypoints(const Image& gray_img, std::vector<Keypoint>& keypoints, const Params& params) {
    if (!s_stub_warn_stage2) {
        std::cout << "[STUB] Stage 2: detect_keypoints (Owner: Member A)\n";
        s_stub_warn_stage2 = true;
    }

    keypoints.clear();

    // TODO(Member A): Implement corner detection and non-maximum suppression.
    // Algorithm outline (Harris Corner Detector):
    // 1. Compute spatial derivatives Ix and Iy using Sobel operators (-1, 0, 1).
    // 2. Compute products of derivatives: Ixx = Ix * Ix, Iyy = Iy * Iy, Ixy = Ix * Iy.
    // 3. Apply Gaussian blur to Ixx, Iyy, Ixy over a small window (e.g., 3x3 or 5x5).
    // 4. Compute Harris corner response for each pixel:
    //    det(M) = S_xx * S_yy - S_xy^2
    //    trace(M) = S_xx + S_yy
    //    R = det(M) - params.harris_k * (trace(M))^2
    // 5. Non-Maximum Suppression (NMS): keep pixel only if R > threshold and R is strictly
    //    the maximum inside a params.nms_window_size window.
    // 6. Sort candidate keypoints by response in descending order and keep top-K (params.max_keypoints).

    // Safe placeholder: create a small synthetic grid of valid keypoints so downstream stages can run
    int step_x = std::max(gray_img.width / 10, 10);
    int step_y = std::max(gray_img.height / 10, 10);
    for (int y = step_y; y < gray_img.height - step_y; y += step_y) {
        for (int x = step_x; x < gray_img.width - step_x; x += step_x) {
            keypoints.emplace_back(static_cast<float>(x), static_cast<float>(y), 100.0f, 0.0f);
            if (static_cast<int>(keypoints.size()) >= params.max_keypoints) break;
        }
    }
}

// ============================================================================
// STAGE 3: Descriptor Computation (BRIEF / ORB 256-bit)
// ============================================================================
/**
 * @param gray_img Smoothed grayscale image.
 * @param keypoints Detected keypoints from Stage 2.
 * @param descriptors Output vector of 256-bit binary descriptors (one per keypoint).
 * @param params Algorithm parameters.
 */
void compute_descriptors(const Image& gray_img, const std::vector<Keypoint>& keypoints,
                         std::vector<Descriptor>& descriptors, const Params& params) {
    if (!s_stub_warn_stage3) {
        std::cout << "[STUB] Stage 3: compute_descriptors (Owner: Member A)\n";
        s_stub_warn_stage3 = true;
    }

    descriptors.resize(keypoints.size());

    // TODO(Member A): Implement 256-bit binary descriptor (e.g. BRIEF test patterns).
    // Algorithm outline:
    // 1. Generate or load 256 fixed test pairs (dx1, dy1) and (dx2, dy2) sampled from
    //    a Gaussian distribution within a patch (e.g., 31x31 window).
    // 2. For each keypoint kpt at (kx, ky):
    //    For bit b from 0 to 255:
    //      Sample pixel p1 at (kx + dx1[b], ky + dy1[b]) with border checking.
    //      Sample pixel p2 at (kx + dx2[b], ky + dy2[b]) with border checking.
    //      If intensity(p1) < intensity(p2), set bit b of the descriptor to 1, else 0.
    // 3. Store the 256 bits into descriptor.words[0..3] (or bytes[0..31]).

    // Safe placeholder: fill deterministic dummy bits based on keypoint coordinates
    for (size_t i = 0; i < keypoints.size(); ++i) {
        descriptors[i].clear();
        uint64_t val = (static_cast<uint64_t>(keypoints[i].x) << 16) ^ static_cast<uint64_t>(keypoints[i].y);
        descriptors[i].words[0] = val;
        descriptors[i].words[1] = ~val;
        descriptors[i].words[2] = val ^ 0xAAAAAAAAAAAAAAAAULL;
        descriptors[i].words[3] = val ^ 0x5555555555555555ULL;
    }
    (void)gray_img;
    (void)params;
}

} // namespace tricore
