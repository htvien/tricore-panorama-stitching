// File: common.h
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: Core data structures, pipeline parameters, and timing metrics

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace tricore {

// ============================================================================
// 1. Image Representation
// ============================================================================

/**
 * @brief Contiguous row-major 8-bit image buffer.
 * Supports single-channel (grayscale) and multi-channel (RGB: 3 channels) formats.
 */
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    Image() = default;

    Image(int w, int h, int ch)
        : width(w), height(h), channels(ch), data(static_cast<size_t>(w) * h * ch, 0) {}

    bool empty() const {
        return data.empty() || width <= 0 || height <= 0 || channels <= 0;
    }

    size_t size() const {
        return static_cast<size_t>(width) * height * channels;
    }

    void allocate(int w, int h, int ch) {
        width = w;
        height = h;
        channels = ch;
        data.assign(static_cast<size_t>(w) * h * ch, 0);
    }

    inline uint8_t at(int x, int y, int c = 0) const {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }

    inline uint8_t& at(int x, int y, int c = 0) {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }
};

// ============================================================================
// 2. Keypoint & Feature Descriptor
// ============================================================================

/**
 * @brief Feature keypoint with 2D subpixel/pixel location, corner response, and orientation.
 */
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    float angle = 0.0f; // in radians or degrees (optional for rotation invariance)

    Keypoint() = default;
    Keypoint(float px, float py, float resp = 0.0f, float ang = 0.0f)
        : x(px), y(py), response(resp), angle(ang) {}
};

/**
 * @brief 256-bit binary descriptor represented as 4 x uint64 or 32 x uint8.
 * Memory layout is strictly contiguous (32 bytes), suitable for GPU SOA/AOS conversions.
 */
struct Descriptor {
    union {
        uint64_t words[4];
        uint8_t  bytes[32];
    };

    Descriptor() {
        words[0] = 0;
        words[1] = 0;
        words[2] = 0;
        words[3] = 0;
    }

    void clear() {
        words[0] = words[1] = words[2] = words[3] = 0;
    }
};

/**
 * @brief Computes Hamming distance (bit differences) between two 256-bit descriptors.
 */
inline int hamming_distance(const Descriptor& a, const Descriptor& b) {
    int dist = 0;
#if defined(_MSC_VER)
    for (int i = 0; i < 4; ++i) {
        dist += static_cast<int>(__popcnt64(a.words[i] ^ b.words[i]));
    }
#else
    for (int i = 0; i < 4; ++i) {
        dist += __builtin_popcountll(a.words[i] ^ b.words[i]);
    }
#endif
    return dist;
}

// ============================================================================
// 3. Feature Match
// ============================================================================

/**
 * @brief Corresponds index in Image A with index in Image B.
 */
struct Match {
    int idxA = -1;
    int idxB = -1;
    float distance = 0.0f;

    Match() = default;
    Match(int a, int b, float dist) : idxA(a), idxB(b), distance(dist) {}
};

// ============================================================================
// 4. 3x3 Projective Transformation (Homography)
// ============================================================================

/**
 * @brief 3x3 Row-major homography matrix.
 * Maps coordinates from image B to image A: [x_A, y_A, 1]^T ~ H * [x_B, y_B, 1]^T
 */
struct Homography {
    double h[9]; // [h00, h01, h02, h10, h11, h12, h20, h21, h22]

    Homography() {
        // Defaults to identity matrix
        h[0] = 1.0; h[1] = 0.0; h[2] = 0.0;
        h[3] = 0.0; h[4] = 1.0; h[5] = 0.0;
        h[6] = 0.0; h[7] = 0.0; h[8] = 1.0;
    }

    static Homography identity() {
        return Homography();
    }

    /**
     * @brief Transforms point (x, y) to (xp, yp) under homography H.
     */
    void apply(double x, double y, double& xp, double& yp) const {
        double z = h[6] * x + h[7] * y + h[8];
        if (std::abs(z) < 1e-12) {
            z = (z >= 0.0 ? 1e-12 : -1e-12);
        }
        xp = (h[0] * x + h[1] * y + h[2]) / z;
        yp = (h[3] * x + h[4] * y + h[5]) / z;
    }

    /**
     * @brief Computes 3x3 analytical matrix inverse.
     * @return true if matrix is non-singular and inverted successfully.
     */
    bool inverse(Homography& inv) const {
        double det = h[0] * (h[4] * h[8] - h[5] * h[7]) -
                     h[1] * (h[3] * h[8] - h[5] * h[6]) +
                     h[2] * (h[3] * h[7] - h[4] * h[6]);

        if (std::abs(det) < 1e-12) {
            return false;
        }

        double invdet = 1.0 / det;
        inv.h[0] =  (h[4] * h[8] - h[5] * h[7]) * invdet;
        inv.h[1] = -(h[1] * h[8] - h[2] * h[7]) * invdet;
        inv.h[2] =  (h[1] * h[5] - h[2] * h[4]) * invdet;

        inv.h[3] = -(h[3] * h[8] - h[5] * h[6]) * invdet;
        inv.h[4] =  (h[0] * h[8] - h[2] * h[6]) * invdet;
        inv.h[5] = -(h[0] * h[5] - h[2] * h[3]) * invdet;

        inv.h[6] =  (h[3] * h[7] - h[4] * h[6]) * invdet;
        inv.h[7] = -(h[0] * h[7] - h[1] * h[6]) * invdet;
        inv.h[8] =  (h[0] * h[4] - h[1] * h[3]) * invdet;

        return true;
    }
};

// ============================================================================
// 5. Global Algorithm Parameters (No magic numbers inside stage code)
// ============================================================================

struct Params {
    // Stage 1: Grayscale & Gaussian Blur
    float blur_sigma = 1.0f;
    int   blur_radius = 2; // Kernel size = 2 * blur_radius + 1 (e.g. 5)

    // Stage 2: Keypoint Detection (Harris / FAST + NMS)
    int   max_keypoints = 2000;       // Top-K keypoints
    float harris_k = 0.04f;           // Harris empirical parameter
    float corner_threshold = 1e-4f;   // Corner response threshold
    int   nms_window_size = 5;        // Window size for Non-Maximum Suppression

    // Stage 3: Binary Feature Descriptor (BRIEF / ORB)
    int   descriptor_bits = 256;      // 256-bit (32 bytes) descriptor
    int   patch_size = 31;            // Patch diameter around keypoint

    // Stage 4: Feature Matching
    float match_ratio_threshold = 0.75f; // Lowe's ratio test threshold
    bool  match_cross_check = true;      // Mutual nearest-neighbor check

    // Stage 5: RANSAC Homography Estimation
    int    ransac_iterations = 2000;     // Number of RANSAC hypotheses
    double ransac_inlier_thresh = 3.0;   // Reprojection threshold in pixels
    double ransac_confidence = 0.99;     // Target RANSAC confidence

    // Stage 6: Inverse Warping & Blending
    int   blend_mode = 0; // 0 = linear feathering (ramp), 1 = average blending
};

// ============================================================================
// 6. Stage Timing Metrics (in milliseconds)
// ============================================================================

struct StageTimes {
    double stage1_gray_blur_ms  = 0.0;
    double stage2_keypoint_ms   = 0.0;
    double stage3_descriptor_ms = 0.0;
    double stage4_matching_ms   = 0.0;
    double stage5_homography_ms = 0.0;
    double stage6_warp_blend_ms = 0.0;
    double transfer_ms          = 0.0; // Host <-> Device transfer time (0.0 for V0)
    double total_ms             = 0.0; // Sum of processing stages
};

} // namespace tricore
