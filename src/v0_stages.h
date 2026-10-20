// File: v0_stages.h
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: Function declarations for the 6 stages of the sequential pipeline (V0)

#pragma once

#include "common.h"
#include <vector>

namespace tricore {

// ============================================================================
// Stages 1-3: Low-Level Feature Processing (Assigned to: Member A)
// ============================================================================

/**
 * @brief Stage 1a: Converts RGB image to single-channel 8-bit grayscale.
 * Standard ITU-R BT.601 weights: Y = 0.299*R + 0.587*G + 0.114*B.
 */
void to_gray(const Image& in, Image& out_gray);

/**
 * @brief Stage 1b: 2D Gaussian blur using separable 1D horizontal & vertical passes.
 */
void gaussian_blur(const Image& in, Image& out_blur, float sigma, int radius);

/**
 * @brief Stage 2: Corner / feature detection with Non-Maximum Suppression (NMS) and Top-K ranking.
 * Default choice: Harris corner response or FAST.
 */
void detect_keypoints(const Image& gray_img, std::vector<Keypoint>& keypoints, const Params& params);

/**
 * @brief Stage 3: Feature descriptor extraction.
 * Default choice: BRIEF/ORB 256-bit binary descriptor using patch intensity tests.
 */
void compute_descriptors(const Image& gray_img, const std::vector<Keypoint>& keypoints,
                         std::vector<Descriptor>& descriptors, const Params& params);

// ============================================================================
// Stages 4-5: Matching & Geometry Estimation (Assigned to: Member B)
// ============================================================================

/**
 * @brief Stage 4: Descriptor matching via brute-force Hamming distance with Lowe's ratio test and cross-check.
 */
void match_descriptors(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
                       std::vector<Match>& matches, const Params& params);

/**
 * @brief Stage 5 Helper: Computes Euclidean reprojection error in pixels between ptA and H * ptB.
 */
double reproject_error(const Homography& H, const Keypoint& ptA, const Keypoint& ptB);

/**
 * @brief Stage 5 Helper: 4-Point Direct Linear Transformation (DLT) to solve 3x3 homography.
 */
void dlt_4pt(const Keypoint ptsA[4], const Keypoint ptsB[4], Homography& H);

/**
 * @brief Stage 5: RANSAC robust homography estimation from feature matches.
 * Finds projective matrix H mapping coordinates from Image B to Image A.
 */
bool estimate_homography_ransac(const std::vector<Keypoint>& kptsA,
                                const std::vector<Keypoint>& kptsB,
                                const std::vector<Match>& matches,
                                Homography& best_H,
                                std::vector<int>& inlier_indices,
                                const Params& params);

// ============================================================================
// Stage 6: Canvas Warping & Blending (Assigned to: Member C)
// ============================================================================

/**
 * @brief Stage 6: Canvas bounding box allocation, backward warping with bilinear interpolation, and blending.
 * Warps Image B into Image A's coordinate space and blends the overlapping region.
 */
void warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params);

} // namespace tricore
