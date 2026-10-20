// File: eval_homography.h
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: Homography evaluation against ground truth on synthetic and benchmark pairs

#pragma once

#include "common.h"
#include <string>

namespace tricore {

struct HomographyEvalResult {
    double mean_corner_error_px = 0.0;
    double max_corner_error_px  = 0.0;
    double mean_grid_error_px   = 0.0;
    bool success = false;
};

/**
 * @brief Computes reprojection error of estimated H against ground-truth H across corners and grid.
 * @param H_est Estimated homography matrix.
 * @param H_gt Ground-truth homography matrix.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @return HomographyEvalResult containing average corner error, max corner error, and grid error.
 */
HomographyEvalResult evaluate_homography(const Homography& H_est, const Homography& H_gt,
                                         int width, int height);

/**
 * @brief Loads a 3x3 homography matrix from a plain text file (9 whitespace-separated floats).
 */
bool load_homography_file(const std::string& filepath, Homography& H);

/**
 * @brief Saves a 3x3 homography matrix to a text file in 3x3 format.
 */
bool save_homography_file(const std::string& filepath, const Homography& H);

} // namespace tricore
