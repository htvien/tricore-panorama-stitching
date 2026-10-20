// File: v0_stage6.cpp
// Authors: <TODO: Member C name>
// External sources adapted from: none
// Purpose: Sequential implementation stubs for Stage 6 (Inverse Warping and Feathering Blend)

// ============================================================================
// METHOD CHOICES (Baseline Proposal - Member C to refine / justify in report):
// Stage 6: Output Canvas Size & Offset computation from homography projection of Image B corners;
//          Backward / Inverse Warping: for each destination canvas pixel, map back into Image B
//          using H^{-1} with bilinear subpixel interpolation;
//          Feathering / Multiband Blending: linear distance ramp across overlapping boundary
//          to suppress exposure differences and seam artifacts.
// ============================================================================

#include "v0_stages.h"
#include <iostream>
#include <algorithm>
#include <cmath>

namespace tricore {

static bool s_stub_warn_stage6 = false;

// ============================================================================
// STAGE 6: Inverse Warping & Feathering Blend
// ============================================================================
/**
 * @param A Left/reference image (in RGB).
 * @param B Right/source image to be warped onto A's frame (in RGB).
 * @param H Homography matrix mapping coordinates from Image B to Image A.
 * @param out Output stitched panoramic image.
 * @param params Algorithm parameters (params.blend_mode).
 */
void warp_and_blend(const Image& A, const Image& B, const Homography& H, Image& out, const Params& params) {
    if (!s_stub_warn_stage6) {
        std::cout << "[STUB] Stage 6: warp_and_blend (Owner: Member C)\n";
        s_stub_warn_stage6 = true;
    }

    // TODO(Member C): Implement complete warping and blending pipeline.
    // Algorithm outline:
    // 1. Determine bounding box of warped Image B:
    //    Project 4 corners of B: (0,0), (W_b,0), (0,H_b), (W_b,H_b) through H -> (xp, yp).
    //    Find bounding box min_x, max_x, min_y, max_y including Image A [0, W_a] x [0, H_a].
    // 2. Allocate canvas:
    //    canvas_width  = ceil(max_x) - floor(min_x);
    //    canvas_height = ceil(max_y) - floor(min_y);
    //    x_offset = -floor(min_x);
    //    y_offset = -floor(min_y);
    // 3. Compute H_inv = H^{-1} for backward warping.
    // 4. For each destination pixel (dx, dy) in canvas:
    //    Shift by offset: (x_A, y_A) = (dx - x_offset, dy - y_offset).
    //    Check if (x_A, y_A) is inside Image A -> sample color_A.
    //    Apply H_inv: (x_B, y_B) = H_inv * (x_A, y_A).
    //    If (x_B, y_B) inside Image B -> bilinear_sample(B, x_B, y_B) -> sample color_B.
    // 5. Blending:
    //    - If only in A -> output color_A.
    //    - If only in B -> output color_B.
    //    - If in overlap: compute feathering weight w = dist_A / (dist_A + dist_B)
    //      output = w * color_A + (1 - w) * color_B.

    // Safe placeholder: composite A and B side-by-side so an image is written to disk
    int out_w = A.width + B.width;
    int out_h = std::max(A.height, B.height);
    int ch = std::max(A.channels, B.channels);
    if (ch < 3) ch = 3;

    out.allocate(out_w, out_h, ch);

    // Copy Image A on left
    for (int y = 0; y < A.height; ++y) {
        for (int x = 0; x < A.width; ++x) {
            for (int c = 0; c < ch; ++c) {
                out.at(x, y, c) = (c < A.channels) ? A.at(x, y, c) : 0;
            }
        }
    }

    // Copy Image B on right
    for (int y = 0; y < B.height; ++y) {
        for (int x = 0; x < B.width; ++x) {
            for (int c = 0; c < ch; ++c) {
                out.at(x + A.width, y, c) = (c < B.channels) ? B.at(x, y, c) : 0;
            }
        }
    }

    (void)H;
    (void)params;
}

} // namespace tricore
