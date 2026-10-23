// Regression: featureless images must fail instead of producing an identity blend.
// Also verify evaluation units against an independently known 3-4-5 translation.
#include "versions.h"
#include "eval_homography.h"
#include <cassert>
#include <iostream>
using namespace tricore;
int main() {
    Image a(64,64,3), b(64,64,3), output(4,4,3);
    Params p; StageTimes t;
    assert(!run_v0(a,b,output,p,t));
    assert(output.empty() && t.stage6_warp_blend_ms == 0);
    Homography identity, shift;
    shift.h[2] = 3; shift.h[5] = 4;
    auto eval = evaluate_homography(identity, shift, 1280, 720);
    assert(eval.success);
    assert(std::abs(eval.mean_corner_error_px - 5) < 1e-9);
    assert(std::abs(eval.max_corner_error_px - 5) < 1e-9);
    assert(std::abs(eval.mean_grid_error_px - 5) < 1e-9);
    std::cout << "PASS pipeline failure propagation and homography evaluation\n";
}
