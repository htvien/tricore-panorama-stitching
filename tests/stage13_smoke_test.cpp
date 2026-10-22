// File: stage13_smoke_test.cpp
// Author: Cao Quoc Tuan - Group 17 TriCore
// Purpose: Small CPU smoke test for Cao Quoc Tuan's stages 1-3.

#include "v0_stages.h"

#include <cassert>
#include <iostream>

using namespace tricore;

int main() {
    Image rgb(64, 64, 3);

    // Synthetic checkerboard with known RGB values.
    for (int y = 0; y < rgb.height; ++y) {
        for (int x = 0; x < rgb.width; ++x) {
            const bool square = ((x / 8 + y / 8) % 2) == 0;
            rgb.at(x, y, 0) = square ? 255 : 10;
            rgb.at(x, y, 1) = square ? 100 : 20;
            rgb.at(x, y, 2) = square ? 0 : 30;
        }
    }

    Image gray;
    to_gray(rgb, gray);
    assert(gray.channels == 1);
    assert(gray.width == 64 && gray.height == 64);
    assert(gray.at(0, 0) == 135); // round(0.299*255 + 0.587*100)

    Image blur;
    gaussian_blur(gray, blur, 1.0f, 2);
    assert(!blur.empty());
    assert(blur.channels == 1);

    Params params;
    params.max_keypoints = 200;

    std::vector<Keypoint> keypoints;
    detect_keypoints(blur, keypoints, params);
    assert(!keypoints.empty());
    assert(keypoints.size() <= static_cast<size_t>(params.max_keypoints));

    std::vector<Descriptor> descriptors;
    compute_descriptors(blur, keypoints, descriptors, params);
    assert(descriptors.size() == keypoints.size());

    std::cout << "PASS: keypoints=" << keypoints.size()
              << " descriptors=" << descriptors.size() << '\n';
    return 0;
}
