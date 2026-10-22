// File: stage13_real_image_test.cpp
// Author: Cao Quoc Tuan - Group 17 TriCore
// Purpose: Run stages 1-3 on one or more real JPEG images.

#include "v0_stages.h"
#include "stb_image.h"

#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace tricore;

static bool run_one(const std::string& path) {
    int width = 0;
    int height = 0;
    int source_channels = 0;
    unsigned char* raw = stbi_load(path.c_str(), &width, &height, &source_channels, 3);
    if (!raw) {
        std::cerr << "FAIL: cannot load " << path << ": "
                  << stbi_failure_reason() << '\n';
        return false;
    }

    Image input(width, height, 3);
    std::memcpy(input.data.data(), raw, input.data.size());
    stbi_image_free(raw);

    Image gray;
    Image blur;
    to_gray(input, gray);
    gaussian_blur(gray, blur, 1.0f, 2);

    Params params;
    std::vector<Keypoint> keypoints;
    std::vector<Descriptor> descriptors;
    detect_keypoints(blur, keypoints, params);
    compute_descriptors(blur, keypoints, descriptors, params);

    const bool valid = !gray.empty() && !blur.empty() &&
                       !keypoints.empty() &&
                       descriptors.size() == keypoints.size() &&
                       keypoints.size() <= static_cast<size_t>(params.max_keypoints);

    std::cout << (valid ? "PASS" : "FAIL") << ": " << path
              << " | input=" << width << 'x' << height
              << " | keypoints=" << keypoints.size()
              << " | descriptors=" << descriptors.size() << '\n';
    return valid;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: stage13_real_image_test.exe <image> [image ...]\n";
        return 2;
    }

    bool all_ok = true;
    for (int i = 1; i < argc; ++i) {
        all_ok = run_one(argv[i]) && all_ok;
    }
    return all_ok ? 0 : 1;
}
