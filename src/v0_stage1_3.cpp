// File: v0_stage1_3.cpp
// Tác giả: Cao Quốc Tuấn
// Mục đích: Cài đặt tuần tự CPU các giai đoạn 1-3 (tiền xử lý, phát hiện góc Harris và mô tả đặc trưng BRIEF).
// Tham khảo thuật toán: Harris & Stephens (1988); Calonder et al. (2010), BRIEF.

#include "v0_stages.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tricore {

namespace {

inline int clamp_index(int value, int low, int high) {
    return std::max(low, std::min(value, high));
}

inline uint8_t clamp_u8(float value) {
    value = std::max(0.0f, std::min(255.0f, value));
    return static_cast<uint8_t>(std::lround(value));
}

inline float gray_value(const Image& image, int x, int y) {
    x = clamp_index(x, 0, image.width - 1);
    y = clamp_index(y, 0, image.height - 1);
    return static_cast<float>(image.at(x, y, 0));
}

struct Offset {
    int dx;
    int dy;
};

std::array<Offset, 512> make_brief_pattern(int patch_size) {
    std::array<Offset, 512> pattern{};
    const int radius = std::max(1, patch_size / 2);
    uint32_t state = 0x13579BDFu;

    auto next_offset = [&]() {
        state = state * 1664525u + 1013904223u;
        const int span = 2 * radius + 1;
        return static_cast<int>(state % static_cast<uint32_t>(span)) - radius;
    };

    for (Offset& offset : pattern) {
        offset.dx = next_offset();
        offset.dy = next_offset();
    }
    return pattern;
}

} // namespace

void to_gray(const Image& in, Image& out_gray) {
    if (in.empty()) {
        out_gray = Image{};
        return;
    }

    out_gray.allocate(in.width, in.height, 1);
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            const size_t input_index =
                (static_cast<size_t>(y) * in.width + x) * in.channels;
            const size_t output_index = static_cast<size_t>(y) * in.width + x;

            if (in.channels >= 3) {
                const float r = static_cast<float>(in.data[input_index]);
                const float g = static_cast<float>(in.data[input_index + 1]);
                const float b = static_cast<float>(in.data[input_index + 2]);
                out_gray.data[output_index] = clamp_u8(0.299f * r + 0.587f * g + 0.114f * b);
            } else {
                out_gray.data[output_index] = in.data[input_index];
            }
        }
    }
}

void gaussian_blur(const Image& in, Image& out_blur, float sigma, int radius) {
    if (in.empty()) {
        out_blur = Image{};
        return;
    }
    if (sigma <= 0.0f || radius <= 0) {
        out_blur = in;
        return;
    }

    out_blur.allocate(in.width, in.height, 1);

    std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
    float kernel_sum = 0.0f;
    const float denominator = 2.0f * sigma * sigma;
    for (int i = -radius; i <= radius; ++i) {
        const float weight = std::exp(-(static_cast<float>(i * i)) / denominator);
        kernel[static_cast<size_t>(i + radius)] = weight;
        kernel_sum += weight;
    }
    for (float& weight : kernel) {
        weight /= kernel_sum;
    }

    const size_t pixel_count = static_cast<size_t>(in.width) * in.height;
    std::vector<float> horizontal(pixel_count, 0.0f);

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int sample_x = clamp_index(x + k, 0, in.width - 1);
                sum += kernel[static_cast<size_t>(k + radius)] * gray_value(in, sample_x, y);
            }
            horizontal[static_cast<size_t>(y) * in.width + x] = sum;
        }
    }

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int sample_y = clamp_index(y + k, 0, in.height - 1);
                sum += kernel[static_cast<size_t>(k + radius)] *
                       horizontal[static_cast<size_t>(sample_y) * in.width + x];
            }
            out_blur.at(x, y) = clamp_u8(sum);
        }
    }
}

void detect_keypoints(const Image& gray_img, std::vector<Keypoint>& keypoints, const Params& params) {
    keypoints.clear();
    if (gray_img.empty() || gray_img.channels < 1 || params.max_keypoints <= 0) {
        return;
    }

    const int width = gray_img.width;
    const int height = gray_img.height;
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<float> ix(count, 0.0f);
    std::vector<float> iy(count, 0.0f);
    std::vector<float> sxx(count, 0.0f);
    std::vector<float> syy(count, 0.0f);
    std::vector<float> sxy(count, 0.0f);
    std::vector<float> response(count, 0.0f);

    // Đạo hàm Sobel. Giá trị biên được xử lý bằng hàm gray_value().
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const float gx =
                -gray_value(gray_img, x - 1, y - 1) + gray_value(gray_img, x + 1, y - 1) +
                -2.0f * gray_value(gray_img, x - 1, y) + 2.0f * gray_value(gray_img, x + 1, y) +
                -gray_value(gray_img, x - 1, y + 1) + gray_value(gray_img, x + 1, y + 1);
            const float gy =
                -gray_value(gray_img, x - 1, y - 1) - 2.0f * gray_value(gray_img, x, y - 1) -
                gray_value(gray_img, x + 1, y - 1) + gray_value(gray_img, x - 1, y + 1) +
                2.0f * gray_value(gray_img, x, y + 1) + gray_value(gray_img, x + 1, y + 1);

            const size_t index = static_cast<size_t>(y) * width + x;
            ix[index] = gx;
            iy[index] = gy;
            sxx[index] = gx * gx;
            syy[index] = gy * gy;
            sxy[index] = gx * gy;
        }
    }

    // Làm mượt ma trận cấu trúc bằng kernel tách được [1, 2, 1] / 4.
    const float smooth_kernel[3] = {0.25f, 0.5f, 0.25f};
    auto smooth_tensor = [&](const std::vector<float>& input, std::vector<float>& output) {
        std::vector<float> horizontal(count, 0.0f);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float sum = 0.0f;
                for (int k = -1; k <= 1; ++k) {
                    const int sample_x = clamp_index(x + k, 0, width - 1);
                    sum += smooth_kernel[k + 1] * input[static_cast<size_t>(y) * width + sample_x];
                }
                horizontal[static_cast<size_t>(y) * width + x] = sum;
            }
        }
        output.assign(count, 0.0f);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float sum = 0.0f;
                for (int k = -1; k <= 1; ++k) {
                    const int sample_y = clamp_index(y + k, 0, height - 1);
                    sum += smooth_kernel[k + 1] * horizontal[static_cast<size_t>(sample_y) * width + x];
                }
                output[static_cast<size_t>(y) * width + x] = sum;
            }
        }
    };

    smooth_tensor(sxx, sxx);
    smooth_tensor(syy, syy);
    smooth_tensor(sxy, sxy);

    float max_response = 0.0f;
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const size_t index = static_cast<size_t>(y) * width + x;
            const float determinant = sxx[index] * syy[index] - sxy[index] * sxy[index];
            const float trace = sxx[index] + syy[index];
            const float value = determinant - params.harris_k * trace * trace;
            response[index] = value;
            max_response = std::max(max_response, value);
        }
    }

    if (max_response <= 0.0f) {
        return;
    }

    const float threshold_fraction = std::max(0.0f, params.corner_threshold);
    const float threshold = std::max(threshold_fraction, max_response * threshold_fraction);
    const int window = std::max(1, params.nms_window_size | 1);
    const int nms_radius = window / 2;
    const int descriptor_margin = std::max(1, params.patch_size / 2);
    const int margin = std::max(1 + nms_radius, descriptor_margin);

    std::vector<Keypoint> candidates;
    for (int y = margin; y < height - margin; ++y) {
        for (int x = margin; x < width - margin; ++x) {
            const float current = response[static_cast<size_t>(y) * width + x];
            if (current <= threshold) {
                continue;
            }

            bool local_maximum = true;
            for (int dy = -nms_radius; dy <= nms_radius && local_maximum; ++dy) {
                for (int dx = -nms_radius; dx <= nms_radius; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const float neighbor = response[static_cast<size_t>(y + dy) * width + x + dx];
                    if (neighbor > current) {
                        local_maximum = false;
                        break;
                    }
                }
            }

            if (local_maximum) {
                candidates.emplace_back(static_cast<float>(x), static_cast<float>(y), current, 0.0f);
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Keypoint& a, const Keypoint& b) {
        if (a.response != b.response) {
            return a.response > b.response;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        return a.x < b.x;
    });

    const size_t keep = std::min(candidates.size(), static_cast<size_t>(params.max_keypoints));
    keypoints.assign(candidates.begin(), candidates.begin() + keep);
}

void compute_descriptors(const Image& gray_img, const std::vector<Keypoint>& keypoints,
                         std::vector<Descriptor>& descriptors, const Params& params) {
    descriptors.assign(keypoints.size(), Descriptor{});
    if (gray_img.empty() || gray_img.channels < 1 || keypoints.empty()) {
        return;
    }

    const std::array<Offset, 512> pattern = make_brief_pattern(params.patch_size);
    const int bit_count = std::max(0, std::min(256, params.descriptor_bits));

    for (size_t i = 0; i < keypoints.size(); ++i) {
        const int center_x = static_cast<int>(std::lround(keypoints[i].x));
        const int center_y = static_cast<int>(std::lround(keypoints[i].y));
        Descriptor& descriptor = descriptors[i];
        descriptor.clear();

        for (int bit = 0; bit < bit_count; ++bit) {
            const Offset& first = pattern[static_cast<size_t>(2 * bit)];
            const Offset& second = pattern[static_cast<size_t>(2 * bit + 1)];
            const int x1 = clamp_index(center_x + first.dx, 0, gray_img.width - 1);
            const int y1 = clamp_index(center_y + first.dy, 0, gray_img.height - 1);
            const int x2 = clamp_index(center_x + second.dx, 0, gray_img.width - 1);
            const int y2 = clamp_index(center_y + second.dy, 0, gray_img.height - 1);

            if (gray_img.at(x1, y1) < gray_img.at(x2, y2)) {
                descriptor.words[bit / 64] |= (uint64_t{1} << (bit % 64));
            }
        }
    }
}

} // namespace tricore
