// File: main.cu
// Tác giả: Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc (Nhóm 17 - TriCore)
// Nguồn tham khảo bên ngoài: Không
// Mục đích: Phân tích tham số dòng lệnh (CLI), đọc/ghi ảnh STB, điều phối đa phiên bản và đo kiểm hiệu năng (benchmark)

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <filesystem>
#include <charconv>

#include "common.h"
#include "versions.h"
#include "cuda_utils.cuh"
#include "gpu_timer.cuh"
#include "eval_homography.h"
#include "v0_stages.h"
#include "verify_dump.h"

// Thư viện STB phục vụ đọc/ghi tập tin ảnh từ đĩa (tách biệt khỏi thời gian benchmark)
#include "stb_image.h"
#include "stb_image_write.h"

using namespace tricore;

static bool parse_integer(const char* value, int minimum, int& output) {
    const char* end = value + std::strlen(value);
    int parsed = 0;
    const auto result = std::from_chars(value, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end || parsed < minimum) return false;
    output = parsed;
    return true;
}

// Kiến trúc bảng điều phối phiên bản thực thi (Dispatch Table)

using StitchFunction = bool (*)(const Image&, const Image&, Image&, const Params&, StageTimes&);

struct VersionInfo {
    int id;
    const char* name;
    const char* description;
    StitchFunction func;
    bool implemented;
};

#if !TRICORE_CUDA_AVAILABLE
namespace tricore {
bool run_v1(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    std::cerr << "[Error] Phiên bản V1 yêu cầu biên dịch với CUDA (nvcc).\n";
    return false;
}
bool run_v2(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    std::cerr << "[Error] Phiên bản V2 yêu cầu biên dịch với CUDA (nvcc).\n";
    return false;
}
bool run_v3(const Image&, const Image&, Image&, const Params&, StageTimes&) {
    std::cerr << "[Error] Phiên bản V3 yêu cầu biên dịch với CUDA (nvcc).\n";
    return false;
}
} // namespace tricore
#endif

static const VersionInfo kVersionRegistry[] = {
    {0, "V0", "Pure Sequential CPU baseline (single-threaded)", run_v0, true},
    {1, "V1", "Basic CUDA global memory implementation",        run_v1, true},
    {2, "V2", "Shared memory & coalesced access CUDA",          run_v2, true},
    {3, "V3", "Streams, async concurrency & pinned memory",     run_v3, true}
};

static const int kNumVersions = sizeof(kVersionRegistry) / sizeof(kVersionRegistry[0]);

static const VersionInfo* find_version(int v) {
    for (int i = 0; i < kNumVersions; ++i) {
        if (kVersionRegistry[i].id == v) {
            return &kVersionRegistry[i];
        }
    }
    return nullptr;
}

// Các hàm tiện ích đọc/ghi ảnh từ đĩa (Wrapper cho STB)

static bool load_image(const std::string& path, Image& img) {
    int w = 0, h = 0, ch = 0;
    // Luôn ép kiểu về ảnh RGB 3 kênh để xử lý thống nhất
    uint8_t* raw = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!raw) {
        std::cerr << "[Error] Failed to load image: " << path
                  << " (Reason: " << stbi_failure_reason() << ")\n";
        return false;
    }

    img.allocate(w, h, 3);
    std::memcpy(img.data.data(), raw, static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return true;
}

static bool save_image(const std::string& path, const Image& img) {
    if (img.empty()) {
        std::cerr << "[Error] Cannot save empty image to " << path << "\n";
        return false;
    }

    int success = 0;
    std::string ext;
    size_t dot = path.rfind('.');
    if (dot != std::string::npos) {
        ext = path.substr(dot);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    if (ext == ".jpg" || ext == ".jpeg") {
        success = stbi_write_jpg(path.c_str(), img.width, img.height, img.channels, img.data.data(), 90);
    } else {
        // Mặc định lưu định dạng PNG
        success = stbi_write_png(path.c_str(), img.width, img.height, img.channels, img.data.data(),
                                 img.width * img.channels);
    }

    if (!success) {
        std::cerr << "[Error] Failed to write image output to " << path << "\n";
        return false;
    }
    return true;
}

// Hiển thị hướng dẫn sử dụng dòng lệnh

static void print_usage(const char* prog) {
    std::cout << "TriCore Panorama Stitcher (Group 17 - CSC14120)\n";
    std::cout << "Usage:\n";
    std::cout << "  " << prog << " <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]\n\n";
    std::cout << "Evaluation Mode:\n";
    std::cout << "  " << prog << " --eval-synthetic <test_image> <H_warp_file> [--max-error-px E] [--save-synthetic DIR]\n\n";
    std::cout << "Registered Versions:\n";
    for (int i = 0; i < kNumVersions; ++i) {
        std::cout << "  Version " << kVersionRegistry[i].id << " ["
                  << (kVersionRegistry[i].implemented ? "ACTIVE" : "PLANNED") << "]: "
                  << kVersionRegistry[i].description << "\n";
    }
    std::cout << "\nOptions:\n";
    std::cout << "  --version <V>  Algorithm optimization tier (0: Sequential CPU)\n";
    std::cout << "  --runs <N>     Number of timed benchmark repetitions (default: 5)\n";
    std::cout << "  --projection <planar|cylindrical>  Output surface (default: planar)\n";
    std::cout << "  --focal-px <F> Positive focal length in input pixels; cylindrical only (default: A width)\n";
    std::cout << "  --dump <DIR>   Export intermediate stage artifacts for verification (outside timing)\n";
}

// Bộ xử lý chế độ đánh giá sai số Homography trên ảnh tổng hợp

static int run_synthetic_eval(const std::string& img_path, const std::string& h_gt_path,
                              double max_error_px, const std::string& artifact_dir) {
    std::cout << "=====================================================\n";
    std::cout << " Synthetic Homography Evaluation Mode\n";
    std::cout << "=====================================================\n";

    Image img;
    if (!load_image(img_path, img)) {
        return EXIT_FAILURE;
    }

    Homography H_gt;
    if (!load_homography_file(h_gt_path, H_gt)) {
        return EXIT_FAILURE;
    }

    std::cout << "[Info] Loaded test image: " << img.width << "x" << img.height << "\n";
    std::cout << "[Info] Ground truth H matrix loaded.\n";

    const Homography H_warp = H_gt;
    Image reference, synthetic;
    if (!make_synthetic_pair(img, H_warp, reference, synthetic, H_gt)) {
        std::cerr << "[Error] Cannot construct crop + warp synthetic pair.\n";
        return EXIT_FAILURE;
    }
    std::cout << "[Synthetic] two overlapping 75%-width crops; warp B_crop -> B_warped\n";
    std::cout << "[Synthetic] H_gt = T_crop * inverse(H_warp), B_warped -> A\n";
    std::cout << "H_gt:";
    for (double v : H_gt.h) std::cout << " " << v;
    std::cout << "\n";
    if (!artifact_dir.empty()) {
        std::error_code error;
        std::filesystem::create_directories(artifact_dir, error);
        if (error || !save_image(artifact_dir + "/A.png", reference)
            || !save_image(artifact_dir + "/B.png", synthetic)
            || !save_homography_file(artifact_dir + "/H_gt.txt", H_gt)) return EXIT_FAILURE;
    }
    Params params;
    Image grayA, grayB, blurA, blurB;
    to_gray(reference, grayA); to_gray(synthetic, grayB);
    gaussian_blur(grayA, blurA, params.blur_sigma, params.blur_radius);
    gaussian_blur(grayB, blurB, params.blur_sigma, params.blur_radius);
    std::vector<Keypoint> a, b;
    std::vector<Descriptor> da, db;
    detect_keypoints(blurA, a, params); detect_keypoints(blurB, b, params);
    compute_descriptors(blurA, a, da, params); compute_descriptors(blurB, b, db, params);
    std::vector<Match> matches;
    match_descriptors(da, db, matches, params);
    Homography H_est;
    std::vector<int> inliers;
    if (!estimate_homography_ransac(a, b, matches, H_est, inliers, params)) {
        std::cerr << "[Error] Synthetic estimation failed; matches=" << matches.size() << "\n";
        return EXIT_FAILURE;
    }
    std::cout << "Matches: " << matches.size() << " | Inliers: " << inliers.size() << "\n";
    std::cout << "H_est (B -> A):";
    for (double v : H_est.h) std::cout << " " << v;
    std::cout << "\n";
    HomographyEvalResult eval = evaluate_homography(H_est, H_gt, reference.width, reference.height);

    std::cout << "Mean Corner Reprojection Error : " << eval.mean_corner_error_px << " px\n";
    std::cout << "Max Corner Reprojection Error  : " << eval.max_corner_error_px << " px\n";
    std::cout << "Mean Grid (10x10) Error        : " << eval.mean_grid_error_px << " px\n";
    std::cout << "EVAL," << matches.size() << "," << inliers.size() << ","
              << eval.mean_corner_error_px << "," << eval.max_corner_error_px << ","
              << eval.mean_grid_error_px << "\n";
    if (!artifact_dir.empty()) {
        Image panorama;
        if (!warp_and_blend(reference, synthetic, H_est, panorama, params)
            || !save_image(artifact_dir + "/panorama.png", panorama)
            || !save_homography_file(artifact_dir + "/H_est.txt", H_est)) return EXIT_FAILURE;
    }
    const bool passed = eval.success && std::isfinite(eval.mean_grid_error_px)
                        && std::isfinite(eval.max_corner_error_px)
                        && eval.max_corner_error_px <= max_error_px
                        && eval.mean_grid_error_px <= max_error_px;
    std::cout << "Synthetic " << (passed ? "PASS" : "FAIL")
              << " (max corner and mean grid <= " << max_error_px << " px)\n";
    std::cout << "=====================================================\n";
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

// Hàm khởi nhập chính (main)

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Kiểm tra chế độ đánh giá ảnh nhân tạo: --eval-synthetic <img_path> <H_gt_file>
    if (std::string(argv[1]) == "--eval-synthetic") {
        if (argc < 4) {
            std::cerr << "[Error] Missing arguments for --eval-synthetic.\n";
            std::cerr << "Usage: " << argv[0] << " --eval-synthetic <test_image> <H_gt_file>\n";
            return EXIT_FAILURE;
        }
        double max_error_px = 3.0;
        std::string artifact_dir;
        for (int i = 4; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--save-synthetic" && i+1 < argc) { artifact_dir = argv[++i]; continue; }
            if (option != "--max-error-px" || i+1 >= argc) {
                std::cerr << "[Error] Expected --max-error-px E or --save-synthetic DIR.\n"; return EXIT_FAILURE;
            }
            char* end = nullptr;
            const char* value = argv[++i];
            max_error_px = std::strtod(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(max_error_px) || max_error_px <= 0) {
                std::cerr << "[Error] max-error-px must be positive and finite.\n"; return EXIT_FAILURE;
            }
        }
        return run_synthetic_eval(argv[2], argv[3], max_error_px, artifact_dir);
    }

    // Cú pháp dòng lệnh thông thường: ./stitch <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]
    if (argc < 6) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    std::string left_path  = argv[1];
    std::string right_path = argv[2];
    std::string out_path   = argv[3];

    int target_version = -1;
    int num_runs = 5;
    Params params;
    bool focal_given = false;

    // Phân tích các tham số tùy chọn bắt đầu từ argv[4]
    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--version" && i + 1 < argc) {
            if (!parse_integer(argv[++i], 0, target_version)) {
                std::cerr << "[Error] version must be a nonnegative integer.\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--runs" && i + 1 < argc) {
            if (!parse_integer(argv[++i], 1, num_runs)) {
                std::cerr << "[Error] runs must be a positive integer.\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--projection" && i + 1 < argc) {
            const std::string surface = argv[++i];
            if (surface != "planar" && surface != "cylindrical") {
                std::cerr << "[Error] projection must be planar or cylindrical.\n";
                return EXIT_FAILURE;
            }
            params.cylindrical = surface == "cylindrical";
        } else if (arg == "--focal-px" && i + 1 < argc) {
            char* end = nullptr;
            const char* value = argv[++i];
            params.focal_px = std::strtod(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(params.focal_px) || params.focal_px <= 0) {
                std::cerr << "[Error] focal-px must be positive and finite.\n";
                return EXIT_FAILURE;
            }
            focal_given = true;
        } else if (arg == "--dump" && i + 1 < argc) {
            params.dump_dir = argv[++i];
        } else {
            std::cerr << "[Error] Unrecognized or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (focal_given && !params.cylindrical) {
        std::cerr << "[Error] focal-px requires --projection cylindrical.\n";
        return EXIT_FAILURE;
    }
    if (target_version < 0) {
        std::cerr << "[Error] Mandatory option '--version <V>' missing.\n";
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Tra cứu phiên bản trong bảng điều phối
    const VersionInfo* ver_info = find_version(target_version);
    if (!ver_info) {
        std::cerr << "[Error] Unknown version " << target_version << " requested.\n";
        return EXIT_FAILURE;
    }

    if (!ver_info->implemented) {
        std::cerr << "[Error] Version " << target_version << " (" << ver_info->name << ": "
                  << ver_info->description << ") is NOT IMPLEMENTED yet.\n";
        std::cerr << "Please select an active version (e.g., --version 0 for Sequential CPU).\n";
        return EXIT_FAILURE;
    }

    if (target_version > 0) {
        print_gpu_info();
    }

    // 1. Nạp ảnh từ đĩa (thao tác I/O này được tách riêng, không tính vào benchmark)
    std::cout << "[Setup] Loading input images...\n";
    Image imgA, imgB;
    if (!load_image(left_path, imgA) || !load_image(right_path, imgB)) {
        return EXIT_FAILURE;
    }

    std::cout << "[Setup] Image A (Left)  : " << imgA.width << "x" << imgA.height << " (" << imgA.channels << " ch)\n";
    std::cout << "[Setup] Image B (Right) : " << imgB.width << "x" << imgB.height << " (" << imgB.channels << " ch)\n";
    std::cout << "[Setup] Benchmark target: Version " << ver_info->id << " (" << ver_info->name << ")\n";
    std::cout << "[Setup] Number of runs  : 1 warm-up + " << num_runs << " timed runs\n";

    std::cout << "[Projection] " << (params.cylindrical ? "cylindrical" : "planar");
    if (params.cylindrical) std::cout << " focal_px=" << (params.focal_px == 0 ? imgA.width : params.focal_px);
    std::cout << "\n";
    Image result_img;
    StageTimes dummy_times;

    // 2. Chạy khởi động (Warm-Up: làm ấm cache CPU, bộ dự đoán rẽ nhánh và khởi tạo context GPU)
    std::cout << "[Warm-up] Executing warm-up iteration...\n";
    bool warm_ok = ver_info->func(imgA, imgB, result_img, params, dummy_times);
    if (!warm_ok) {
        std::cerr << "[Error] Warm-up iteration failed.\n";
        return EXIT_FAILURE;
    }

    // 3. Thực hiện các lượt chạy đo thời gian chính thức
    std::vector<StageTimes> run_times(num_runs);
    for (int r = 0; r < num_runs; ++r) {
        bool ok = ver_info->func(imgA, imgB, result_img, params, run_times[r]);
        if (!ok) {
            std::cerr << "[Error] Benchmark run " << (r + 1) << " failed.\n";
            return EXIT_FAILURE;
        }

        if (run_times[r].kernel_total_ms == 0.0) {
            run_times[r].kernel_total_ms = run_times[r].stage1_gray_blur_ms +
                                          run_times[r].stage2_keypoint_ms +
                                          run_times[r].stage3_descriptor_ms +
                                          run_times[r].stage4_matching_ms +
                                          run_times[r].stage5_homography_ms +
                                          run_times[r].stage6_warp_blend_ms;
        }
        if (run_times[r].gpu_name.empty() || run_times[r].gpu_name == "CPU") {
            run_times[r].gpu_name = (target_version == 0) ? "CPU" : get_current_gpu_name();
        }

        // Xuất dòng dữ liệu CSV định dạng máy có thể phân tích được cho lượt chạy này:
        // CSV, phiên bản, chiều rộng, chiều cao, thời gian từng stage (1-6), transfer_ms, total_ms, h2d_ms, d2h_ms, kernel_total_ms, gpu_name
        std::cout << "CSV,"
                  << target_version << ","
                  << imgA.width << ","
                  << imgA.height << ","
                  << std::fixed << std::setprecision(4)
                  << run_times[r].stage1_gray_blur_ms << ","
                  << run_times[r].stage2_keypoint_ms << ","
                  << run_times[r].stage3_descriptor_ms << ","
                  << run_times[r].stage4_matching_ms << ","
                  << run_times[r].stage5_homography_ms << ","
                  << run_times[r].stage6_warp_blend_ms << ","
                  << run_times[r].transfer_ms << ","
                  << run_times[r].total_ms << ","
                  << run_times[r].h2d_ms << ","
                  << run_times[r].d2h_ms << ","
                  << run_times[r].kernel_total_ms << ","
                  << run_times[r].gpu_name << "\n";
    }

    // 4. Thống kê kết quả đo (Trung bình, Nhỏ nhất, Lớn nhất)
    auto compute_stats = [num_runs](const auto& getter) {
        double sum = 0.0, vmin = 1e18, vmax = -1.0;
        for (int i = 0; i < num_runs; ++i) {
            double v = getter(i);
            sum += v;
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
        return std::make_tuple(sum / num_runs, vmin, vmax);
    };

    auto [s1_avg, s1_min, s1_max] = compute_stats([&](int i){ return run_times[i].stage1_gray_blur_ms; });
    auto [s2_avg, s2_min, s2_max] = compute_stats([&](int i){ return run_times[i].stage2_keypoint_ms; });
    auto [s3_avg, s3_min, s3_max] = compute_stats([&](int i){ return run_times[i].stage3_descriptor_ms; });
    auto [s4_avg, s4_min, s4_max] = compute_stats([&](int i){ return run_times[i].stage4_matching_ms; });
    auto [s5_avg, s5_min, s5_max] = compute_stats([&](int i){ return run_times[i].stage5_homography_ms; });
    auto [s6_avg, s6_min, s6_max] = compute_stats([&](int i){ return run_times[i].stage6_warp_blend_ms; });
    auto [kt_avg, kt_min, kt_max] = compute_stats([&](int i){ return run_times[i].kernel_total_ms; });
    auto [h2d_avg, h2d_min, h2d_max] = compute_stats([&](int i){ return run_times[i].h2d_ms; });
    auto [d2h_avg, d2h_min, d2h_max] = compute_stats([&](int i){ return run_times[i].d2h_ms; });
    auto [tr_avg, tr_min, tr_max] = compute_stats([&](int i){ return run_times[i].transfer_ms; });
    auto [tot_avg, tot_min, tot_max] = compute_stats([&](int i){ return run_times[i].total_ms; });

    const std::string gpu_label = run_times.empty() ? "CPU" : run_times[0].gpu_name;

    // 5. In bảng kết quả tổng quan định dạng trực quan
    std::cout << "\n=======================================================================\n";
    std::cout << " BENCHMARK RESULTS SUMMARY: " << ver_info->name << " (" << ver_info->description << ")\n";
    std::cout << " Device / GPU    : " << gpu_label << "\n";
    std::cout << " Input Resolution: " << imgA.width << "x" << imgA.height << " | Runs: " << num_runs << "\n";
    std::cout << "-----------------------------------------------------------------------\n";
    std::cout << std::left  << std::setw(28) << "Stage"
              << std::right << std::setw(12) << "Avg (ms)"
              << std::right << std::setw(12) << "Min (ms)"
              << std::right << std::setw(12) << "Max (ms)"
              << std::right << std::setw(10) << "Share (%)\n";
    std::cout << "-----------------------------------------------------------------------\n";

    // Bản sao thường: C++17 không cho lambda bắt structured binding (nvcc cảnh báo #3357-D).
    const double total_avg = tot_avg;
    auto print_row = [total_avg](const char* name, double avg, double min, double max) {
        double share = (total_avg > 0.0) ? (avg / total_avg * 100.0) : 0.0;
        std::cout << std::left  << std::setw(28) << name
                  << std::right << std::setw(12) << std::fixed << std::setprecision(3) << avg
                  << std::right << std::setw(12) << std::fixed << std::setprecision(3) << min
                  << std::right << std::setw(12) << std::fixed << std::setprecision(3) << max
                  << std::right << std::setw(9)  << std::fixed << std::setprecision(1) << share << "%\n";
    };

    print_row("Stage 1 (Gray + Blur)",   s1_avg, s1_min, s1_max);
    print_row("Stage 2 (Keypoints)",     s2_avg, s2_min, s2_max);
    print_row("Stage 3 (Descriptors)",   s3_avg, s3_min, s3_max);
    print_row("Stage 4 (Matching)",      s4_avg, s4_min, s4_max);
    print_row("Stage 5 (RANSAC H)",      s5_avg, s5_min, s5_max);
    print_row("Stage 6 (Warp & Blend)",  s6_avg, s6_min, s6_max);
    std::cout << "-----------------------------------------------------------------------\n";
    print_row("Total Kernel / Stage Time", kt_avg, kt_min, kt_max);
    print_row("H2D Transfer (Host->Dev)",  h2d_avg, h2d_min, h2d_max);
    print_row("D2H Transfer (Dev->Host)",  d2h_avg, d2h_min, d2h_max);
    print_row("Transfers (Total H2D+D2H)", tr_avg, tr_min, tr_max);
    std::cout << "-----------------------------------------------------------------------\n";
    print_row("End-to-End Total Time",     tot_avg, tot_min, tot_max);
    std::cout << "=======================================================================\n";

    // 6. Lưu ảnh ghép toàn cảnh đầu ra (không tính vào thời gian benchmark)
    std::cout << "[Output] Saving stitched panorama to " << out_path << "...\n";
    if (!save_image(out_path, result_img)) {
        return EXIT_FAILURE;
    }
    std::cout << "[Output] Successfully written: " << result_img.width << "x" << result_img.height << "\n";

    return EXIT_SUCCESS;
}
