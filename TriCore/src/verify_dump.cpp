// File: verify_dump.cpp
// Tác giả: Nhóm 17 - TriCore
// Tham khảo: Không
// Mục đích: Cài đặt xuất các hiện vật trung gian để kịch bản verify_versions.py đối chiếu từng stage

#include "verify_dump.h"
#include <fstream>
#include <iostream>
#include <filesystem>
#include <iomanip>

#include "stb_image_write.h"

namespace tricore {

namespace fs = std::filesystem;

static bool write_binary_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(data), bytes);
    return out.good();
}

bool dump_pipeline_artifacts(
    const std::string& dump_dir,
    const std::string& version_tag,
    const Image& grayA, const Image& grayB,
    const Image& blurA, const Image& blurB,
    const std::vector<Keypoint>& kptsA, const std::vector<Keypoint>& kptsB,
    const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
    const std::vector<Match>& matches,
    const Homography& H,
    const std::vector<int>& inliers,
    const Image& panorama
) {
    if (dump_dir.empty()) return true;

    std::error_code ec;
    fs::create_directories(dump_dir, ec);
    if (ec) {
        std::cerr << "[Error] Cannot create dump directory: " << dump_dir << " (" << ec.message() << ")\n";
        return false;
    }

    std::string prefix = dump_dir + "/";

    // 1. Dữ liệu nhị phân ảnh xám & mờ
    if (!grayA.empty()) write_binary_file(prefix + "gray_A.bin", grayA.data.data(), grayA.size());
    if (!grayB.empty()) write_binary_file(prefix + "gray_B.bin", grayB.data.data(), grayB.size());
    if (!blurA.empty()) write_binary_file(prefix + "blur_A.bin", blurA.data.data(), blurA.size());
    if (!blurB.empty()) write_binary_file(prefix + "blur_B.bin", blurB.data.data(), blurB.size());

    // 2. Điểm đặc trưng (Keypoints CSV)
    auto dump_kpts = [](const std::string& path, const std::vector<Keypoint>& kpts) {
        std::ofstream csv(path);
        csv << "idx,x,y,response,angle\n";
        for (size_t i = 0; i < kpts.size(); ++i) {
            csv << i << "," << std::fixed << std::setprecision(6)
                << kpts[i].x << "," << kpts[i].y << ","
                << kpts[i].response << "," << kpts[i].angle << "\n";
        }
    };
    dump_kpts(prefix + "keypoints_A.csv", kptsA);
    dump_kpts(prefix + "keypoints_B.csv", kptsB);

    // 3. Vector mô tả (Descriptors bin)
    if (!descA.empty()) write_binary_file(prefix + "desc_A.bin", descA.data(), descA.size() * sizeof(Descriptor));
    if (!descB.empty()) write_binary_file(prefix + "desc_B.bin", descB.data(), descB.size() * sizeof(Descriptor));

    // 4. Các cặp so khớp (Matches CSV)
    {
        std::ofstream csv(prefix + "matches.csv");
        csv << "idxA,idxB,distance\n";
        for (const auto& m : matches) {
            csv << m.idxA << "," << m.idxB << "," << std::fixed << std::setprecision(4) << m.distance << "\n";
        }
    }

    // 5. Ma trận Homography (H.txt)
    {
        std::ofstream txt(prefix + "H.txt");
        txt << std::setprecision(16);
        for (int i = 0; i < 9; ++i) {
            txt << H.h[i] << (i % 3 == 2 ? "\n" : " ");
        }
    }

    // 6. Inlier mask / list (inlier_mask.csv)
    {
        std::ofstream csv(prefix + "inlier_mask.csv");
        csv << "match_idx\n";
        for (int idx : inliers) {
            csv << idx << "\n";
        }
    }

    // 7. Ảnh ghép panorama.png
    if (!panorama.empty()) {
        std::string pano_path = prefix + "panorama.png";
        stbi_write_png(pano_path.c_str(), panorama.width, panorama.height,
                       panorama.channels, panorama.data.data(),
                       panorama.width * panorama.channels);
    }

    std::cout << "[Dump] Exported artifacts to " << dump_dir << " for version " << version_tag << "\n";
    return true;
}

} // namespace tricore
