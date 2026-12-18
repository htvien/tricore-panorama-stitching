// File: verify_dump.h
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: Không
// Mục đích: Khai báo hàm xuất các hiện vật trung gian (--dump) phục vụ kiểm định nhất quán giữa các phiên bản

#pragma once

#include "common.h"
#include <string>
#include <vector>

namespace tricore {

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
);

} // namespace tricore
