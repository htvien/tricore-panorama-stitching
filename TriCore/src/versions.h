// File: versions.h
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo bên ngoài: Không
// Mục đích: Khai báo điểm khởi chạy đường ống xử lý cho các phiên bản tuần tự và song song

#pragma once

#include <iostream>
#include "common.h"

namespace tricore {

/**
 * @brief V0: Phiên bản cơ sở thuần tuần tự (Chạy đơn luồng trên CPU).
 */
bool run_v0(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V1: Phiên bản CUDA cơ bản (Global Memory).
 */
bool run_v1(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V2: Phiên bản CUDA tối ưu với Bộ nhớ chia sẻ (Shared Memory) và Truy cập bộ nhớ kết hợp (Coalesced Memory).
 */
bool run_v2(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V3: Phiên bản CUDA nâng cao (CUDA Streams, thực thi đồng thời, Pinned Host Memory).
 */
bool run_v3(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

} // namespace tricore
