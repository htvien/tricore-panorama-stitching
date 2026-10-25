// File: versions.h
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo bên ngoài: Không
// Mục đích: Khai báo điểm khởi chạy đường ống xử lý cho các phiên bản tuần tự và song song

#pragma once

#include "common.h"

namespace tricore {

/**
 * @brief V0: Phiên bản cơ sở thuần tuần tự (Chạy đơn luồng trên CPU).
 * Đáp ứng yêu cầu giữa kỳ: không đa luồng, không OpenMP, không dùng chỉ thị SIMD thủ công.
 */
bool run_v0(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V1: Phiên bản CUDA cơ bản (Cột mốc đồ án cuối kỳ của Nhóm 17).
 * TODO: Chuyển từng kernel tính toán lên GPU (1 luồng trên mỗi pixel/điểm đặc trưng), sử dụng bộ nhớ toàn cục (global memory).
 */
bool run_v1(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V2: Phiên bản CUDA tối ưu với Bộ nhớ chia sẻ (Shared Memory) và Truy cập bộ nhớ kết hợp (Coalesced Memory).
 * TODO: Áp dụng tích chập dạng ô (tiled convolution) cho bộ lọc mờ, phép thu giảm (reduction) mức warp cho so khớp.
 */
bool run_v2(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V3: Phiên bản CUDA nâng cao (CUDA Streams, thực thi đồng thời, chỉ thị nội tại Warp/Tensor).
 * TODO: Gối đầu truyền dữ liệu với xử lý tính toán, dùng luồng stream bất đồng bộ để trích xuất đặc trưng song song cho 2 ảnh.
 */
bool run_v3(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

} // namespace tricore
