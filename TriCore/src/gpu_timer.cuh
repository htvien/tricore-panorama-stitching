// File: gpu_timer.cuh
// Tác giả: Nhóm 17 - TriCore
// Tham khảo: NVIDIA CUDA Programming Guide (CUDA Events Timing)
// Mục đích: Quản lý sự kiện CUDA Event phục vụ đo thời gian chuẩn xác cho từng stage và truyền dữ liệu (H2D, D2H)

#pragma once

#include "cuda_utils.cuh"
#include <algorithm>
#include <string>
#include <array>

namespace tricore {

/**
 * @brief Bộ đo thời gian từng giai đoạn bằng cudaEvent (không phụ thuộc chrono máy chủ).
 * Hỗ trợ đo cả stage đơn luồng (1 stream) và stage đa luồng bất đồng bộ (2 streams song song)
 * mà không chèn hàng rào đồng bộ nhân tạo làm mất tính song song giữa các stream.
 */
class StageTimer {
public:
    static constexpr int kMaxStages = 8;

#if TRICORE_CUDA_AVAILABLE
    cudaEvent_t start_events_[kMaxStages]{};
    cudaEvent_t stop_events_[kMaxStages]{};
    cudaEvent_t start_events_b_[kMaxStages]{};
    cudaEvent_t stop_events_b_[kMaxStages]{};
    bool recorded_start_[kMaxStages]{};
    bool recorded_stop_[kMaxStages]{};
    bool recorded_dual_[kMaxStages]{};
#endif

    StageTimer() {
#if TRICORE_CUDA_AVAILABLE
        for (int i = 0; i < kMaxStages; ++i) {
            CUDA_CHECK(cudaEventCreate(&start_events_[i]));
            CUDA_CHECK(cudaEventCreate(&stop_events_[i]));
            CUDA_CHECK(cudaEventCreate(&start_events_b_[i]));
            CUDA_CHECK(cudaEventCreate(&stop_events_b_[i]));
            recorded_start_[i] = false;
            recorded_stop_[i] = false;
            recorded_dual_[i] = false;
        }
#endif
    }

    ~StageTimer() {
#if TRICORE_CUDA_AVAILABLE
        for (int i = 0; i < kMaxStages; ++i) {
            cudaEventDestroy(start_events_[i]);
            cudaEventDestroy(stop_events_[i]);
            cudaEventDestroy(start_events_b_[i]);
            cudaEventDestroy(stop_events_b_[i]);
        }
#endif
    }

    void begin(int stage_idx, cudaStream_t stream = 0) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages) {
            CUDA_CHECK(cudaEventRecord(start_events_[stage_idx], stream));
            recorded_start_[stage_idx] = true;
            recorded_dual_[stage_idx] = false;
        }
#else
        (void)stage_idx; (void)stream;
#endif
    }

    void end(int stage_idx, cudaStream_t stream = 0) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages) {
            CUDA_CHECK(cudaEventRecord(stop_events_[stage_idx], stream));
            recorded_stop_[stage_idx] = true;
        }
#else
        (void)stage_idx; (void)stream;
#endif
    }

    void begin_dual(int stage_idx, cudaStream_t streamA, cudaStream_t streamB) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages) {
            CUDA_CHECK(cudaEventRecord(start_events_[stage_idx], streamA));
            CUDA_CHECK(cudaEventRecord(start_events_b_[stage_idx], streamB));
            recorded_start_[stage_idx] = true;
            recorded_dual_[stage_idx] = true;
        }
#else
        (void)stage_idx; (void)streamA; (void)streamB;
#endif
    }

    void end_dual(int stage_idx, cudaStream_t streamA, cudaStream_t streamB) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages) {
            CUDA_CHECK(cudaEventRecord(stop_events_[stage_idx], streamA));
            CUDA_CHECK(cudaEventRecord(stop_events_b_[stage_idx], streamB));
            recorded_stop_[stage_idx] = true;
        }
#else
        (void)stage_idx; (void)streamA; (void)streamB;
#endif
    }

    float elapsed_ms(int stage_idx) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages && recorded_start_[stage_idx] && recorded_stop_[stage_idx]) {
            CUDA_CHECK(cudaEventSynchronize(stop_events_[stage_idx]));
            if (!recorded_dual_[stage_idx]) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start_events_[stage_idx], stop_events_[stage_idx]));
                return ms;
            }
            CUDA_CHECK(cudaEventSynchronize(stop_events_b_[stage_idx]));
            float d_aa = 0.0f, d_bb = 0.0f, d_ab = 0.0f, d_ba = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&d_aa, start_events_[stage_idx], stop_events_[stage_idx]));
            CUDA_CHECK(cudaEventElapsedTime(&d_bb, start_events_b_[stage_idx], stop_events_b_[stage_idx]));
            CUDA_CHECK(cudaEventElapsedTime(&d_ab, start_events_[stage_idx], stop_events_b_[stage_idx]));
            CUDA_CHECK(cudaEventElapsedTime(&d_ba, start_events_b_[stage_idx], stop_events_[stage_idx]));
            return std::max({0.0f, d_aa, d_bb, d_ab, d_ba});
        }
#else
        (void)stage_idx;
#endif
        return 0.0f;
    }
};

/**
 * @brief Truy vấn tên của GPU hiện tại đang kích hoạt.
 */
inline std::string get_current_gpu_name() {
#if TRICORE_CUDA_AVAILABLE
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            return std::string(prop.name);
        }
    }
#endif
    return "CPU / Host";
}

} // namespace tricore
