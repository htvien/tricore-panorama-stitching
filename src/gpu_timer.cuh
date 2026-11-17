// File: gpu_timer.cuh
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo: NVIDIA CUDA Programming Guide (CUDA Events Timing)
// Mục đích: Quản lý sự kiện CUDA Event phục vụ đo thời gian chuẩn xác cho từng stage và truyền dữ liệu (H2D, D2H)

#pragma once

#include "cuda_utils.cuh"
#include <string>
#include <array>

namespace tricore {

/**
 * @brief Bộ đo thời gian từng giai đoạn bằng cudaEvent (không phụ thuộc chrono máy chủ).
 * Đảm bảo quy tắc đo của đề bài: mỗi stage được bọc bởi cặp event start/stop trên đúng stream.
 */
class StageTimer {
public:
    static constexpr int kMaxStages = 8;

#if TRICORE_CUDA_AVAILABLE
    cudaEvent_t start_events_[kMaxStages]{};
    cudaEvent_t stop_events_[kMaxStages]{};
    bool recorded_start_[kMaxStages]{};
    bool recorded_stop_[kMaxStages]{};
#endif

    StageTimer() {
#if TRICORE_CUDA_AVAILABLE
        for (int i = 0; i < kMaxStages; ++i) {
            CUDA_CHECK(cudaEventCreate(&start_events_[i]));
            CUDA_CHECK(cudaEventCreate(&stop_events_[i]));
            recorded_start_[i] = false;
            recorded_stop_[i] = false;
        }
#endif
    }

    ~StageTimer() {
#if TRICORE_CUDA_AVAILABLE
        for (int i = 0; i < kMaxStages; ++i) {
            cudaEventDestroy(start_events_[i]);
            cudaEventDestroy(stop_events_[i]);
        }
#endif
    }

    void begin(int stage_idx, cudaStream_t stream = 0) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages) {
            CUDA_CHECK(cudaEventRecord(start_events_[stage_idx], stream));
            recorded_start_[stage_idx] = true;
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

    float elapsed_ms(int stage_idx) {
#if TRICORE_CUDA_AVAILABLE
        if (stage_idx >= 0 && stage_idx < kMaxStages && recorded_start_[stage_idx] && recorded_stop_[stage_idx]) {
            CUDA_CHECK(cudaEventSynchronize(stop_events_[stage_idx]));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start_events_[stage_idx], stop_events_[stage_idx]));
            return ms;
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
