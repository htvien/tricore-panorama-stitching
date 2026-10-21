// File: cuda_utils.cuh
// Tác giả: Nhóm 17 - TriCore
// Nguồn tham khảo bên ngoài: Không
// Mục đích: Macro kiểm tra lỗi CUDA, truy vấn thông số thiết bị GPU và bộ đếm thời gian CudaTimer

#pragma once

#include <cstdio>
#include <cstdlib>
#include <iostream>

#if defined(__CUDACC__) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#define TRICORE_CUDA_AVAILABLE 1
#include <cuda_runtime.h>
#else
#define TRICORE_CUDA_AVAILABLE 0
#endif

// ============================================================================
// 1. Macro kiểm tra lỗi CUDA
// ============================================================================

#if TRICORE_CUDA_AVAILABLE
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] tại %s:%d code=%d(%s) \"%s\"\n",\
                         __FILE__, __LINE__, static_cast<int>(err),           \
                         cudaGetErrorString(err), #call);                     \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)
#else
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        /* Cơ chế dự phòng khi biên dịch ở môi trường không có CUDA SDK */   \
        (void)(call);                                                         \
    } while (0)
#endif

namespace tricore {

// ============================================================================
// 2. Bộ đếm thời gian bằng sự kiện CUDA (CUDA Event Timer)
// ============================================================================

struct CudaTimer {
#if TRICORE_CUDA_AVAILABLE
    cudaEvent_t start_event{};
    cudaEvent_t stop_event{};
    bool running = false;

    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&start_event));
        CUDA_CHECK(cudaEventCreate(&stop_event));
    }

    ~CudaTimer() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_event, stream));
        running = true;
    }

    void stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_event, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_event));
        running = false;
    }

    float elapsed_ms() const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_event, stop_event));
        return ms;
    }
#else
    void start() {}
    void stop() {}
    float elapsed_ms() const { return 0.0f; }
#endif
};

// ============================================================================
// 3. Truy vấn thông tin cấu hình GPU
// ============================================================================

inline void print_gpu_info() {
#if TRICORE_CUDA_AVAILABLE
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cout << "[GPU Info] Không tìm thấy thiết bị hỗ trợ CUDA.\n";
        return;
    }

    for (int dev = 0; dev < device_count; ++dev) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        std::cout << "=====================================================\n";
        std::cout << " Thiết bị CUDA [" << dev << "]: " << prop.name << "\n";
        std::cout << " Khả năng tính toán (Compute Capability) : " << prop.major << "." << prop.minor << "\n";
        std::cout << " Số bộ đa xử lý dòng (SMs)               : " << prop.multiProcessorCount << "\n";
        std::cout << " Bộ nhớ toàn cục (Global Memory)          : "
                  << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0) << " MB\n";
        std::cout << " Bộ nhớ chia sẻ mỗi khối (Shared Mem/Block): " << prop.sharedMemPerBlock / 1024.0 << " KB\n";
        std::cout << " Kích thước Warp (Warp Size)              : " << prop.warpSize << "\n";
        std::cout << " Số luồng tối đa mỗi khối (Max Threads)   : " << prop.maxThreadsPerBlock << "\n";
        std::cout << "=====================================================\n";
    }
#else
    std::cout << "[GPU Info] Môi trường máy chủ được biên dịch mà không kích hoạt CUDA SDK.\n";
#endif
}

} // namespace tricore
