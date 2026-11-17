// File: cuda_utils.cuh
// Tác giả: Nhóm 17 - TriCore (Huỳnh Trọng Viên, Cao Quốc Tuấn, Nguyễn Kim Quốc)
// Tham khảo bên ngoài: CUDA Toolkit Documentation (NVIDIA)
// Mục đích: Macro kiểm tra lỗi CUDA, truy vấn thông số thiết bị GPU và bộ đếm thời gian CudaTimer

#pragma once

#include <cstdio>
#include <cstdlib>
#include <iostream>

#ifndef TRICORE_CUDA_AVAILABLE
#if defined(__CUDACC__) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#define TRICORE_CUDA_AVAILABLE 1
#else
#define TRICORE_CUDA_AVAILABLE 0
#endif
#endif

#if TRICORE_CUDA_AVAILABLE
#include <cuda_runtime.h>
#else
typedef void* cudaStream_t;
#endif

// 1. Macro kiểm tra lỗi CUDA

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

// 2. Bộ đếm thời gian bằng sự kiện CUDA (CUDA Event Timer)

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

// 3. Truy vấn thông tin cấu hình GPU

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

// 4. Khởi tạo mẫu BRIEF đồng bộ (LCG seed 0x13579BDFu)

#if TRICORE_CUDA_AVAILABLE
inline std::vector<int2> generate_brief_pattern(int patch_size) {
    std::vector<int2> pattern(512);
    const int radius = std::max(1, patch_size / 2);
    uint32_t state = 0x13579BDFu;
    const int span = 2 * radius + 1;
    for (int i = 0; i < 512; ++i) {
        state = state * 1664525u + 1013904223u;
        pattern[i].x = static_cast<int>(state % static_cast<uint32_t>(span)) - radius;
        state = state * 1664525u + 1013904223u;
        pattern[i].y = static_cast<int>(state % static_cast<uint32_t>(span)) - radius;
    }
    return pattern;
}
#endif

} // namespace tricore
