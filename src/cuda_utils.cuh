// File: cuda_utils.cuh
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: CUDA error checking macro, GPU properties query, and event timer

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
// 1. CUDA Error Checking Macro
// ============================================================================

#if TRICORE_CUDA_AVAILABLE
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] at %s:%d code=%d(%s) \"%s\"\n",\
                         __FILE__, __LINE__, static_cast<int>(err),           \
                         cudaGetErrorString(err), #call);                     \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)
#else
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        /* Fallback for non-CUDA compilation environments */                  \
        (void)(call);                                                         \
    } while (0)
#endif

namespace tricore {

// ============================================================================
// 2. CUDA Event Timer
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
// 3. GPU Device Information Query
// ============================================================================

inline void print_gpu_info() {
#if TRICORE_CUDA_AVAILABLE
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cout << "[GPU Info] No CUDA-capable device detected.\n";
        return;
    }

    for (int dev = 0; dev < device_count; ++dev) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        std::cout << "=====================================================\n";
        std::cout << " CUDA Device [" << dev << "]: " << prop.name << "\n";
        std::cout << " Compute Capability    : " << prop.major << "." << prop.minor << "\n";
        std::cout << " Multiprocessors (SMs) : " << prop.multiProcessorCount << "\n";
        std::cout << " Total Global Memory   : "
                  << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0) << " MB\n";
        std::cout << " Shared Memory / Block : " << prop.sharedMemPerBlock / 1024.0 << " KB\n";
        std::cout << " Warp Size             : " << prop.warpSize << "\n";
        std::cout << " Max Threads / Block   : " << prop.maxThreadsPerBlock << "\n";
        std::cout << "=====================================================\n";
    }
#else
    std::cout << "[GPU Info] Host environment compiled without active CUDA SDK.\n";
#endif
}

} // namespace tricore
