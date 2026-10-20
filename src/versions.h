// File: versions.h
// Authors: <TODO: member names>
// External sources adapted from: none
// Purpose: Pipeline entry-point declarations for sequential and parallel versions

#pragma once

#include "common.h"

namespace tricore {

/**
 * @brief V0: Pure Sequential Baseline (Single-threaded CPU).
 * Satisfies midterm requirement: no multi-threading, no OpenMP, no hand-written SIMD.
 */
bool run_v0(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V1: Basic CUDA Implementation (Group 17 Final Project Milestone).
 * TODO: Port individual kernels to GPU (1 thread per pixel/keypoint), global memory.
 */
bool run_v1(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V2: Shared Memory & Coalesced Memory CUDA Implementation.
 * TODO: Tiled 2D convolution for blur, warp-level reductions for matching.
 */
bool run_v2(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

/**
 * @brief V3: Advanced CUDA Optimization (CUDA Streams, Concurrency, Tensor/Warp Intrinsics).
 * TODO: Overlap transfers with execution, async streams for dual-image feature extraction.
 */
bool run_v3(const Image& A, const Image& B, Image& out, const Params& params, StageTimes& times);

} // namespace tricore
