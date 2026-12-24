/**
 * This code is a part of Fulqrum.
 *
 * (C) Copyright IBM 2026.
 *
 * This code is licensed under the Apache License, Version 2.0. You may
 * obtain a copy of this license in the LICENSE.txt file in the root directory
 * of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
 *
 * Any modifications or derivative works of this code must retain this
 * copyright notice, and modified files need to carry a notice indicating
 * that they have been altered from the originals.
 */
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "device/tile_index.cuh"
#include "launch.hpp"

namespace
{

constexpr int kDiagonalThreads = 256;
constexpr std::int64_t kMaxDiagonalBlocks = 65535 * 32;

// Evaluate diagonal element H(a, b, a, b) either from the materialized tile diagonal
// or on-the-fly from alpha/beta 1-body + cross-spin Z-factor tables (requires num_alpha <= 64).
__device__ double diagonal_element(const FqTileGeometry& geometry,
                                   const FqDiagonalTables& tables,
                                   const int a,
                                   const int b)
{
    if(tables.diag_Mb == nullptr)
    {
        return tables.diag_local[fq::device::tile_index(b, geometry.n_a_bra, a)];
    }

    const std::uint64_t alpha = tables.alpha_strings[geometry.bra_a0 + a];
    double cross = 0.0;

    for(int p = 0; p < tables.num_alpha; ++p)
    {
        cross += (1.0 - 2.0 * double((alpha >> p) & 1ull)) *
                 tables.diag_Mb[std::int64_t(p) * geometry.n_b_bra + b];
    }

    return tables.diag_alpha[a] + tables.diag_beta[b] + cross;
}

struct Minimum
{
    double value;
    long long index;

    // Deterministic tie-breaking by smallest flat index.
    __device__ void consider(double candidate, long long position)
    {
        if(candidate < value || (candidate == value && position < index))
        {
            value = candidate;
            index = position;
        }
    }

    __device__ void reduce_warp()
    {
        for(int step = 16; step; step >>= 1)
        {
            const double other = __shfl_down_sync(0xffffffffu, value, step);
            const long long position = __shfl_down_sync(0xffffffffu, index, step);
            consider(other, position);
        }
    }
};

// Two-stage warp + shared-memory block reduction for the minimum diagonal element.
// Non-finite values are mapped to -inf so they win the reduction and alert the host.
__global__ void diagonal_minimum_kernel(const FqTileGeometry geometry,
                                        const FqDiagonalTables tables,
                                        double* minima,
                                        std::int64_t* indices)
{
    const long long count = static_cast<long long>(geometry.n_a_bra) * geometry.n_b_bra;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    Minimum best{CUDART_INF, count};

    for(long long pos = fq::device::thread_column(); pos < count; pos += stride)
    {
        const double value = diagonal_element(
            geometry, tables, int(pos % geometry.n_a_bra), int(pos / geometry.n_a_bra));
        best.consider(isfinite(value) ? value : -CUDART_INF, pos);
    }

    best.reduce_warp();
    __shared__ Minimum warps[kDiagonalThreads / 32];

    if(threadIdx.x % 32 == 0)
    {
        warps[threadIdx.x / 32] = best;
    }

    __syncthreads();

    if(threadIdx.x < 32)
    {
        best =
            threadIdx.x < kDiagonalThreads / 32 ? warps[threadIdx.x] : Minimum{CUDART_INF, count};
        best.reduce_warp();

        if(threadIdx.x == 0)
        {
            minima[blockIdx.x] = best.value;
            indices[blockIdx.x] = best.index;
        }
    }
}

__global__ void __launch_bounds__(kDiagonalThreads) diagonal_kernel(const FqTileGeometry geometry,
                                                                    const FqVectors vectors,
                                                                    const FqDiagonalTables tables)
{
    const std::int64_t n_a = geometry.a_stop - geometry.a_start;
    const std::int64_t n_b = geometry.b_stop - geometry.b_start;
    const std::int64_t stride = std::int64_t(gridDim.x) * blockDim.x;

    for(std::int64_t i = fq::device::thread_column(); i < n_a * n_b; i += stride)
    {
        const int a = geometry.a_start + int(i % n_a);
        const int b = geometry.b_start + int(i / n_a);
        const int a_slot = vectors.alpha_src_slot[a];
        const int b_slot = vectors.beta_src_slot[b];

        if(a_slot < 0 || b_slot < 0)
        {
            continue;
        }

        const double value =
            diagonal_element(geometry, tables, a, b) *
            vectors.src_in[fq::device::tile_index(b_slot, geometry.n_alpha_src_compact, a_slot)];
        vectors.out_local[i] += value;
    }
}

// y = x / (d - shift) for elements offset .. offset + count of the local tile,
// with d from diagonal_element (stored or recomputed). The clamp keeps |d - shift|
// at least 1e-10, as the stored-diagonal Jacobi preconditioner does.
__global__ void __launch_bounds__(kDiagonalThreads)
    diagonal_shifted_inverse_kernel(const FqTileGeometry geometry,
                                    const FqDiagonalTables tables,
                                    const double* x,
                                    double* y,
                                    const std::int64_t offset,
                                    const std::int64_t count,
                                    const double shift)
{
    const std::int64_t stride = std::int64_t(gridDim.x) * blockDim.x;

    for(std::int64_t i = fq::device::thread_column(); i < count; i += stride)
    {
        const std::int64_t j = offset + i;
        const int a = int(j % geometry.n_a_bra);
        const int b = int(j / geometry.n_a_bra);
        const double t = diagonal_element(geometry, tables, a, b) - shift;
        double m = fabs(t);
        m = (m != m || m > 1e-10) ? m : 1e-10;
        y[i] = x[i] / copysign(m, t);
    }
}

} // namespace

extern "C"
{
    int fq_launch_diagonal_minimum(const FqTileGeometry* geometry,
                                   const FqDiagonalTables* tables,
                                   double* minima,
                                   std::int64_t* indices,
                                   int blocks,
                                   void* stream)
    {
        diagonal_minimum_kernel<<<blocks, kDiagonalThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            *geometry, *tables, minima, indices);
        return int(cudaGetLastError());
    }

    int fq_launch_diagonal_shifted_inverse(const FqTileGeometry* geometry,
                                           const FqDiagonalTables* tables,
                                           const double* x,
                                           double* y,
                                           long long offset,
                                           long long count,
                                           double shift,
                                           void* stream)
    {
        if(count <= 0)
        {
            return int(cudaSuccess);
        }

        const std::int64_t blocks = (count + kDiagonalThreads - 1) / kDiagonalThreads;
        const unsigned int grid =
            static_cast<unsigned int>(blocks < kMaxDiagonalBlocks ? blocks : kMaxDiagonalBlocks);
        diagonal_shifted_inverse_kernel<<<grid,
                                          kDiagonalThreads,
                                          0,
                                          static_cast<cudaStream_t>(stream)>>>(
            *geometry, *tables, x, y, offset, count, shift);
        return int(cudaGetLastError());
    }

    int fq_launch_diagonal(const FqTileGeometry* geometry,
                           const FqVectors* vectors,
                           const FqDiagonalTables* tables,
                           void* stream)
    {
        const std::int64_t n = std::int64_t(geometry->a_stop - geometry->a_start) *
                               (geometry->b_stop - geometry->b_start);
        if(n <= 0)
        {
            return int(cudaSuccess);
        }

        const std::int64_t blocks = (n + kDiagonalThreads - 1) / kDiagonalThreads;
        const unsigned int grid =
            static_cast<unsigned int>(blocks < kMaxDiagonalBlocks ? blocks : kMaxDiagonalBlocks);
        diagonal_kernel<<<grid, kDiagonalThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            *geometry, *vectors, *tables);
        return int(cudaGetLastError());
    }
}
