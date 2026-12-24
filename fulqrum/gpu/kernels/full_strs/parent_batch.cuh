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
#pragma once

#include <cstdint>

#include "params.hpp"

namespace fq::full_strs::device
{

// FsMember orbitals: bits 0-7 and 8-14 hold the two orbitals; bit 15 is the sign.
constexpr unsigned int kNegative = 1u << 15;

// The number of clique size buckets. cliques.py holds the matching counter layout.
constexpr int kNumBuckets = 7;

// Returns the bucket of a clique of at least 2 members: bucket b holds sizes 2^(b+1) to
// 2^(b+2) - 1, and the last bucket also holds all larger sizes.
__device__ __forceinline__ int size_bucket(const int size)
{
    const int bucket = 30 - __clz(size);
    return bucket < kNumBuckets ? bucket : kNumBuckets - 1;
}

__device__ __forceinline__ unsigned int first_orbital(const unsigned int orbitals)
{
    return orbitals & 0xff;
}

__device__ __forceinline__ unsigned int second_orbital(const unsigned int orbitals)
{
    return orbitals >> 8 & 0x7f;
}

// Returns the orbitals of a mixed clique member: the alpha orbital, then the beta orbital.
__device__ __forceinline__ std::uint32_t mixed_orbitals(const unsigned int alpha,
                                                        const unsigned int beta)
{
    return first_orbital(alpha) | first_orbital(beta) << 8 | ((alpha ^ beta) & kNegative);
}

__device__ __forceinline__ std::int64_t thread_index()
{
    return std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Returns the parent of a cell.
__device__ __forceinline__ std::int64_t cell_parent(const FsParentBatch& batch,
                                                    const std::int64_t cell)
{
    return batch.first_parent + batch.word_parent[cell >> 6];
}

// Returns the first cell of a parent.
__device__ __forceinline__ std::int64_t first_cell(const FsParentBatch& batch,
                                                   const std::int64_t parent)
{
    return batch.cell_start[parent] - batch.cell_start[batch.first_parent];
}

} // namespace fq::full_strs::device
