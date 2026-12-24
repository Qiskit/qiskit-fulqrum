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

#include <cuda_runtime.h>

#include "launch.hpp"

namespace
{
// Write a matched connection in SoA layout: column indices in output[0..size),
// followed by `Bits` byte planes of differing bit positions at (uint8_t*)(output + size).
template <int Bits>
__device__ __forceinline__ void emit(std::int32_t* output,
                                     long long size,
                                     long long index,
                                     int column,
                                     unsigned long long low,
                                     unsigned long long high)
{
    output[index] = column;
    auto* positions = reinterpret_cast<unsigned char*>(output + size);
#pragma unroll
    for(int bit = 0; bit < Bits; ++bit)
    {
        if(low)
        {
            positions[bit * size + index] = __ffsll(low) - 1;
            low &= low - 1;
        }
        else
        {
            positions[bit * size + index] = __ffsll(high) + 63;
            high &= high - 1;
        }
    }
}

__device__ __forceinline__ unsigned slot_for(std::uint64_t key, unsigned mask)
{
    const auto hash = (key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull;
    return unsigned(hash >> 32) & mask;
}

// Insert src[0..columns) into an open-addressing linear-probing table initialized to -1.
// Caller guarantees columns <= mask (power-of-two table with at least one empty slot).
__global__ void index_tile(const std::uint64_t* src, int columns, int* slots, unsigned mask)
{
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;

    if(column >= unsigned(columns))
    {
        return;
    }

    unsigned slot = slot_for(src[column], mask);

    while(atomicCAS(slots + slot, -1, int(column)) != -1)
    {
        slot = (slot + 1) & mask;
    }
}

__device__ __forceinline__ int
lookup(const std::uint64_t* src, const int* slots, unsigned mask, std::uint64_t candidate)
{
    unsigned slot = slot_for(candidate, mask);
    int column = slots[slot];

    while(column >= 0 && src[column] != candidate)
    {
        slot = (slot + 1) & mask;
        column = slots[slot];
    }

    return column;
}

// Hash-probed connection finder: one warp per bra row tests candidate flip masks against `slots`.
// When `output == nullptr`, counts connections per row into ptr[row + 1]; otherwise fills `output`.
template <int Bits>
__global__ void mask_connections(const std::uint64_t* bra,
                                 int rows,
                                 const std::uint64_t* src,
                                 const int* slots,
                                 unsigned mask,
                                 const std::uint64_t* flips,
                                 int count,
                                 int weight,
                                 std::int64_t* ptr,
                                 std::int32_t* output)
{
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;

    if(row >= rows)
    {
        return;
    }

    const unsigned lane = threadIdx.x % 32;
    const unsigned preceding = (1u << lane) - 1u;
    const auto key = bra[row];
    const auto size = output ? ptr[rows] - ptr[0] : 0;
    auto index = output ? ptr[row] - ptr[0] : 0;

    for(unsigned base = 0; base < unsigned(count); base += 32)
    {
        const unsigned item = base + lane;
        const auto flip = item < unsigned(count) ? flips[item] : 0ull;
        const auto candidate = key ^ flip;
        int column = -1;

        if(item < unsigned(count) && (weight < 0 || __popcll(candidate) == weight))
        {
            column = lookup(src, slots, mask, candidate);
        }

        const unsigned hits = __ballot_sync(0xffffffffu, column >= 0);

        if(output && column >= 0)
        {
            emit<Bits>(output, size, index + __popc(hits & preceding), column, flip, 0);
        }

        index += __popc(hits);
    }

    if(!output && lane == 0)
    {
        ptr[row + 1] = index;
    }
}

// All-pairs Hamming-distance (2 = singles, 4 = doubles) connection finder, one warp per bra row.
// When `Singles` is true, doubles are written starting at `output + 2 * size2` (8 bytes per single
// provides 4-byte alignment past the 4-byte column + 2-byte bit-position planes).
template <int Words, bool Singles, bool Fill>
__global__ void connections(const std::uint64_t* bra,
                            const std::uint64_t* src,
                            int rows,
                            int columns,
                            std::int64_t* ptr2,
                            std::int64_t* ptr4,
                            std::int32_t* output)
{
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;

    if(row >= rows)
    {
        return;
    }

    const unsigned lane = threadIdx.x % 32;
    const unsigned preceding = (1u << lane) - 1u;
    const auto key = bra[Words * std::size_t(row)];
    const auto upper = Words == 2 ? bra[2ull * row + 1] : 0ull;
    const long long size2 = Fill && Singles ? ptr2[rows] - ptr2[0] : 0;
    const long long size4 = Fill ? ptr4[rows] - ptr4[0] : 0;
    long long index2 = Fill && Singles ? ptr2[row] - ptr2[0] : 0;
    long long index4 = Fill ? ptr4[row] - ptr4[0] : 0;

    for(unsigned base = 0; base < unsigned(columns); base += 32)
    {
        const unsigned column = base + lane;
        const bool valid = column < unsigned(columns);
        const auto low = valid ? key ^ src[Words * std::size_t(column)] : 0ull;
        const auto high = valid && Words == 2 ? upper ^ src[2ull * column + 1] : 0ull;
        const int distance = __popcll(low) + __popcll(high);

        if(Singles)
        {
            const unsigned hits = __ballot_sync(0xffffffffu, distance == 2);

            if(Fill && distance == 2)
            {
                emit<2>(output, size2, index2 + __popc(hits & preceding), column, low, high);
            }

            index2 += __popc(hits);
        }

        const unsigned hits = __ballot_sync(0xffffffffu, distance == 4);

        if(Fill && distance == 4)
        {
            emit<4>(
                output + 2 * size2, size4, index4 + __popc(hits & preceding), column, low, high);
        }

        index4 += __popc(hits);
    }

    if(!Fill && lane == 0)
    {
        if(Singles)
        {
            ptr2[row + 1] = index2;
        }

        ptr4[row + 1] = index4;
    }
}

template <int Words, bool Singles>
int launch(const std::uint64_t* bra,
           const std::uint64_t* src,
           int rows,
           int columns,
           std::int64_t* ptr2,
           std::int64_t* ptr4,
           std::int32_t* output,
           cudaStream_t stream)
{
    if(rows <= 0)
    {
        return cudaSuccess;
    }

    const unsigned blocks = (unsigned(rows) + 7) / 8;

    if(output)
    {
        connections<Words, Singles, true>
            <<<blocks, 256, 0, stream>>>(bra, src, rows, columns, ptr2, ptr4, output);
    }
    else
    {
        connections<Words, Singles, false>
            <<<blocks, 256, 0, stream>>>(bra, src, rows, columns, ptr2, ptr4, output);
    }

    return cudaGetLastError();
}
} // namespace

extern "C" int
fq_index_tile(const std::uint64_t* src, int columns, int* slots, unsigned mask, void* stream)
{
    if(columns <= 0 || unsigned(columns) > mask || (mask & (mask + 1u)))
    {
        return cudaErrorInvalidValue;
    }

    index_tile<<<(unsigned(columns) + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, columns, slots, mask);

    return cudaGetLastError();
}

extern "C" int fq_mask_connections(const std::uint64_t* bra,
                                   int rows,
                                   const std::uint64_t* src,
                                   const int* slots,
                                   unsigned mask,
                                   const std::uint64_t* flips,
                                   int count,
                                   int bits,
                                   int weight,
                                   std::int64_t* ptr,
                                   std::int32_t* output,
                                   void* stream)
{
    if(rows <= 0)
    {
        return cudaSuccess;
    }

    auto cuda_stream = static_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned(rows) + 7) / 8;

    if(bits == 2)
    {
        mask_connections<2><<<blocks, 256, 0, cuda_stream>>>(
            bra, rows, src, slots, mask, flips, count, weight, ptr, output);
    }
    else
    {
        mask_connections<4><<<blocks, 256, 0, cuda_stream>>>(
            bra, rows, src, slots, mask, flips, count, weight, ptr, output);
    }

    return cudaGetLastError();
}

extern "C" int fq_tile_connections(const std::uint64_t* bra,
                                   const std::uint64_t* src,
                                   int rows,
                                   int columns,
                                   int words,
                                   bool singles,
                                   std::int64_t* ptr2,
                                   std::int64_t* ptr4,
                                   std::int32_t* output,
                                   void* stream)
{
    auto cuda_stream = static_cast<cudaStream_t>(stream);

    if(words == 2)
    {
        return singles ? launch<2, true>(bra, src, rows, columns, ptr2, ptr4, output, cuda_stream)
                       : launch<2, false>(bra, src, rows, columns, ptr2, ptr4, output, cuda_stream);
    }

    if(singles)
    {
        return launch<1, true>(bra, src, rows, columns, ptr2, ptr4, output, cuda_stream);
    }

    return launch<1, false>(bra, src, rows, columns, ptr2, ptr4, output, cuda_stream);
}
