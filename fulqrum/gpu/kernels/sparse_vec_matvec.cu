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

#include <algorithm>
#include <cuda_runtime.h>

#include "arms/elements.hpp"
#include "formats/edge_word.hpp"
#include "formats/pair_index.hpp"
#include "formats/sell.hpp"
#include "sparse_vec_matvec.hpp"

namespace
{
using Word = std::uint64_t;
using Offset = std::int64_t;
constexpr int threads = 256;

// Scan `input[0..size)` for up to `limit` non-zero finite entries.
// Output layout: entries[0] = total count (> limit if exceeded or non-finite seen),
// entries[2 + 2*k] = index, entries[3 + 2*k] = raw IEEE-754 double bits.
__global__ void probe(const double* input, Offset size, int limit, Word* entries)
{
    auto* count = reinterpret_cast<unsigned long long*>(entries);
    const unsigned lane = threadIdx.x % 32;
    const Offset stride = Offset(gridDim.x) * blockDim.x;

    for(Offset base = Offset(blockIdx.x) * blockDim.x + (threadIdx.x - lane); base < size;
        base += stride)
    {
        const Offset index = base + lane;
        const double value = index < size ? input[index] : 0.0;
        const Word bits = __double_as_longlong(value);
        // Shift out sign bit so both +0.0 and -0.0 are treated as zero.
        const unsigned mask = __ballot_sync(0xffffffffu, (bits << 1) != 0);

        if(!mask)
        {
            continue;
        }

        // Non-finite input forces fallback to the dense matvec path (count > limit).
        if(__any_sync(0xffffffffu, !isfinite(value)))
        {
            if(!lane)
            {
                atomicMax(count, static_cast<unsigned long long>(limit + 1));
            }

            return;
        }

        const auto first =
            __shfl_sync(0xffffffffu, lane ? 0ull : atomicAdd(count, __popc(mask)), 0);

        if(first + __popc(mask) > unsigned(limit))
        {
            return;
        }

        if(mask & (1u << lane))
        {
            const unsigned dest = 2 * (1 + first + __popc(mask & ((1u << lane) - 1u)));
            entries[dest] = index;
            entries[dest + 1] = bits;
        }
    }
}

struct Column
{
    int alpha, beta;
    double value;
    int* counts;
    Word* singles_a;
    Word* singles_b;
};

// Popcount of bits strictly below `position` in a 1- or 2-word (<= 128-bit) bitstring.
__device__ int parity_below(const Word* key, int position)
{
    const Word mask = (Word(1) << (position & 63)) - 1;
    return __popcll(key[position / 64] & mask) + (position >= 64 ? __popcll(key[0]) : 0);
}

__device__ void add(double* dest, double element, double amplitude)
{
    *dest = fma(element, amplitude, *dest);
}

// Collect single-excitation connections from the active source column (input.alpha, input.beta)
// into input.singles_a / singles_b and apply same-spin single-excitation matrix elements.
__global__ void singles(const FqSparseSource source, const Column input)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& tile = source.tile;
    const auto& cross = source.cross;
    constexpr int width = fq::sell::kSliceRows;

    if(row < tile.n_a_bra)
    {
        auto slot = cross.sell_offsets[row / width] + row % width;

        for(int edge = 0; edge < cross.sell_lengths[row]; ++edge, slot += width)
        {
            const Word word = cross.sell_words[slot];

            if(fq::edge_word::cross_column(word) != input.alpha)
            {
                continue;
            }

            const int pair = fq::edge_word::cross_pair(word);
            const int sign = fq::edge_word::cross_sign(word);
            input.singles_a[atomicAdd(input.counts, 1)] =
                fq::edge_word::pack_cross(row, pair, sign);

            if(source.alpha.c0_sell)
            {
                const double element = fq::arms::pair_element(
                    source.alpha.c0_sell[slot],
                    sign,
                    source.alpha.pair_table[Offset(input.beta) * source.alpha.num_pairs + pair]);

                if(fq::arms::is_applied(element))
                {
                    add(source.output + Offset(input.beta) * tile.n_a_bra + row,
                        element,
                        input.value);
                }
            }

            break;
        }
    }

    if(row < tile.n_b_bra)
    {
        for(Offset edge = cross.beta_row_offsets[row]; edge < cross.beta_row_offsets[row + 1];
            ++edge)
        {
            if(cross.beta_columns[edge] != input.beta)
            {
                continue;
            }

            const int low = cross.beta_low[edge], high = cross.beta_high[edge];
            const int pair = fq::pair_index::gpu_pair(low, high, cross.num_beta);
            const auto* key = cross.beta_strings + Offset(tile.bra_b0 + row) * source.beta_words;
            const int sign = ((parity_below(key, low + 1) ^ parity_below(key, high)) & 1) ? -1 : 1;
            input.singles_b[atomicAdd(input.counts + 1, 1)] =
                fq::edge_word::pack_cross(row, pair, sign);

            if(source.beta.c0)
            {
                const auto word = source.beta.signed_pairs[edge];
                const double element = fq::arms::pair_element(
                    source.beta.c0[edge],
                    fq::edge_word::signed_pair_sign(word),
                    source.beta.pair_table[Offset(fq::edge_word::signed_pair_pair(word)) *
                                               source.beta.table_columns +
                                           input.alpha]);

                if(fq::arms::is_applied(element))
                {
                    add(source.output + Offset(row) * tile.n_a_bra + input.alpha,
                        element,
                        input.value);
                }
            }

            break;
        }
    }
}

// Apply alpha-beta cross-spin excitations by taking the Cartesian product of collected
// alpha and beta single excitations.
__global__ void mixed(const FqSparseSource source, const Column input)
{
    const int alpha_count = input.counts[0];
    const Offset size = Offset(alpha_count) * input.counts[1];
    const int pairs = fq::pair_index::num_pairs(source.cross.num_alpha);

    for(Offset index = Offset(blockIdx.x) * blockDim.x + threadIdx.x; index < size;
        index += Offset(gridDim.x) * blockDim.x)
    {
        const Word alpha = input.singles_a[index % alpha_count];
        const Word beta = input.singles_b[index / alpha_count];
        const Offset pair =
            Offset(fq::edge_word::cross_pair(beta)) * pairs + fq::edge_word::cross_pair(alpha);
        const double coeff = source.cross.coefficients[pair];

        if(coeff != 0.0)
        {
            const Offset dest = Offset(fq::edge_word::cross_column(beta)) * source.tile.n_a_bra +
                                fq::edge_word::cross_column(alpha);
            add(source.output + dest,
                fq::arms::cross_element(
                    coeff, fq::edge_word::cross_sign(alpha), fq::edge_word::cross_sign(beta)),
                input.value);
        }
    }
}

__global__ void
residual(FqSparseDoubles tables, int rows, int column, double value, double* out, int stride)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if(row >= rows)
    {
        return;
    }

    constexpr int width = fq::sell::kSliceRows;
    const int step = tables.lengths ? width : 1;
    const Offset start =
        tables.lengths ? tables.offsets[row / width] + row % width : tables.offsets[row];
    const Offset end =
        tables.lengths ? start + Offset(tables.lengths[row]) * width : tables.offsets[row + 1];

    for(Offset edge = start; edge < end; edge += step)
    {
        if(tables.columns[edge] == column)
        {
            const double element = tables.values[edge];

            if(fq::arms::is_applied(element))
            {
                add(out + Offset(row) * stride, element, value);
            }

            break;
        }
    }
}

// Gather a single source column from each 64x16 dense double-excitation class tile
// using the same DMMA tile swizzle written by double_class_build.cu::scatter.
__global__ void
class_column(FqBetaDoubleClassTables tables, int column, double value, double* out, int stride)
{
    const auto* tile = tables.tile_info + Offset(blockIdx.x) * 4;
    const int row = threadIdx.x;

    if(row >= tile[1])
    {
        return;
    }

    const auto* columns = tables.col_members + tile[2];
    int left = 0, right = tile[3];

    while(left < right)
    {
        const int center = left + (right - left) / 2;

        if(columns[center] < column)
        {
            left = center + 1;
        }
        else
        {
            right = center;
        }
    }

    if(left == tile[3] || columns[left] != column)
    {
        return;
    }

    const Offset pos = tables.block_offsets[blockIdx.x] + Offset(left / 16) * 1024 +
                       ((left % 16) / 4) * 256 + (row / 8) * 32 + (row % 8) * 4 + left % 4;
    const double element = tables.blocks[pos];

    if(element != 0.0)
    {
        add(out + Offset(tables.row_members[tile[0] + row]) * stride, element, value);
    }
}

void doubles(const FqSparseDoubles& tables,
             int rows,
             int column,
             double value,
             double* out,
             int stride,
             cudaStream_t stream)
{
    if(tables.values)
    {
        residual<<<(unsigned(rows) + threads - 1) / threads, threads, 0, stream>>>(
            tables, rows, column, value, out, stride);
    }

    if(tables.classes.num_tiles)
    {
        class_column<<<tables.classes.num_tiles, 64, 0, stream>>>(
            tables.classes, column, value, out, stride);
    }
}
} // namespace

extern "C" int
fq_sparse_probe(const double* input, Offset size, int limit, Word* entries, void* stream)
{
    const auto queue = static_cast<cudaStream_t>(stream);
    const auto status = cudaMemsetAsync(entries, 0, sizeof(Word), queue);

    if(status != cudaSuccess || !size)
    {
        return status;
    }

    const Offset blocks = (size - 1) / threads + 1;
    probe<<<unsigned(blocks < 8192 ? blocks : 8192), threads, 0, queue>>>(
        input, size, limit, entries);

    return cudaGetLastError();
}

extern "C" int fq_sparse_column(
    const FqSparseSource* source, Offset index, double value, Word* scratch, void* stream)
{
    const auto& tile = source->tile;

    if(index < 0 || index >= Offset(tile.n_a_src) * tile.n_b_src)
    {
        return cudaErrorInvalidValue;
    }

    const auto queue = static_cast<cudaStream_t>(stream);
    const auto status = cudaMemsetAsync(scratch, 0, sizeof(Word), queue);

    if(status != cudaSuccess)
    {
        return status;
    }

    const Column input{int(index % tile.n_a_src),
                       int(index / tile.n_a_src),
                       value,
                       reinterpret_cast<int*>(scratch),
                       scratch + 1,
                       scratch + 1 + tile.n_a_bra};
    const unsigned rows = std::max(tile.n_a_bra, tile.n_b_bra);

    singles<<<(rows + threads - 1) / threads, threads, 0, queue>>>(*source, input);

    if(source->cross.coefficients)
    {
        mixed<<<128, threads, 0, queue>>>(*source, input);
    }

    if(source->aa.values || source->aa.classes.num_tiles)
    {
        doubles(source->aa,
                tile.n_a_bra,
                input.alpha,
                value,
                source->output + Offset(input.beta) * tile.n_a_bra,
                1,
                queue);
    }

    if(source->bb.values || source->bb.classes.num_tiles)
    {
        doubles(source->bb,
                tile.n_b_bra,
                input.beta,
                value,
                source->output + input.alpha,
                tile.n_a_bra,
                queue);
    }

    return cudaGetLastError();
}
