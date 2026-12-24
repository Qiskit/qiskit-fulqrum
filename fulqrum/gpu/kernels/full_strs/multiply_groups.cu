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

#include "elements.cuh"
#include "key_batch.cuh"
#include "launch.hpp"

namespace
{

using namespace fq::full_strs::device;

constexpr int kThreads = 256;

struct Member
{
    std::int32_t row = 0;
    unsigned int code = 0; // The pair rank in the double classes; otherwise, the orbitals.
    bool negative = false;
    double value = 0.0; // The vector value, with the sign of the member.
};

// Loads a group member and its vector value.
template <int CLS>
__device__ __forceinline__ Member load_member(const FsKeyBatch& batch,
                                              const std::int64_t position,
                                              const double* __restrict__ x)
{
    const FsMember record = batch.members[position];
    const unsigned int orbitals = record.orbitals;
    Member member;
    member.row = record.row;
    member.negative = (orbitals & kNegative) != 0;
    member.value = member.negative ? -x[member.row] : x[member.row];

    if constexpr(CLS == kAlphaDouble || CLS == kBetaDouble)
    {
        member.code = pair_rank(first_orbital(orbitals), second_orbital(orbitals));
    }
    else
    {
        member.code = orbitals & ~kNegative;
    }
    return member;
}

__device__ __forceinline__ void add_to_row(double* y, const Member& member, const double sum)
{
    if(sum != 0.0)
    {
        atomicAdd(y + member.row, member.negative ? -sum : sum);
    }
}

__device__ __forceinline__ int unordered_pair_rank(const int a, const int b)
{
    return static_cast<int>(a < b ? pair_rank(a, b) : pair_rank(b, a));
}

// Unsigned matrix-element lookup for one group (W = words per spin string).
template <int CLS, int W>
struct GroupElements
{
    static constexpr bool kSingle = CLS == kAlphaSingle || CLS == kBetaSingle;

    const FsPairTables& tables;
    // For the single classes: the orbitals in which the common part of the strings of the group
    // differs from the reference strings.
    std::uint64_t changed_alpha[W] = {};
    std::uint64_t changed_beta[W] = {};

    __device__ __forceinline__ GroupElements(const FsKeyBatch& batch,
                                             const FsPairTables& tables,
                                             const std::int64_t group)
        : tables(tables)
    {
        if constexpr(kSingle)
        {
            // The tile kernel also builds this on threads past the last group.
            if(group >= batch.num_groups)
            {
                return;
            }

            const std::int64_t cell = batch.groups[group];
            const std::int64_t key = cell_key(batch, cell);
            const std::int32_t first = batch.string_start[key];
            const unsigned int orbital = first_orbital(batch.orbitals[first]);
            const std::int64_t own = batch.strings[first];
            const std::int64_t other = cell - first_cell(batch, key);
            constexpr bool kAlpha = CLS == kAlphaSingle;
            const std::uint64_t* alpha = tables.alpha_strings + (kAlpha ? own : other) * W;
            const std::uint64_t* beta = tables.beta_strings + (kAlpha ? other : own) * W;
#pragma unroll
            for(int w = 0; w < W; w++)
            {
                const std::uint64_t bit =
                    W == 1 || orbital >> 6 == unsigned(w) ? 1ull << (orbital & 63) : 0ull;
                changed_alpha[w] = alpha[w] ^ tables.alpha_reference[w] ^ (kAlpha ? bit : 0ull);
                changed_beta[w] = beta[w] ^ tables.beta_reference[w] ^ (kAlpha ? 0ull : bit);
            }
        }
    }

    __device__ __forceinline__ double operator()(const unsigned int out,
                                                 const unsigned int source) const
    {
        if constexpr(kSingle)
        {
            return single(out, source);
        }
        else if constexpr(CLS == kMixed)
        {
            return mixed(out, source);
        }
        else
        {
            // The table is zero where the pairs share an orbital, which includes out == source.
            const int sector = CLS == kAlphaDouble ? 0 : 1;
            const std::int64_t row = std::int64_t(sector) * tables.num_pairs + out;
            return tables.doubles[row * tables.num_pairs + source];
        }
    }

private:
    __device__ __forceinline__ double single(const unsigned int out,
                                             const unsigned int source) const
    {
        if(out == source)
        {
            return 0.0;
        }

        const int n = tables.num_orbitals;
        const int sector = CLS == kAlphaSingle ? 0 : 1;
        const std::int64_t pair =
            std::int64_t(sector) * tables.num_pairs + unordered_pair_rank(out, source);
        const double* row = tables.singles + pair * (1 + 2 * n);
        double value = row[0];

        // __ffsll counts bits from 1, which skips row[0], the value for the reference strings.
#pragma unroll
        for(int w = 0; w < W; w++)
        {
            for(std::uint64_t bits = changed_alpha[w]; bits != 0; bits &= bits - 1)
            {
                value += row[64 * w + __ffsll(static_cast<long long>(bits))];
            }
            for(std::uint64_t bits = changed_beta[w]; bits != 0; bits &= bits - 1)
            {
                value += row[n + 64 * w + __ffsll(static_cast<long long>(bits))];
            }
        }

        return value;
    }

    __device__ __forceinline__ double mixed(const unsigned int out, const unsigned int source) const
    {
        const unsigned int out_alpha = first_orbital(out);
        const unsigned int out_beta = second_orbital(out);
        const unsigned int source_alpha = first_orbital(source);
        const unsigned int source_beta = second_orbital(source);
        if(out_alpha == source_alpha || out_beta == source_beta)
        {
            return 0.0;
        }

        const int alpha = unordered_pair_rank(out_alpha, source_alpha);
        const int beta = unordered_pair_rank(out_beta, source_beta);
        const bool opposite = (out_alpha < source_alpha) != (out_beta < source_beta);
        return tables
            .mixed[(opposite ? tables.opposite_offset : 0) + beta * tables.num_pairs + alpha];
    }
};

// Multiplies the groups with two or three members, one group on each thread.
template <int CLS, int W>
__global__ void __launch_bounds__(kThreads) small_groups_kernel(const FsKeyBatch batch,
                                                                const FsPairTables tables,
                                                                const std::int64_t first_group,
                                                                const std::int64_t last_group,
                                                                const double* __restrict__ x,
                                                                double* y)
{
    const std::int64_t group = first_group + thread_index();
    if(group >= last_group)
    {
        return;
    }

    const std::int32_t begin = batch.offsets[group];
    const int size = batch.offsets[group + 1] - begin;
    const GroupElements<CLS, W> elements(batch, tables, group);
    Member member[3];
    double sum[3] = {0.0, 0.0, 0.0};
#pragma unroll
    for(int k = 0; k < 3; k++)
    {
        if(k < size)
        {
            member[k] = load_member<CLS>(batch, begin + k, x);
        }
    }

#pragma unroll
    for(int k = 0; k < 2; k++)
    {
#pragma unroll
        for(int j = k + 1; j < 3; j++)
        {
            if(j < size)
            {
                const double element = elements(member[k].code, member[j].code);
                sum[k] = fma(element, member[j].value, sum[k]);
                sum[j] = fma(element, member[k].value, sum[j]);
            }
        }
    }

#pragma unroll
    for(int k = 0; k < 3; k++)
    {
        add_to_row(y, member[k], sum[k]);
    }
}

// Multiplies one group per TILE-thread sub-warp; each thread accumulates up to SLOTS rows.
template <int CLS, int W, int TILE, int SLOTS>
__global__ void __launch_bounds__(kThreads) tile_groups_kernel(const FsKeyBatch batch,
                                                               const FsPairTables tables,
                                                               const std::int64_t first_group,
                                                               const std::int64_t last_group,
                                                               const double* __restrict__ x,
                                                               double* y)
{
    // No early return: the warp intrinsics need all lanes.
    constexpr unsigned int kWarp = 0xffffffffu;
    const int lane = threadIdx.x % TILE;
    const std::int64_t group = first_group + thread_index() / TILE;
    const bool active = group < last_group;
    const std::int32_t begin = active ? batch.offsets[group] : 0;
    const int size = active ? batch.offsets[group + 1] - begin : 0;
    const GroupElements<CLS, W> elements(batch, tables, group);
    Member member[SLOTS];
    double sum[SLOTS];
#pragma unroll
    for(int slot = 0; slot < SLOTS; slot++)
    {
        sum[slot] = 0.0;
        if(lane + slot * TILE < size)
        {
            member[slot] = load_member<CLS>(batch, begin + lane + slot * TILE, x);
        }
    }

    const int max_size =
        static_cast<int>(__reduce_max_sync(kWarp, static_cast<unsigned int>(size)));
    for(int j = 0; j < max_size; j++)
    {
        unsigned int code = member[0].code;
        double value = member[0].value;
        // A variable index member[j / TILE] would move member[] out of registers.
#pragma unroll
        for(int slot = 1; slot < SLOTS; slot++)
        {
            if(j / TILE == slot)
            {
                code = member[slot].code;
                value = member[slot].value;
            }
        }

        code = __shfl_sync(kWarp, code, j % TILE, TILE);
        value = __shfl_sync(kWarp, value, j % TILE, TILE);
#pragma unroll
        for(int slot = 0; slot < SLOTS; slot++)
        {
            if(j < size && lane + slot * TILE < size)
            {
                sum[slot] = fma(elements(member[slot].code, code), value, sum[slot]);
            }
        }
    }

#pragma unroll
    for(int slot = 0; slot < SLOTS; slot++)
    {
        add_to_row(y, member[slot], sum[slot]);
    }
}

// Multiplies one group on each block. Reads the source members one page at a time.
template <int CLS, int W>
__global__ void __launch_bounds__(kThreads) large_groups_kernel(const FsKeyBatch batch,
                                                                const FsPairTables tables,
                                                                const std::int64_t first_group,
                                                                const std::int64_t last_group,
                                                                const double* __restrict__ x,
                                                                double* y)
{
    constexpr int kPage = 1024;
    __shared__ std::uint16_t codes[kPage];
    __shared__ double values[kPage];
    const std::int64_t group = first_group + blockIdx.x;
    if(group >= last_group)
    {
        return;
    }

    const std::int32_t begin = batch.offsets[group];
    const int size = batch.offsets[group + 1] - begin;
    const GroupElements<CLS, W> elements(batch, tables, group);
    for(int page = 0; page < size; page += kPage)
    {
        const int page_size = size - page < kPage ? size - page : kPage;
        __syncthreads();
        for(int j = threadIdx.x; j < page_size; j += kThreads)
        {
            const Member member = load_member<CLS>(batch, begin + page + j, x);
            codes[j] = static_cast<std::uint16_t>(member.code);
            values[j] = member.value;
        }

        __syncthreads();
        for(int k = threadIdx.x; k < size; k += kThreads)
        {
            const Member member = load_member<CLS>(batch, begin + k, x);
            double sum = 0.0;
            for(int j = 0; j < page_size; j++)
            {
                sum = fma(elements(member.code, codes[j]), values[j], sum);
            }
            add_to_row(y, member, sum);
        }
    }
}

unsigned int blocks_for(const std::int64_t groups, const int groups_per_block)
{
    return static_cast<unsigned int>((groups + groups_per_block - 1) / groups_per_block);
}

// Launches the kernel of each size bucket on its groups.
template <int CLS, int W>
int multiply_groups(const FsKeyBatch& batch,
                    const FsPairTables& tables,
                    const std::int32_t* bucket_sizes,
                    const double* x,
                    double* y,
                    cudaStream_t s)
{
    std::int64_t last = 0;
    for(int bucket = 0; bucket < kNumBuckets; bucket++)
    {
        const std::int64_t count = bucket_sizes[bucket];
        const std::int64_t first = last;
        last += count;
        if(count == 0)
        {
            continue;
        }

        // Bucket dispatch (see size_bucket): 2-3 -> 1 thread; 4-31 -> 8/16/32-lane tile;
        // 32-63 -> 32-lane tile (2 slots/lane); >=64 -> 1 block per group.
        switch(bucket)
        {
        case 0:
            small_groups_kernel<CLS, W>
                <<<blocks_for(count, kThreads), kThreads, 0, s>>>(batch, tables, first, last, x, y);
            break;
        case 1:
            tile_groups_kernel<CLS, W, 8, 1><<<blocks_for(count, kThreads / 8), kThreads, 0, s>>>(
                batch, tables, first, last, x, y);
            break;
        case 2:
            tile_groups_kernel<CLS, W, 16, 1><<<blocks_for(count, kThreads / 16), kThreads, 0, s>>>(
                batch, tables, first, last, x, y);
            break;
        case 3:
            tile_groups_kernel<CLS, W, 32, 1><<<blocks_for(count, kThreads / 32), kThreads, 0, s>>>(
                batch, tables, first, last, x, y);
            break;
        case 4:
            tile_groups_kernel<CLS, W, 32, 2><<<blocks_for(count, kThreads / 32), kThreads, 0, s>>>(
                batch, tables, first, last, x, y);
            break;
        default:
            large_groups_kernel<CLS, W>
                <<<blocks_for(count, 1), kThreads, 0, s>>>(batch, tables, first, last, x, y);
        }
    }
    return int(cudaGetLastError());
}

} // namespace

extern "C" int fs_multiply_groups(const FsKeyBatch* batch,
                                  const FsPairTables* tables,
                                  const std::int32_t* bucket_sizes,
                                  const double* x,
                                  double* y,
                                  void* stream)
{
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch(batch->cls)
    {
    case kAlphaSingle:
        return tables->string_words == 2
                   ? multiply_groups<kAlphaSingle, 2>(*batch, *tables, bucket_sizes, x, y, s)
                   : multiply_groups<kAlphaSingle, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kAlphaDouble:
        return multiply_groups<kAlphaDouble, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kBetaSingle:
        return tables->string_words == 2
                   ? multiply_groups<kBetaSingle, 2>(*batch, *tables, bucket_sizes, x, y, s)
                   : multiply_groups<kBetaSingle, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kBetaDouble:
        return multiply_groups<kBetaDouble, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kMixed:
        return multiply_groups<kMixed, 1>(*batch, *tables, bucket_sizes, x, y, s);
    default:
        return int(cudaErrorInvalidValue);
    }
}
