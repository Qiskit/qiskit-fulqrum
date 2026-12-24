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
#include "launch.hpp"
#include "parent_batch.cuh"

namespace
{

using namespace fq::full_strs::device;

constexpr int kThreads = 256;

// The mixed kernels are bounded so that 2048 threads fit on a multiprocessor; zero leaves
// the other classes at the compiler default.
constexpr int min_blocks(const int cls)
{
    return cls == kMixed ? 2048 / kThreads : 0;
}

struct Member
{
    std::int32_t row = 0;
    unsigned int code = 0; // The pair rank in the double classes; otherwise, the orbitals.
    bool negative = false;
    double value = 0.0; // The vector value, with the sign of the member.
};

// Loads a clique member and its vector value.
template <int CLS>
__device__ __forceinline__ Member load_member(const FsParentBatch& batch,
                                              const std::int64_t position,
                                              const double* __restrict__ x)
{
    const FsMember record = batch.members[position];
    const unsigned int orbitals = record.orbitals;
    Member member;
    member.row = record.row;
    member.negative = (orbitals & kNegative) != 0;
    const double value = member.row < batch.split_row ? x[member.row] : batch.x_remote[member.row - batch.split_row];
    member.value = member.negative ? -value : value;

    if constexpr(CLS == kAlphaDouble || CLS == kBetaDouble)
    {
        member.code = pair_rank32(first_orbital(orbitals), second_orbital(orbitals));
    }
    else
    {
        member.code = orbitals & ~kNegative;
    }
    return member;
}

__device__ __forceinline__ void
add_to_row(const FsParentBatch& batch, double* y, const Member& member, const double sum)
{
    if(sum != 0.0)
    {
        double* target = member.row < batch.split_row ? y + member.row
                                                       : batch.y_remote + (member.row - batch.split_row);
        atomicAdd(target, member.negative ? -sum : sum);
    }
}

__device__ __forceinline__ int unordered_pair_rank(const int a, const int b)
{
    return a < b ? pair_rank32(a, b) : pair_rank32(b, a);
}

// The matrix elements between the members of one clique, without the signs of the members. W is
// the number of words of each string.
template <int CLS, int W>
struct CliqueElements
{
    static constexpr bool kSingle = CLS == kAlphaSingle || CLS == kBetaSingle;

    const FsPairTables& tables;
    // For the single classes: the orbitals in which the common part of the strings of the clique
    // differs from the reference strings.
    std::uint64_t changed_alpha[W] = {};
    std::uint64_t changed_beta[W] = {};

    __device__ __forceinline__ CliqueElements(const FsParentBatch& batch,
                                              const FsPairTables& tables,
                                              const std::int64_t clique)
        : tables(tables)
    {
        if constexpr(kSingle)
        {
            // The tile kernel also builds this on threads past the last clique.
            if(clique >= batch.num_cliques)
            {
                return;
            }

            const std::int64_t cell = batch.cliques[clique];
            const std::int64_t parent = cell_parent(batch, cell);
            const std::int32_t first = batch.string_start[parent];
            const unsigned int orbital = first_orbital(batch.orbitals[first]);
            const std::int64_t own = batch.strings[first];
            const std::int64_t other = cell - first_cell(batch, parent);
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
            const std::int64_t plane = CLS == kAlphaDouble ? 0 : tables.doubles_beta_offset;
            const std::int64_t row = out;
            return tables.doubles[plane + row * tables.num_pairs + source];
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

// Multiplies the cliques with two or three members, one clique on each thread.
template <int CLS, int W>
__global__ void __launch_bounds__(kThreads) small_cliques_kernel(const FsParentBatch batch,
                                                                 const FsPairTables tables,
                                                                 const std::int64_t first_clique,
                                                                 const std::int64_t last_clique,
                                                                 const double* __restrict__ x,
                                                                 double* y)
{
    const std::int64_t clique = first_clique + thread_index();
    if(clique >= last_clique)
    {
        return;
    }

    const std::int32_t begin = batch.offsets[clique];
    const int size = batch.offsets[clique + 1] - begin;
    const CliqueElements<CLS, W> elements(batch, tables, clique);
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
        add_to_row(batch, y, member[k], sum[k]);
    }
}

// Multiplies one clique on each tile of threads. Each thread adds up the rows of up to SLOTS
// members.
template <int CLS, int W, int TILE, int SLOTS>
__global__ void __launch_bounds__(kThreads, min_blocks(CLS))
    tile_cliques_kernel(const FsParentBatch batch,
                        const FsPairTables tables,
                        const std::int64_t first_clique,
                        const std::int64_t last_clique,
                        const double* __restrict__ x,
                        double* y)
{
    // No early return: the warp intrinsics need all lanes.
    constexpr unsigned int kWarp = 0xffffffffu;
    const int lane = threadIdx.x % TILE;
    const std::int64_t clique = first_clique + thread_index() / TILE;
    const bool active = clique < last_clique;
    const std::int32_t begin = active ? batch.offsets[clique] : 0;
    const int size = active ? batch.offsets[clique + 1] - begin : 0;
    const CliqueElements<CLS, W> elements(batch, tables, clique);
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
        add_to_row(batch, y, member[slot], sum[slot]);
    }
}

// Multiplies one clique on a block, with the source members read one page at a time. Each thread adds up the
// rows of the members it holds; the page buffers are shared memory of the caller.
template <int CLS, int W>
__device__ __forceinline__ void paged_clique(const FsParentBatch& batch,
                                             const FsPairTables& tables,
                                             const CliqueElements<CLS, W>& elements,
                                             const std::int32_t begin,
                                             const int size,
                                             const double* __restrict__ x,
                                             double* y,
                                             unsigned int* codes,
                                             double* values,
                                             const int page_capacity)
{
    for(int page = 0; page < size; page += page_capacity)
    {
        const int page_size = size - page < page_capacity ? size - page : page_capacity;
        __syncthreads();
        for(int j = threadIdx.x; j < page_size; j += kThreads)
        {
            const Member member = load_member<CLS>(batch, begin + page + j, x);
            codes[j] = member.code;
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
            add_to_row(batch, y, member, sum);
        }
    }
}

// Multiplies one clique on each block. Reads the source members one page at a time.
template <int CLS, int W>
__global__ void __launch_bounds__(kThreads, min_blocks(CLS))
    large_cliques_kernel(const FsParentBatch batch,
                         const FsPairTables tables,
                         const std::int64_t first_clique,
                         const std::int64_t last_clique,
                         const double* __restrict__ x,
                         double* y)
{
    constexpr int kPage = 1024;
    __shared__ unsigned int codes[kPage];
    __shared__ double values[kPage];
    const std::int64_t clique = first_clique + blockIdx.x;
    if(clique >= last_clique)
    {
        return;
    }

    const std::int32_t begin = batch.offsets[clique];
    const int size = batch.offsets[clique + 1] - begin;
    const CliqueElements<CLS, W> elements(batch, tables, clique);
    paged_clique<CLS, W>(batch, tables, elements, begin, size, x, y, codes, values, kPage);
}

unsigned int blocks_for(const std::int64_t cliques, const int cliques_per_block)
{
    return static_cast<unsigned int>((cliques + cliques_per_block - 1) / cliques_per_block);
}

// Launches the kernel of each size bucket on its cliques.
template <int CLS, int W>
int multiply_cliques(const FsParentBatch& batch,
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

        // See size_bucket: 2-3 members use one thread; 4-7, 8-15 and 16-31 a tile of 8, 16 and
        // 32 lanes; 32-63 two slots on each of 32 lanes; larger cliques a block.
        switch(bucket)
        {
        case 0:
            small_cliques_kernel<CLS, W>
                <<<blocks_for(count, kThreads), kThreads, 0, s>>>(batch, tables, first, last, x, y);
            break;
        case 1:
            tile_cliques_kernel<CLS, W, 8, 1><<<blocks_for(count, kThreads / 8), kThreads, 0, s>>>(
                batch, tables, first, last, x, y);
            break;
        case 2:
            tile_cliques_kernel<CLS, W, 16, 1>
                <<<blocks_for(count, kThreads / 16), kThreads, 0, s>>>(
                    batch, tables, first, last, x, y);
            break;
        case 3:
            tile_cliques_kernel<CLS, W, 32, 1>
                <<<blocks_for(count, kThreads / 32), kThreads, 0, s>>>(
                    batch, tables, first, last, x, y);
            break;
        case 4:
            tile_cliques_kernel<CLS, W, 32, 2>
                <<<blocks_for(count, kThreads / 32), kThreads, 0, s>>>(
                    batch, tables, first, last, x, y);
            break;
        default:
            large_cliques_kernel<CLS, W>
                <<<blocks_for(count, 1), kThreads, 0, s>>>(batch, tables, first, last, x, y);
        }
    }
    return int(cudaGetLastError());
}

} // namespace

extern "C" int fs_multiply_cliques(const FsParentBatch* batch,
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
                   ? multiply_cliques<kAlphaSingle, 2>(*batch, *tables, bucket_sizes, x, y, s)
                   : multiply_cliques<kAlphaSingle, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kAlphaDouble:
        return multiply_cliques<kAlphaDouble, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kBetaSingle:
        return tables->string_words == 2
                   ? multiply_cliques<kBetaSingle, 2>(*batch, *tables, bucket_sizes, x, y, s)
                   : multiply_cliques<kBetaSingle, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kBetaDouble:
        return multiply_cliques<kBetaDouble, 1>(*batch, *tables, bucket_sizes, x, y, s);
    case kMixed:
        return multiply_cliques<kMixed, 1>(*batch, *tables, bucket_sizes, x, y, s);
    default:
        return int(cudaErrorInvalidValue);
    }
}
