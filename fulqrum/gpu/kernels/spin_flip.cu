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

#include "device/tile_index.cuh"
#include "formats/key_words.cuh"
#include "formats/pair_index.hpp"
#include "launch.hpp"
#include "launch_grid.hpp"

namespace
{

using fq::key_words::Key;

/** The number of occupied orbitals of ``key`` below ``orbital``. */
template <int W>
__device__ __forceinline__ int occupied_below(const Key<W>& key, const int orbital)
{
    int count = 0;
    for(int w = 0; w < W; ++w)
    {
        count += fq::key_words::popcount64(
            key.word[w] &
            fq::key_words::below(fq::key_words::clamp_bits(orbital - w * fq::key_words::kWordBits)));
    }
    return count;
}

/**
 * The correction of output (a, b) through orbital i in b but not a and j in a but not b: (o - s) of pair
 * {i, j} times the source element at (a - j + i, b - i + j), with the parity of the orbitals strictly
 * between i and j in a and in b. The m-th empty orbital i of a string has i - m occupied orbitals below it.
 */
template <int W>
__device__ __forceinline__ double pair_correction(const FqTileGeometry& geometry,
                                                  const FqVectors& vectors,
                                                  const FqSpinFlipTables& tables,
                                                  const Key<W>& alpha,
                                                  const Key<W>& beta,
                                                  const std::int32_t* alpha_moves,
                                                  const std::int32_t* beta_moves,
                                                  const int i,
                                                  const int j)
{
    const double correction = __ldg(tables.corrections + fq::pair_index::gpu_pair(i < j ? i : j,
                                                                                  i < j ? j : i,
                                                                                  tables.num_orbitals));
    if(correction == 0.0)
    {
        return 0.0;
    }
    // alpha moves j -> i, beta moves i -> j
    const int alpha_empty = tables.num_orbitals - tables.alpha_electrons;
    const int to_alpha = __ldg(alpha_moves + (occupied_below<W>(alpha, j) * alpha_empty + i -
                                              occupied_below<W>(alpha, i)));
    if(to_alpha == 0)
    {
        return 0.0;
    }
    const int beta_empty = tables.num_orbitals - tables.beta_electrons;
    const int to_beta =
        __ldg(beta_moves + (occupied_below<W>(beta, i) * beta_empty + j - occupied_below<W>(beta, j)));
    if(to_beta == 0)
    {
        return 0.0;
    }
    const int source_a = (to_alpha > 0 ? to_alpha : -to_alpha) - 1 - geometry.src_a0;
    const int source_b = (to_beta > 0 ? to_beta : -to_beta) - 1 - geometry.src_b0;
    if(source_a < 0 || source_a >= geometry.n_a_src || source_b < 0 || source_b >= geometry.n_b_src)
    {
        return 0.0;
    }
    const int alpha_slot = __ldg(vectors.alpha_src_slot + source_a);
    const int beta_slot = __ldg(vectors.beta_src_slot + source_b);
    if(alpha_slot < 0 || beta_slot < 0)
    {
        return 0.0;
    }
    const double sign = ((to_alpha > 0) == (to_beta > 0)) ? correction : -correction;
    return sign *
           __ldg(vectors.src_in + std::int64_t(beta_slot) * geometry.n_alpha_src_compact + alpha_slot);
}

/**
 * Adds the opposite-direction correction of one source tile to each output element (a, b): the sum of
 * pair_correction over every orbital i in b but not a and j in a but not b. Strings have W 64-bit words,
 * lowest orbitals first.
 */
template <int W>
__global__ void __launch_bounds__(fq::launch::kArmThreads, 4)
    spin_flip_kernel(const FqTileGeometry geometry,
                     const FqVectors vectors,
                     const FqSpinFlipTables tables)
{
    const int row = int(fq::device::block_row());
    const int b = geometry.b_start + row;
    const int column = int(fq::device::thread_column());
    const int a = geometry.a_start + column;
    if(b >= geometry.b_stop || a >= geometry.a_stop)
    {
        return;
    }
    const Key<W> alpha = fq::key_words::load_w<W>(tables.alpha_strings, geometry.bra_a0 + a);
    const Key<W> beta = fq::key_words::load_w<W>(tables.beta_strings, geometry.bra_b0 + b);
    Key<W> in_beta;
    Key<W> in_alpha;
    std::uint64_t any_beta = 0;
    std::uint64_t any_alpha = 0;
    for(int w = 0; w < W; ++w)
    {
        in_beta.word[w] = beta.word[w] & ~alpha.word[w];
        in_alpha.word[w] = alpha.word[w] & ~beta.word[w];
        any_beta |= in_beta.word[w];
        any_alpha |= in_alpha.word[w];
    }
    if(!any_beta || !any_alpha)
    {
        return;
    }
    const std::int32_t* alpha_moves =
        tables.alpha_moves +
        std::int64_t(a) * tables.alpha_electrons * (tables.num_orbitals - tables.alpha_electrons);
    const std::int32_t* beta_moves =
        tables.beta_moves +
        std::int64_t(b) * tables.beta_electrons * (tables.num_orbitals - tables.beta_electrons);
    double sum = 0.0;
    fq::key_words::for_each_bit_w<W>(in_beta, [&](const int i) {
        fq::key_words::for_each_bit_w<W>(in_alpha, [&](const int j) {
            sum += pair_correction<W>(
                geometry, vectors, tables, alpha, beta, alpha_moves, beta_moves, i, j);
        });
    });
    if(sum != 0.0)
    {
        vectors.out_local[fq::device::tile_index(row, geometry.a_stop - geometry.a_start, column)] +=
            sum;
    }
}

template <int W>
int launch_spin_flip(const FqTileGeometry& geometry,
                     const FqVectors& vectors,
                     const FqSpinFlipTables& tables,
                     const cudaStream_t stream)
{
    spin_flip_kernel<W><<<fq::launch::alpha_column_grid<1>(geometry),
                          geometry.threads_per_block,
                          0,
                          stream>>>(geometry, vectors, tables);
    return int(cudaGetLastError());
}

} // namespace

extern "C"
{

    int fq_launch_spin_flip(const FqTileGeometry* geometry,
                            const FqVectors* vectors,
                            const FqSpinFlipTables* tables,
                            void* stream)
    {
        if(fq::launch::empty_tile(*geometry))
        {
            return int(cudaSuccess);
        }
        const auto s = static_cast<cudaStream_t>(stream);
        switch(tables->key_words)
        {
        case 1:
            return launch_spin_flip<1>(*geometry, *vectors, *tables, s);
        case 2:
            return launch_spin_flip<2>(*geometry, *vectors, *tables, s);
        default:
            return int(cudaErrorInvalidValue);
        }
    }
}
