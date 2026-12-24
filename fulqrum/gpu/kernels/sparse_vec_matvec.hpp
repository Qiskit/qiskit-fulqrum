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

#include "formats/params.hpp"

// Same-spin double-excitation tables (residual SELL/CSR plus optional dense class tiles).
struct FqSparseDoubles
{
    const std::int64_t* offsets;
    const int* lengths;
    const int* columns;
    const double* values;
    FqBetaDoubleClassTables classes;
};

// Descriptor bundle for sparse-input column-wise GPU matvec.
struct FqSparseSource
{
    FqTileGeometry tile;
    FqCrossSellTables cross;
    FqAlphaSinglePairTables alpha;
    FqBetaSinglePairTables beta;
    FqSparseDoubles aa;
    FqSparseDoubles bb;
    int beta_words;
    double* output;
};

// Collect up to `limit` non-zero finite entries from `input` into `entries`.
extern "C" int fq_sparse_probe(
    const double* input, std::int64_t size, int limit, std::uint64_t* entries, void* stream);

// Accumulate column `index` of H scaled by `value` into `source->output`.
// `scratch` must hold at least `1 + n_a_bra + n_b_bra` uint64_t words.
extern "C" int fq_sparse_column(const FqSparseSource* source,
                                std::int64_t index,
                                double value,
                                std::uint64_t* scratch,
                                void* stream);
