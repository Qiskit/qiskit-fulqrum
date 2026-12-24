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

#include <cstddef>
#include <cstdint>

// Cumulative counts across accepted double-excitation classes (used for prefix-sum layout).
struct FqClassCounts
{
    int rows, columns, tiles, classes;
    std::int64_t doubles, edges;
};

// State and device pointers shared across the 4-stage GPU double-class builder:
// fq_class_workspace -> fq_class_order -> fq_class_layout -> fq_class_emit.
struct FqClassPlan
{
    const std::int64_t* offsets;
    const int* columns;
    const double* values;
    const std::uint64_t* bra;
    const std::uint64_t* src;
    int rows, cols, edges, words, threshold;
    double screen;
    int active, infinite, groups;
    int* row;
    int* by_row;
    int* by_col;
    int* group;
    int* end;
    std::uint64_t* membership;
    FqClassCounts* layout;
    FqClassCounts total;
    void* scratch;
    std::size_t scratch_bytes, order_bytes, layout_bytes;
};

// Destination device buffers populated by fq_class_emit (dense class tiles + residual CSR).
struct FqClassOutput
{
    double* blocks;
    std::int64_t* block_offsets;
    int* tiles;
    int* rows;
    int* columns;
    std::int64_t* residual_ptr;
    int* residual_columns;
    double* residual_values;
    unsigned char* in_class;
};

extern "C" int fq_class_workspace(FqClassPlan* plan, void* stream);
extern "C" int fq_class_order(
    FqClassPlan* plan, void* storage, std::uint64_t* keys, std::uint64_t* alternate, void* stream);
extern "C" int fq_class_layout(FqClassPlan* plan, void* stream);
extern "C" int fq_class_emit(const FqClassPlan* plan,
                             const FqClassOutput* output,
                             bool unique_edges,
                             void* stream);
