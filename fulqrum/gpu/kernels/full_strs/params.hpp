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

struct FsKeys
{
    const std::uint64_t* keys;
    const std::uint64_t* halo_keys;
    std::int64_t num_rows;
    std::int32_t num_orbitals;
    std::int32_t key_words;
};

struct FsTables
{
    const double* single_value;
    const double* single_delta;
    const double* single_reference;
    const double* double_value;
    const double* mixed_value;
    const std::uint64_t* reference;
    std::int64_t num_pairs;
    std::int64_t num_quads;
    std::int32_t num_orbitals;
    std::int32_t reserved;
};

struct FsVectors
{
    const double* x;
    double* y;
    const double* diagonal;
    std::int64_t num_rows;
};

struct FsGroups
{
    const std::uint32_t* members;
    const std::int32_t* offsets;
    double* partials;
    double* y;
    std::int64_t first_group;
    std::int64_t num_groups;
    std::int32_t cls;
    std::int32_t bucket;
    std::uint32_t output_begin;
    std::uint32_t output_end;
    std::uint32_t source_begin;
    std::uint32_t source_end;
};

struct FsReduce
{
    std::int32_t* rows;
    std::int32_t* rows_alt;
    double* values;
    double* values_alt;
    void* scratch;
    double* y;
    std::int64_t num_entries;
    std::uint64_t scratch_bytes;
    std::int32_t end_bit;
    std::int32_t row_begin;
    std::int32_t row_end;
    std::int32_t reserved;
};

struct FsRuns
{
    const std::int32_t* perm;
    const std::int32_t* run_rows;
    const std::int32_t* run_starts;
    const double* values;
    double* y;
    std::int64_t num_runs;
};

struct FsRdm
{
    double* gamma_alpha;
    double* gamma_beta;
    double* same_alpha;
    double* same_beta;
    double* other_alpha;
    double* other_beta;
    double* canonical_alpha;
    double* canonical_beta;
    double* mixed;
    std::int32_t num_orbitals;
    std::int32_t half;
};

// Group member: determinant row and packed changed orbitals (bits 0-7, 8-14; bit 15 = negative sign).
struct alignas(8) FsMember
{
    std::int32_t row;
    std::uint32_t orbitals;
};

// Kernel parameters for one batch of keys in a single group class.
// A cell pairs one key with one opposite-spin string; a shared cell has >=2 determinants.
struct FsKeyBatch
{
    // Determinant bitmaps. Each alpha word is 3 uint32s: (low bits, high bits, prefix det count).
    const std::int64_t* alpha_start;
    const std::uint32_t* alpha_words;
    const std::int64_t* beta_start;
    const std::uint64_t* beta_words;

    // The keys of the class. The mixed class uses the alpha single keys.
    const std::int32_t* string_start;
    const std::int32_t* strings;
    const std::uint16_t* orbitals;
    const std::uint32_t* word_start;
    const std::int64_t* cell_start;

    // The beta single keys, for the mixed class.
    const std::int32_t* beta_string_start;
    const std::int32_t* beta_strings;
    const std::uint16_t* beta_orbitals;
    const std::int32_t* beta_keys;

    // Scratch buffers.
    std::int32_t* word_key;
    std::int32_t* block_string;
    std::uint64_t* seen;
    std::uint64_t* shared;
    std::int32_t* first_shared;
    std::int32_t* cell_dets;
    std::uint16_t* dets;
    void* masks;
    std::int32_t* found;
    std::int32_t* found_size;
    std::int32_t* groups;
    void* scan_scratch;

    // Results.
    std::int32_t* offsets;
    FsMember* members;
    std::int32_t* counters;
    std::uint64_t* key_groups;
    std::uint64_t* key_members;

    std::uint64_t scan_scratch_bytes;
    std::int64_t first_key;
    std::int64_t num_keys;
    std::int64_t num_cells;
    std::int64_t num_words;
    std::int64_t max_shared;
    std::int64_t num_groups;
    std::int32_t cls;
    std::int32_t keys_per_beta;
    std::int32_t wide_masks;
    std::int32_t wide_orbitals; // Nonzero if a double key changes an orbital from 64 on.
};

// Unsigned matrix-element tables for group pairs (member parity signs applied in the kernel).
struct FsPairTables
{
    // [spin][pair]: reference value followed by per-orbital deltas for alpha then beta differences.
    const double* singles;
    const double* doubles; // [spin][pair_i][pair_j]
    const double* mixed; // [plane][beta_pair][alpha_pair]
    const std::uint64_t* alpha_strings; // string_words per string.
    const std::uint64_t* beta_strings;
    std::uint64_t alpha_reference[2];
    std::uint64_t beta_reference[2];
    // Offset to second plane of `mixed` for opposite-direction (alpha, beta) excitations (0 if equal).
    std::int64_t opposite_offset;
    std::int32_t num_orbitals;
    std::int32_t num_pairs;
    std::int32_t string_words;
};

enum FsParamStruct
{
    kFsKeys = 0,
    kFsTables = 1,
    kFsVectors = 2,
    kFsGroups = 3,
    kFsReduce = 4,
    kFsRuns = 5,
    kFsRdm = 6,
    kFsKeyBatch = 7,
    kFsPairTables = 8,
    kFsParamStructCount = 9
};

static_assert(sizeof(FsKeys) == 32, "FsKeys layout changed");
static_assert(alignof(FsKeys) == 8, "FsKeys alignment changed");
static_assert(sizeof(FsTables) == 72, "FsTables layout changed");
static_assert(alignof(FsTables) == 8, "FsTables alignment changed");
static_assert(sizeof(FsVectors) == 32, "FsVectors layout changed");
static_assert(alignof(FsVectors) == 8, "FsVectors alignment changed");
static_assert(sizeof(FsGroups) == 72, "FsGroups layout changed");
static_assert(alignof(FsGroups) == 8, "FsGroups alignment changed");
static_assert(sizeof(FsReduce) == 80, "FsReduce layout changed");
static_assert(alignof(FsReduce) == 8, "FsReduce alignment changed");
static_assert(sizeof(FsRuns) == 48, "FsRuns layout changed");
static_assert(alignof(FsRuns) == 8, "FsRuns alignment changed");
static_assert(sizeof(FsRdm) == 80, "FsRdm layout changed");
static_assert(alignof(FsRdm) == 8, "FsRdm alignment changed");
static_assert(sizeof(FsKeyBatch) == 312, "FsKeyBatch layout changed");
static_assert(alignof(FsKeyBatch) == 8, "FsKeyBatch alignment changed");
static_assert(sizeof(FsPairTables) == 96, "FsPairTables layout changed");
static_assert(alignof(FsPairTables) == 8, "FsPairTables alignment changed");
