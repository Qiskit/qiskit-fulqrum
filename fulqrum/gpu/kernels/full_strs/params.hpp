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

struct FsKeys
{
    const std::uint64_t* keys;
    const std::uint64_t* halo_keys;
    std::int64_t num_rows;
    std::int32_t num_orbitals;
    std::int32_t key_words;
};

struct FsVectors
{
    const double* x;
    double* y;
    const double* diagonal;
    std::int64_t num_rows;
};

// The diagonal of the alpha-line layout computed from energies: one thread block for each alpha line.
// alpha_lines has one more entry than there are lines: the end of the last line.
struct FsDiagonalLines
{
    const double* x;
    double* y;
    const std::uint64_t* const* alpha_lines;
    const std::uint64_t* alpha_strings;
    const std::uint64_t* beta_strings;
    const double* alpha_energy;
    const double* beta_energy;
    const double* pair;
    std::int64_t num_lines;
    std::int32_t num_orbitals;
    std::int32_t string_words;
};

struct FsCliques
{
    const std::uint32_t* members;
    const std::int32_t* offsets;
    double* partials;
    double* y;
    std::int64_t first_clique;
    std::int64_t num_cliques;
    std::int32_t cls;
    std::int32_t bucket;
    std::uint32_t output_begin;
    std::uint32_t output_end;
    std::uint32_t source_begin;
    std::uint32_t source_end;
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

// A determinant of a clique, and the orbitals in which it differs from the parent of the clique: bits
// 0-7 and 8-14. Bit 15 is set if its sign is negative.
struct alignas(8) FsMember
{
    std::int32_t row;
    std::uint32_t orbitals;
};

// A batch of parents of one clique class. A cell is one parent paired with one string of the other spin;
// a shared cell has at least two determinants.
struct FsParentBatch
{
    // Bitmaps of the determinants. For each alpha string, a pointer to its first span of bitmap words;
    // see alpha_word and alpha_row_before in elements.cuh.
    const std::uint64_t* const* alpha_lines;
    const std::int64_t* beta_start;
    const std::uint64_t* beta_words;

    // The parents of the class. The mixed class uses the alpha single parents.
    const std::int32_t* string_start;
    const std::int32_t* strings;
    const std::uint16_t* orbitals;
    const std::uint32_t* word_start;
    const std::int64_t* cell_start;

    // The beta single parents, for the mixed class.
    const std::int32_t* beta_string_start;
    const std::int32_t* beta_strings;
    const std::uint16_t* beta_orbitals;
    const std::int32_t* beta_parents;

    // Scratch buffers.
    std::int32_t* word_parent;
    std::int32_t* block_string;
    std::uint64_t* seen;
    std::uint64_t* shared;
    std::int32_t* first_shared;
    std::int32_t* cell_dets;
    std::uint16_t* dets;
    void* masks;
    std::int32_t* found;
    std::int32_t* found_size;
    std::int32_t* cliques;
    void* scan_scratch;

    // Results.
    std::int32_t* offsets;
    FsMember* members;
    std::int32_t* counters;
    std::uint64_t* parent_cliques;
    std::uint64_t* parent_members;
    std::uint64_t* parent_pairs;

    std::uint64_t scan_scratch_bytes;
    std::int64_t first_parent;
    std::int64_t num_parents;
    std::int64_t num_cells;
    std::int64_t num_words;
    std::int64_t max_shared;
    std::int64_t num_cliques;
    // Rows below split_row are rows of the vectors of the multiplication; the others are row - split_row
    // of x_remote and y_remote.
    const double* x_remote;
    double* y_remote;
    std::int64_t split_row;
    std::int32_t cls;
    std::int32_t parents_per_beta;
    std::int32_t mask_bits; // The mixed mask width in bits: 32, 64 or 128.
    std::int32_t wide_orbitals; // Nonzero if a double parent changes an orbital from 64 on.
    std::int32_t write_warp; // Nonzero: the mixed members are written by one warp for each clique.
};

// The matrix elements between the members of a clique, without the signs of the members.
struct FsPairTables
{
    // For each spin and orbital pair: the value for the reference strings, then the change for each
    // orbital in which the alpha and the beta string differ from them.
    const double* singles;
    const double* doubles; // One plane for each spin, or one for both: pair of one member by that of the other.
    const double* mixed; // Beta orbital pair by alpha orbital pair.
    // Where the doubles of the beta spin start: 0 if both spins share one plane of doubles.
    std::int64_t doubles_beta_offset;
    const std::uint64_t* alpha_strings; // string_words words for each string.
    const std::uint64_t* beta_strings;
    std::uint64_t alpha_reference[2];
    std::uint64_t beta_reference[2];
    // Where the mixed values start if the alpha and the beta orbital change in opposite directions.
    std::int64_t opposite_offset;
    std::int32_t num_orbitals;
    std::int32_t num_pairs;
    std::int32_t string_words;
};

enum FsParamStruct
{
    kFsKeys = 0,
    kFsVectors = 1,
    kFsCliques = 2,
    kFsRdm = 3,
    kFsParentBatch = 4,
    kFsPairTables = 5,
    kFsDiagonalLines = 6,
    kFsParamStructCount = 7
};

static_assert(sizeof(FsKeys) == 32, "FsKeys layout changed");
static_assert(alignof(FsKeys) == 8, "FsKeys alignment changed");
static_assert(sizeof(FsVectors) == 32, "FsVectors layout changed");
static_assert(alignof(FsVectors) == 8, "FsVectors alignment changed");
static_assert(sizeof(FsDiagonalLines) == 80, "FsDiagonalLines layout changed");
static_assert(alignof(FsDiagonalLines) == 8, "FsDiagonalLines alignment changed");
static_assert(sizeof(FsCliques) == 72, "FsCliques layout changed");
static_assert(alignof(FsCliques) == 8, "FsCliques alignment changed");
static_assert(sizeof(FsRdm) == 80, "FsRdm layout changed");
static_assert(alignof(FsRdm) == 8, "FsRdm alignment changed");
static_assert(sizeof(FsParentBatch) == 344, "FsParentBatch layout changed");
static_assert(alignof(FsParentBatch) == 8, "FsParentBatch alignment changed");
static_assert(sizeof(FsPairTables) == 104, "FsPairTables layout changed");
static_assert(alignof(FsPairTables) == 8, "FsPairTables alignment changed");
static_assert(offsetof(FsPairTables, singles) == 0, "FsPairTables.singles moved");
static_assert(offsetof(FsPairTables, doubles) == 8, "FsPairTables.doubles moved");
static_assert(offsetof(FsPairTables, mixed) == 16, "FsPairTables.mixed moved");
static_assert(offsetof(FsPairTables, doubles_beta_offset) == 24, "FsPairTables.doubles_beta_offset moved");
static_assert(offsetof(FsPairTables, alpha_strings) == 32, "FsPairTables.alpha_strings moved");
static_assert(offsetof(FsPairTables, beta_strings) == 40, "FsPairTables.beta_strings moved");
static_assert(offsetof(FsPairTables, alpha_reference) == 48, "FsPairTables.alpha_reference moved");
static_assert(offsetof(FsPairTables, beta_reference) == 64, "FsPairTables.beta_reference moved");
static_assert(offsetof(FsPairTables, opposite_offset) == 80, "FsPairTables.opposite_offset moved");
static_assert(offsetof(FsPairTables, num_orbitals) == 88, "FsPairTables.num_orbitals moved");
static_assert(offsetof(FsPairTables, num_pairs) == 92, "FsPairTables.num_pairs moved");
static_assert(offsetof(FsPairTables, string_words) == 96, "FsPairTables.string_words moved");
