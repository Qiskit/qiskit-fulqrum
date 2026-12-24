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

#include "params.hpp"

extern "C"
{

    int fs_launch_diagonal(const FsVectors* vectors, void* stream);

    int fs_launch_diagonal_lines(const FsDiagonalLines* lines, void* stream);

    int fs_launch_string_energies(const std::uint64_t* strings,
                                  std::int64_t num_strings,
                                  int num_words,
                                  int shift,
                                  int num_orbitals,
                                  const double* single,
                                  const double* pair,
                                  double constant,
                                  double* out,
                                  void* stream);

    std::size_t fs_clique_offsets_scratch_bytes(std::int64_t num_cliques);

    // Finds the cliques of a batch of parents. Writes the clique count and the bucket sizes to counters.
    // If parent_cliques is not null, only adds the clique, member and pair counts of each parent.
    int fs_find_cliques(const FsParentBatch* batch, void* stream);

    // Writes the offsets and the members of the cliques that fs_find_cliques found.
    int fs_write_cliques(const FsParentBatch* batch, void* stream);
    // Writes the members again with the kernel that write_warp selects: the cliques are already sorted and counted.
    int fs_write_members(const FsParentBatch* batch, void* stream);

    // Adds the products of the cliques that fs_write_cliques wrote to y. bucket_sizes holds the
    // number of cliques in each size bucket.
    int fs_multiply_cliques(const FsParentBatch* batch,
                            const FsPairTables* tables,
                            const std::int32_t* bucket_sizes,
                            const double* x,
                            double* y,
                            void* stream);

    std::size_t fs_param_struct_size(int which);

    // Returns the offset of `doubles_beta_offset` in `FsPairTables`; a library built before the field is missing it.
    std::size_t fs_pair_tables_abi();

    // Returns the size in bytes of the mask type of a mixed batch, or 0 if `mask_bits` is not 32, 64 or 128.
    std::size_t fs_mask_size(int mask_bits);

    const char* fs_error_name(int status);

    int fs_launch_rdm_cliques(const FsKeys* keys,
                              const FsCliques* cliques,
                              const FsRdm* out,
                              const double* x,
                              void* stream);

    int fs_launch_pair_occupation(const FsKeys* keys,
                                  const double* x,
                                  double* occupation,
                                  int sectors,
                                  int num_orbitals,
                                  void* stream);
}
