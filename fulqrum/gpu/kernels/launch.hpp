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
 * Modified: descriptive GPU flag and clique names.
 */
#pragma once

#include <cstddef>

#include "formats/params.hpp"

extern "C"
{
    // Format utilities and tile-connection indexing.
    int fq_unpack_sell(const std::int64_t* ptr,
                       const std::int64_t* off,
                       const int* lengths,
                       const double* packed,
                       double* values,
                       int rows,
                       const int* columns,
                       const std::int64_t* other_ptr,
                       const int* other_columns,
                       const double* other_values,
                       int* flags,
                       void* stream);
    int fq_rsl_coefficients(const std::int32_t* first,
                            const std::int32_t* count,
                            const std::uint64_t* members,
                            const double* coefficients,
                            int width,
                            int orbitals,
                            int pairs,
                            int blocks,
                            double* table,
                            void* stream);
    int
    fq_index_tile(const std::uint64_t* src, int columns, int* slots, unsigned mask, void* stream);
    int fq_mask_connections(const std::uint64_t* bra,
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
                            void* stream);
    int fq_tile_connections(const std::uint64_t* bra,
                            const std::uint64_t* src,
                            int rows,
                            int columns,
                            int words,
                            bool singles,
                            std::int64_t* ptr2,
                            std::int64_t* ptr4,
                            std::int32_t* output,
                            void* stream);

    // Diagonal evaluation, minimum reduction, and Jacobi preconditioner.

    int fq_launch_diagonal_minimum(const FqTileGeometry* geometry,
                                   const FqDiagonalTables* tables,
                                   double* minima,
                                   std::int64_t* indices,
                                   int blocks,
                                   void* stream);

    int fq_launch_diagonal(const FqTileGeometry* geometry,
                           const FqVectors* vectors,
                           const FqDiagonalTables* tables,
                           void* stream);

    int fq_launch_diagonal_shifted_inverse(const FqTileGeometry* geometry,
                                           const FqDiagonalTables* tables,
                                           const double* x,
                                           double* y,
                                           long long offset,
                                           long long count,
                                           double shift,
                                           void* stream);

    // Same-spin single excitations.
    int fq_launch_alpha_singles_pair(const FqTileGeometry* geometry,
                                     const FqVectors* vectors,
                                     const FqAlphaSinglePairTables* tables,
                                     void* stream);

    int fq_launch_alpha_singles_delta(const FqTileGeometry* geometry,
                                      const FqVectors* vectors,
                                      const FqAlphaSingleDeltaTables* tables,
                                      void* stream);

    int fq_launch_beta_singles_pair(const FqTileGeometry* geometry,
                                    const FqVectors* vectors,
                                    const FqBetaSinglePairTables* tables,
                                    void* stream);

    int fq_launch_beta_singles_delta(const FqTileGeometry* geometry,
                                     const FqVectors* vectors,
                                     const FqBetaSingleDeltaTables* tables,
                                     void* stream);

    // Same-spin double excitations (SELL and dense class tiles).
    int fq_launch_alpha_doubles(const FqTileGeometry* geometry,
                                const FqVectors* vectors,
                                const FqAlphaDoubleTables* tables,
                                void* stream);

    int fq_launch_beta_doubles(const FqTileGeometry* geometry,
                               const FqVectors* vectors,
                               const FqBetaDoubleTables* tables,
                               void* stream);

    int fq_launch_beta_doubles_class(const FqTileGeometry* geometry,
                                     const FqVectors* vectors,
                                     const FqBetaDoubleClassTables* tables,
                                     void* stream);

    int fq_launch_alpha_doubles_class(const FqTileGeometry* geometry,
                                      const FqVectors* vectors,
                                      const FqAlphaDoubleClassTables* tables,
                                      void* stream);

    // Cross-spin (alpha-beta) excitations (SELL, direct, clique, LBG, RSL).
    int fq_launch_cross_sell(const FqTileGeometry* geometry,
                             const FqVectors* vectors,
                             const FqCrossSellTables* tables,
                             void* stream);

    int fq_launch_cross_direct(const FqTileGeometry* geometry,
                               const FqVectors* vectors,
                               const FqCrossDirectTables* tables,
                               void* stream);

    int fq_prepare_cross_clique(int max_shared_bytes);

    int fq_launch_cross_clique(const FqTileGeometry* geometry,
                               const FqVectors* vectors,
                               const FqCrossCliqueTables* tables,
                               void* stream);

    int fq_cross_clique_panel_row(int bucket);

    int fq_launch_cross_clique_gated(const FqTileGeometry* geometry,
                                     const FqVectors* vectors,
                                     const FqCrossCliqueTables* tables,
                                     void* stream);

    int fq_launch_cross_clique_pack(const FqTileGeometry* geometry,
                                    const FqVectors* vectors,
                                    const FqCrossCliqueTables* tables,
                                    void* stream);

    int
    fq_launch_lbg_finite(const double* source, long long n, std::int32_t* nonfinite, void* stream);

    int fq_launch_cross_lbg(const FqTileGeometry* geometry,
                            const FqVectors* vectors,
                            const FqCrossCliqueTables* tables,
                            const FqCrossLbgTables* lbg,
                            void* stream);

    int fq_launch_cross_rsl(const FqTileGeometry* geometry,
                            const FqVectors* vectors,
                            const FqCrossRslTables* rsl,
                            void* stream);

    // On-device excitation table builders.
    int fq_launch_build_alpha_doubles(const FqTileGeometry* geometry,
                                      const FqTermTables* terms,
                                      const FqDoublesBuildTables* tables,
                                      void* stream);

    int fq_launch_build_beta_doubles(const FqTileGeometry* geometry,
                                     const FqTermTables* terms,
                                     const FqDoublesBuildTables* tables,
                                     void* stream);

    int fq_launch_build_alpha_singles(const FqTileGeometry* geometry,
                                      const FqTermTables* terms,
                                      const FqSinglesBuildTables* tables,
                                      void* stream);

    int fq_launch_build_beta_singles(const FqTileGeometry* geometry,
                                     const FqTermTables* terms,
                                     const FqSinglesBuildTables* tables,
                                     void* stream);

    // Error reporting, ABI size checks, and FP64 MMA microbenchmark probe.
    const char* fq_error_name(int status);

    std::size_t fq_param_struct_size(int which);

    int fq_probe_fp64_mma(int iterations,
                          float* mma_ms,
                          float* scalar_ms,
                          float* copy_ms,
                          double* flops,
                          double* copy_bytes,
                          int* exact);
}
