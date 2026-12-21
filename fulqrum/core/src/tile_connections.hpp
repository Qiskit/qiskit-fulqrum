/**
 * This code is part of Fulqrum.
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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "operator_tables.hpp"
#include "subspace.hpp"
#include "tensor_product/connections.hpp"
#include "tier_utils.hpp"

/**
 * Connections from output half strings in one spin sector to a block of source half strings.
 *
 * A half string describes occupations in one sector: 0 for alpha, 1 for beta.
 * Output strings identify matrix rows; source strings identify matrix columns.
 * A tile covers a consecutive output range and one source block in that sector.
 * It stores same-sector single and double excitations, without a diagonal list.
 * Excitations that change both sectors use the separate cross-sector table.
 *
 * single_offsets and double_offsets are CSR-style row boundaries: entries for
 * local output row r lie in [offsets[r], offsets[r + 1]). Both arrays have one
 * more element than the output row count and start at zero in a built tile. The matching value
 * arrays have one value per packed entry or column; empty rows have equal boundaries.
 *
 * single_packed_entries uses pack_single: a source column, directed orbital pair,
 * own-sector sign and Jordan-Wigner (JW) sign in one 64-bit packed entry. The source
 * column is relative to the start of the tile's source block. For other-sector
 * output string b, its same-sector matrix contribution is
 * single_values[e] + own_sign * cross_table[b][directed_pair]. The packed entry's JW
 * sign is stored separately for consumers that need it; it is not an extra
 * multiplier in this expression. A directed pair is 2 * pair + direction,
 * with direction 0 when the lower orbital is occupied in the output string.
 *
 * double_columns is also block-relative, and double_values holds the matching
 * same-sector double-excitation contributions. All vectors own their storage;
 * the TileConnections structure retains no pointers to the input subspace or operator tables.
 */
template <typename T>
struct TileConnections
{
    std::vector<std::uint64_t> single_offsets;
    std::vector<std::uint64_t> single_packed_entries;
    std::vector<T> single_values;
    std::vector<std::uint64_t> double_offsets;
    std::vector<std::uint32_t> double_columns;
    std::vector<T> double_values;
};

/**
 * Find same-sector connections for a consecutive range of output half strings.
 *
 * Each result describes one output matrix row. Source columns are indices in
 * the complete half-string array of that sector; they are not yet block-relative.
 * Singles and doubles are discovered separately, using occupied and empty
 * orbitals to generate candidates and the half-key lookup to find source strings
 * present in the subspace. No full Cartesian determinant map is constructed.
 * The returned vector preserves the discovery order within each output row.
 *
 * Rows are processed with OpenMP. Each thread owns its temporary key and orbital
 * buffers. The result owns its connection/value arrays; inputs are read-only
 * and need to remain valid only for the duration of this call.
 *
 * @tparam T Value type, double or std::complex<double>.
 * @param tables Operator tables matching the subspace and sector layout.
 * @param store Non-owning view of a half-string product subspace.
 * @param groups Index from sector/orbital pairs to operator groups.
 * @param sector Excitation sector: 0 for alpha, 1 for beta.
 * @param num_pairs Number of unordered orbital pairs in each sector.
 * @param output_begin First output half-string index, inclusive.
 * @param output_end Last output half-string index, exclusive.
 * @return One StringConnections per output row; result[r] corresponds to
 *     output index output_begin + r. Source indices are sector-wide.
 * @throws std::invalid_argument If the sector or output range is invalid.
 *     Size arithmetic is checked before allocating the result vector.
 */
template <typename T>
std::vector<StringConnections<T>>
find_output_connections(const OperatorTables& tables,
                        const HalfKeyView& store,
                        const SectorGroupIndex& groups,
                        const int sector,
                        const std::array<std::size_t, 2>& num_pairs,
                        const std::size_t output_begin,
                        const std::size_t output_end)
{
    const std::size_t half_width =
        sector == 0 ? store.split_bit() : store.width() - store.split_bit();
    if(sector < 0 || sector > 1 || output_begin > output_end ||
       output_end > store.num_half_keys(sector))
        throw std::invalid_argument("Invalid tile sector or output range.");
    checked_multiply(output_end - output_begin, sizeof(StringConnections<T>));
    std::vector<StringConnections<T>> found(output_end - output_begin);
#pragma omp parallel
    {
        std::vector<KeyWord> row(store.num_words());
        std::vector<KeyWord> target(store.half_words(sector));
        std::vector<std::size_t> occupied;
        std::vector<std::size_t> empty;
#pragma omp for schedule(dynamic, 16)
        for(std::size_t string = output_begin; string < output_end; string++)
        {
            const KeyWord* key = store.half_key(sector, string);
            embed_half_string(store, sector, string, row.data());
            occupied.clear();
            empty.clear();
            for(std::size_t rank = 0; rank < half_width; rank++)
            {
                (half_bit(key, rank) ? occupied : empty).push_back(rank);
            }
            StringConnections<T>& string_found = found[string - output_begin];
            find_string_singles(tables,
                                store,
                                groups,
                                sector,
                                key,
                                row.data(),
                                occupied,
                                empty,
                                target,
                                string_found);
            find_string_doubles(tables,
                                store,
                                groups,
                                sector,
                                num_pairs,
                                key,
                                row.data(),
                                occupied,
                                empty,
                                target,
                                string_found);
        }
    }
    return found;
}

/**
 * Find the source block containing a sector-wide column index.
 *
 * Block k covers [block_bounds[k], block_bounds[k + 1]). An index equal to a
 * boundary belongs to the block starting there. Repeated boundaries describe
 * empty blocks. This helper performs no validation: callers must supply at least
 * two nondecreasing boundaries.
 *
 * @param block_bounds Source-block boundaries in sector-wide string indices.
 * @param column Source half-string index in the complete sector array.
 * @return Containing block index, or block_bounds.size() - 1 if the column is
 *     outside the covered range. This sentinel is the number of blocks.
 */
inline std::size_t block_of(const std::vector<std::size_t>& block_bounds, const std::size_t column)
{
    const std::size_t num_blocks = block_bounds.size() - 1;
    if(column < block_bounds.front() || column >= block_bounds.back())
    {
        return num_blocks;
    }
    const auto after = std::upper_bound(block_bounds.begin(), block_bounds.end(), column);
    return static_cast<std::size_t>(after - block_bounds.begin()) - 1;
}

/**
 * Convert a packed single-excitation column from sector-wide to block-relative indexing.
 *
 * Subtracts offset from the column stored in the low 32 bits. The directed pair,
 * own-sector sign and JW sign in the remaining bits are preserved.
 *
 * @param packed_entry Single-excitation packed entry produced by pack_single.
 * @param offset First sector-wide source index of the destination block.
 * @return Updated packed entry. The caller must ensure offset <= single_column(packed_entry);
 *     subtraction bounds are not checked here.
 */
inline std::uint64_t shift_single_column(const std::uint64_t packed_entry, const std::size_t offset)
{
    const std::uint64_t column = single_column(packed_entry) - offset;
    return (packed_entry & ~std::uint64_t(0xffffffffu)) | column;
}

/**
 * Partition output-row connections by source block and flatten them into tiles.
 *
 * Every returned tile has found.size() output rows, in the same order as found.
 * A connection is placed in the tile containing its source column; that column
 * is then made relative to the block's first index. Connections outside the
 * covered source range are omitted. Order within each row/block is preserved;
 * the function does not sort columns or combine duplicate connections.
 *
 * Singles and doubles get separate CSR-style offsets and matching value arrays.
 * Each offset array contains found.size() + 1 entries, even for blocks with no
 * connections. The input arrays are not changed, and the returned tiles own
 * their storage.
 *
 * @tparam T Connection value type.
 * @param found Output-row connections with sector-wide source columns and
 *     matching packed entry/column and value array lengths.
 * @param block_bounds Nondecreasing source boundaries; block k is
 *     [block_bounds[k], block_bounds[k + 1]). At least two entries are required.
 * @return One TileConnections per source block, including empty blocks.
 * @throws std::invalid_argument If boundaries are unsorted or too short.
 *     Allocation failures propagate; valid packed indices and input array
 *     lengths are caller obligations.
 */
template <typename T>
std::vector<TileConnections<T>> split_by_blocks(const std::vector<StringConnections<T>>& found,
                                                const std::vector<std::size_t>& block_bounds)
{
    if(block_bounds.size() < 2 || !std::is_sorted(block_bounds.begin(), block_bounds.end()))
        throw std::invalid_argument(
            "Tile block boundaries must be sorted and contain at least two entries.");
    const std::size_t num_blocks = block_bounds.size() - 1;
    std::vector<TileConnections<T>> tiles(num_blocks);
    for(TileConnections<T>& tile : tiles)
    {
        tile.single_offsets.assign(1, 0);
        tile.double_offsets.assign(1, 0);
    }
    for(const StringConnections<T>& string : found)
    {
        for(std::size_t edge = 0; edge < string.single_packed_entries.size(); edge++)
        {
            const std::uint64_t packed_entry = string.single_packed_entries[edge];
            const std::size_t block = block_of(block_bounds, single_column(packed_entry));
            if(block < num_blocks)
            {
                tiles[block].single_packed_entries.push_back(
                    shift_single_column(packed_entry, block_bounds[block]));
                tiles[block].single_values.push_back(string.single_values[edge]);
            }
        }
        for(std::size_t edge = 0; edge < string.double_columns.size(); edge++)
        {
            const std::size_t column = string.double_columns[edge];
            const std::size_t block = block_of(block_bounds, column);
            if(block < num_blocks)
            {
                tiles[block].double_columns.push_back(
                    static_cast<std::uint32_t>(column - block_bounds[block]));
                tiles[block].double_values.push_back(string.double_values[edge]);
            }
        }
        for(TileConnections<T>& tile : tiles)
        {
            tile.single_offsets.push_back(tile.single_packed_entries.size());
            tile.double_offsets.push_back(tile.double_columns.size());
        }
    }
    return tiles;
}

/**
 * Build block-local connections for an output range in one spin sector.
 *
 * First finds connections with sector-wide columns, then partitions them with
 * split_by_blocks. A returned tile contains every output row in the requested
 * range and only source columns within its block. Output row r represents
 * half-string index output_begin + r; source column c represents
 * half-string index block_bounds[block] + c.
 *
 * @tparam T Value type, double or std::complex<double>.
 * @param tables Operator tables matching the product subspace.
 * @param store Non-owning view of the product subspace; its owner must stay alive.
 * @param groups Sector/orbital-pair group index derived from tables.
 * @param sector Excitation sector: 0 for alpha, 1 for beta.
 * @param num_pairs Number of unordered orbital pairs in each sector.
 * @param output_begin First output half-string index, inclusive.
 * @param output_end Last output half-string index, exclusive.
 * @param block_bounds Nondecreasing sector-wide source boundaries. They may
 *     cover part of the sector but must not extend beyond the sector's half-string array.
 * @return One owning TileConnections per source block. No references to inputs
 *     are retained, and no full Cartesian determinant map is constructed.
 * @throws std::invalid_argument If the sector, output range or block boundaries
 *     are invalid. Size arithmetic is checked before allocating result arrays.
 */
template <typename T>
std::vector<TileConnections<T>> build_tile_connections(const OperatorTables& tables,
                                                       const HalfKeyView& store,
                                                       const SectorGroupIndex& groups,
                                                       const int sector,
                                                       const std::array<std::size_t, 2>& num_pairs,
                                                       const std::size_t output_begin,
                                                       const std::size_t output_end,
                                                       const std::vector<std::size_t>& block_bounds)
{
    if(sector < 0 || sector > 1 || block_bounds.size() < 2 ||
       !std::is_sorted(block_bounds.begin(), block_bounds.end()) ||
       block_bounds.back() > store.num_half_keys(sector))
        throw std::invalid_argument("Invalid tile block boundaries.");
    return split_by_blocks(find_output_connections<T>(
                               tables, store, groups, sector, num_pairs, output_begin, output_end),
                           block_bounds);
}

/**
 * Cache the other sector's contribution to same-sector single excitations.
 *
 * A single excitation changes two orbitals in sector, but its coefficient can
 * depend on occupations in the other sector. This table stores that dependency
 * separately from the single packed entry's own-sector value and sign. It does not
 * describe excitations that change both sectors.
 *
 * The returned vector is row-major. With stride = 2 * num_pairs[sector], entry
 * table[b * stride + 2 * pair + direction] is the summed cross-factor value for
 * other-sector output string other_begin + b. Direction 0 has the lower orbital
 * occupied in the excitation sector's output string; direction 1 has the higher.
 * Missing groups or empty cross-factor ranges leave zero entries.
 *
 * @tparam T Value type, double or std::complex<double>.
 * @param tables Operator tables containing the single-excitation factor ranges.
 * @param store Non-owning view of a half-string product subspace.
 * @param groups Sector/orbital-pair group index matching tables.
 * @param sector Sector of the single excitation: 0 for alpha, 1 for beta.
 * @param num_pairs Number of unordered orbital pairs in each sector.
 * @param other_begin First output string in sector 1 - sector, inclusive.
 * @param other_end Last output string in sector 1 - sector, exclusive.
 * @return Owning flat table with other_end - other_begin rows and
 *     2 * num_pairs[sector] columns. Inputs are read-only; rows use OpenMP.
 * @throws std::invalid_argument If the sector or other-sector range is invalid.
 *     Table-size overflow is rejected before allocating the table.
 */
template <typename T>
std::vector<T> build_tile_cross_table(const OperatorTables& tables,
                                      const HalfKeyView& store,
                                      const SectorGroupIndex& groups,
                                      const int sector,
                                      const std::array<std::size_t, 2>& num_pairs,
                                      const std::size_t other_begin,
                                      const std::size_t other_end)
{
    const FactorList& factors = tables.factors();
    const int other = 1 - sector;
    if(sector < 0 || sector > 1 || other_begin > other_end ||
       other_end > store.num_half_keys(1 - sector))
        throw std::invalid_argument("Invalid tile cross-table range.");
    const std::size_t directed_pairs = checked_multiply(2, num_pairs[sector]);
    const std::size_t cells = checked_multiply(other_end - other_begin, directed_pairs);
    checked_multiply(cells, sizeof(T));
    std::vector<T> table(cells, T(0));
#pragma omp parallel
    {
        std::vector<KeyWord> row(store.num_words());
#pragma omp for schedule(dynamic, 16)
        for(std::size_t string = other_begin; string < other_end; string++)
        {
            embed_half_string(store, other, string, row.data());
            T* values = table.data() + (string - other_begin) * directed_pairs;
            for(std::size_t pair = 0; pair < num_pairs[sector]; pair++)
            {
                const std::uint32_t group = groups.single[sector][pair];
                if(group == NO_GROUP)
                {
                    continue;
                }
                for(std::size_t direction = 0; direction < 2; direction++)
                {
                    const EntryRange cross = tables.group(group).single[direction].cross;
                    if(cross.end > cross.begin)
                    {
                        values[2 * pair + direction] =
                            to_value<T>(factors.sum(cross.begin, cross.end, row.data()));
                    }
                }
            }
        }
    }
    return table;
}

/**
 * Build coefficients for excitations that change one orbital pair in each spin sector.
 *
 * This is a pair-coefficient table, not a matrix indexed by determinant strings.
 * It uses the cross_sector_double groups in tables; other groups are ignored.
 * Both sectors have directed pairs: directed = 2 * pair + direction, where
 * direction 0 has the lower orbital occupied in the output string.
 *
 * The flat row-major table has 2 * num_pairs[1] beta-directed rows and
 * 4 * num_pairs[0] columns. For beta-directed index b and alpha-directed index a,
 * table[b * stride + 2 * a] holds the coefficient for alpha JW sign +1, and
 * table[b * stride + 2 * a + 1] holds its negative for alpha JW sign -1,
 * where stride = 4 * num_pairs[0]. JW means Jordan-Wigner: the occupation-parity
 * sign associated with the orbital transfer. Unused pair combinations remain zero.
 *
 * @tparam T Value type, double or std::complex<double>.
 * @param tables Classified operator tables with valid sector/rank metadata and
 *     factored cross-sector coefficients.
 * @param num_pairs Number of unordered orbital pairs in alpha (index 0) and
 *     beta (index 1), matching tables.layout().
 * @return Owning coefficient vector; no references to tables are retained.
 *     Checked size arithmetic rejects overflow; allocation failures propagate.
 */
template <typename T>
std::vector<T> build_cross_sector_table(const OperatorTables& tables,
                                        const std::array<std::size_t, 2>& num_pairs)
{
    const std::size_t alpha_columns = checked_multiply(4, num_pairs[0]);
    const std::size_t cells = checked_multiply(checked_multiply(2, num_pairs[1]), alpha_columns);
    checked_multiply(cells, sizeof(T));
    std::vector<T> table(cells, T(0));
    const std::vector<width_t>& rank = tables.layout().rank_in_sector;
    const std::vector<std::uint8_t>& sector_of = tables.layout().sector_of;

    for(std::size_t group = 0; group < tables.num_groups(); group++)
    {
        const GroupData& plan = tables.group(group);

        if(plan.tier != GroupTier::cross_sector_double)
        {
            continue;
        }

        std::array<std::vector<width_t>, 2> ranks;

        for(const width_t qubit : plan.flips)
        {
            ranks[sector_of[qubit]].push_back(rank[qubit]);
        }

        const std::size_t alpha_pair = rank_pair_index(ranks[0][0], ranks[0][1]);
        const std::size_t beta_pair = rank_pair_index(ranks[1][0], ranks[1][1]);

        for(std::size_t pattern = 0; pattern < 4; pattern++)
        {
            const std::size_t alpha_directed = 2 * alpha_pair + (pattern & 1);
            const std::size_t beta_directed = 2 * beta_pair + (pattern >> 1);
            const T value = to_value<T>(plan.cross_values[pattern]);
            T* row = table.data() + beta_directed * alpha_columns;
            row[2 * alpha_directed] = value;
            row[2 * alpha_directed + 1] = -value;
        }
    }

    return table;
}

inline void build_tile_pair_table_into(const OperatorTables& tables,
                                       const HalfKeyView& store,
                                       const SectorGroupIndex& groups,
                                       const int sector,
                                       const std::array<std::size_t, 2>& num_pairs,
                                       const std::size_t other_begin,
                                       const std::size_t other_end,
                                       const std::size_t orbitals,
                                       const bool transpose,
                                       double* out,
                                       double* out_largest,
                                       double* out_asymmetry)
{
    const FactorList& factors = tables.factors();
    const int other = 1 - sector;

    if(sector < 0 || sector > 1 || other_begin > other_end ||
       other_end > store.num_half_keys(1 - sector))
    {
        throw std::invalid_argument("Invalid tile cross-table range.");
    }

    const std::size_t n_rows = other_end - other_begin;
    const std::size_t n_pairs = num_pairs[sector];
    double largest = 0.0;
    double asymmetry = 0.0;

    if(n_rows == 0 || n_pairs == 0)
    {
        *out_largest = 0.0;
        *out_asymmetry = 0.0;
        return;
    }

    struct ActiveCross
    {
        std::size_t gpu_pair;
        EntryRange cross0;
        EntryRange cross1;
    };

    std::vector<ActiveCross> active;
    active.reserve(n_pairs);

    for(std::size_t high = 1; high < orbitals; high++)
    {
        for(std::size_t low = 0; low < high; low++)
        {
            const std::size_t core_pair = high * (high - 1) / 2 + low;
            const std::uint32_t group = groups.single[sector][core_pair];

            if(group == NO_GROUP)
            {
                continue;
            }

            const EntryRange c0 = tables.group(group).single[0].cross;
            const EntryRange c1 = tables.group(group).single[1].cross;

            if(c0.end > c0.begin || c1.end > c1.begin)
            {
                const std::size_t gpu_pair = low * (2 * orbitals - low - 1) / 2 + (high - low - 1);
                active.push_back(ActiveCross{gpu_pair, c0, c1});
            }
        }
    }

    if(!transpose)
    {
#pragma omp parallel reduction(max : largest, asymmetry)
        {
            std::vector<KeyWord> row(store.num_words());

#pragma omp for schedule(dynamic, 32)
            for(std::size_t r = 0; r < n_rows; r++)
            {
                embed_half_string(store, other, other_begin + r, row.data());
                double* dst = out + r * n_pairs;
                std::fill(dst, dst + n_pairs, 0.0);

                for(const ActiveCross& ac : active)
                {
                    double v0 = 0.0;

                    if(ac.cross0.end > ac.cross0.begin)
                    {
                        v0 = to_value<double>(
                            factors.sum(ac.cross0.begin, ac.cross0.end, row.data()));
                    }

                    double v1 = 0.0;

                    if(ac.cross1.end > ac.cross1.begin)
                    {
                        v1 = to_value<double>(
                            factors.sum(ac.cross1.begin, ac.cross1.end, row.data()));
                    }

                    dst[ac.gpu_pair] = v0;
                    const double a0 = std::abs(v0);
                    const double a1 = std::abs(v1);
                    const double diff = std::abs(v0 - v1);

                    if(a0 > largest)
                    {
                        largest = a0;
                    }

                    if(a1 > largest)
                    {
                        largest = a1;
                    }

                    if(diff > asymmetry)
                    {
                        asymmetry = diff;
                    }
                }
            }
        }
    }
    else
    {
        // Compute in row-major scratch per 32-row block, then transpose into (n_pairs, n_rows)
        constexpr std::size_t kBlock = 32;
        const std::size_t n_blocks = (n_rows + kBlock - 1) / kBlock;

#pragma omp parallel reduction(max : largest, asymmetry)
        {
            std::vector<KeyWord> row(store.num_words());
            std::vector<double> tile(kBlock * n_pairs);

#pragma omp for schedule(dynamic, 1)
            for(std::size_t blk = 0; blk < n_blocks; blk++)
            {
                const std::size_t r0 = blk * kBlock;
                const std::size_t r1 = std::min(r0 + kBlock, n_rows);
                const std::size_t cnt = r1 - r0;
                std::fill(tile.begin(), tile.begin() + cnt * n_pairs, 0.0);

                for(std::size_t dr = 0; dr < cnt; dr++)
                {
                    embed_half_string(store, other, other_begin + r0 + dr, row.data());
                    double* dst = tile.data() + dr * n_pairs;

                    for(const ActiveCross& ac : active)
                    {
                        double v0 = 0.0;

                        if(ac.cross0.end > ac.cross0.begin)
                        {
                            v0 = to_value<double>(
                                factors.sum(ac.cross0.begin, ac.cross0.end, row.data()));
                        }

                        double v1 = 0.0;

                        if(ac.cross1.end > ac.cross1.begin)
                        {
                            v1 = to_value<double>(
                                factors.sum(ac.cross1.begin, ac.cross1.end, row.data()));
                        }

                        dst[ac.gpu_pair] = v0;
                        const double a0 = std::abs(v0);
                        const double a1 = std::abs(v1);
                        const double diff = std::abs(v0 - v1);

                        if(a0 > largest)
                        {
                            largest = a0;
                        }

                        if(a1 > largest)
                        {
                            largest = a1;
                        }

                        if(diff > asymmetry)
                        {
                            asymmetry = diff;
                        }
                    }
                }

                for(std::size_t p = 0; p < n_pairs; p++)
                {
                    double* out_row = out + p * n_rows + r0;

                    for(std::size_t dr = 0; dr < cnt; dr++)
                    {
                        out_row[dr] = tile[dr * n_pairs + p];
                    }
                }
            }
        }
    }

    *out_largest = largest;
    *out_asymmetry = asymmetry;
}

/**
 * Extracts exact linear weights (C0, W) such that for every half-string r in
 * sector (1 - sector) with bits b_q in {0, 1} for q in [0, other_orbitals):
 *   pair_table[r, p] = C0[p] + sum_{q=0}^{other_orbitals-1} b_q * W[q, p].
 * Returns false if any active entry depends on more than one bit in (1 - sector).
 */
inline bool extract_linear_pair_table(const OperatorTables& tables,
                                      const HalfKeyView& store,
                                      const SectorGroupIndex& groups,
                                      const int sector,
                                      const std::array<std::size_t, 2>& num_pairs,
                                      const std::size_t orbitals,
                                      const std::size_t other_orbitals,
                                      double* c0_0,
                                      double* w_0,
                                      double* c0_1,
                                      double* w_1)
{
    if(sector < 0 || sector > 1)
    {
        return false;
    }

    const FactorList& factors = tables.factors();
    const std::size_t n_words = factors.num_words;
    const std::size_t n_pairs = num_pairs[sector];

    if(n_pairs == 0)
    {
        return true;
    }

    std::fill(c0_0, c0_0 + n_pairs, 0.0);
    std::fill(c0_1, c0_1 + n_pairs, 0.0);

    if(other_orbitals > 0)
    {
        std::fill(w_0, w_0 + other_orbitals * n_pairs, 0.0);
        std::fill(w_1, w_1 + other_orbitals * n_pairs, 0.0);
    }

    const int other = 1 - sector;
    std::size_t shift = 0;

    if(other != 0)
    {
        shift = store.split_bit();
    }

    const std::size_t other_end_bit = shift + other_orbitals;

    // Precompute mask of bits belonging to [shift, other_end_bit) per word.
    std::vector<KeyWord> other_mask(n_words, KeyWord(0));

    for(std::size_t bit = shift; bit < other_end_bit; bit++)
    {
        const std::size_t w = bit / KEY_WORD_BITS;

        if(w < n_words)
        {
            other_mask[w] |= (KeyWord(1) << (bit % KEY_WORD_BITS));
        }
    }

    auto accumulate_range =
        [&](const EntryRange range, const std::size_t gpu_pair, double* c0, double* w_mat) -> bool {
        for(std::size_t entry = range.begin; entry < range.end; entry++)
        {
            const KeyWord* projector = factors.entry_masks(entry);
            const KeyWord* expected = projector + n_words;
            const KeyWord* parity = expected + n_words;

            bool always_zero = false;
            int active_count = 0;
            std::size_t active_bit = 0;
            std::size_t active_word = 0;
            KeyWord active_bit_mask = 0;

            for(std::size_t w = 0; w < n_words; w++)
            {
                const KeyWord proj = projector[w];
                const KeyWord exp = expected[w];
                const KeyWord par = parity[w];
                const KeyWord om = other_mask[w];

                // Any expected bit outside `other` (where row is always 0) or
                // where projector is 0 causes mismatch != 0 for every row.
                if((exp & (~om | ~proj)) != 0)
                {
                    always_zero = true;
                    break;
                }

                const KeyWord active = (proj | par) & om;

                if(active != 0)
                {
                    const int cnt = __builtin_popcountll(active);
                    active_count += cnt;

                    if(active_count > 1)
                    {
                        return false;
                    }

                    const unsigned int tz = static_cast<unsigned int>(__builtin_ctzll(active));
                    active_word = w;
                    active_bit = w * KEY_WORD_BITS + tz;
                    active_bit_mask = KeyWord(1) << tz;
                }
            }

            if(always_zero)
            {
                continue;
            }

            const double val = to_value<double>(factors.values[entry]);

            if(active_count == 0)
            {
                c0[gpu_pair] += val;
            }
            else
            {
                const KeyWord proj = projector[active_word];
                const KeyWord exp = expected[active_word];
                const KeyWord par = parity[active_word];

                double v0 = 0.0;

                if((exp & active_bit_mask) == 0)
                {
                    v0 = val;
                }

                double v1 = 0.0;

                if(((proj ^ exp) & active_bit_mask) == 0)
                {
                    if((par & active_bit_mask) != 0)
                    {
                        v1 = -val;
                    }
                    else
                    {
                        v1 = val;
                    }
                }

                const std::size_t q = active_bit - shift;
                c0[gpu_pair] += v0;
                w_mat[q * n_pairs + gpu_pair] += (v1 - v0);
            }
        }

        return true;
    };

    for(std::size_t high = 1; high < orbitals; high++)
    {
        for(std::size_t low = 0; low < high; low++)
        {
            const std::size_t core_pair = high * (high - 1) / 2 + low;
            const std::uint32_t group = groups.single[sector][core_pair];

            if(group == NO_GROUP)
            {
                continue;
            }

            const EntryRange r0 = tables.group(group).single[0].cross;
            const EntryRange r1 = tables.group(group).single[1].cross;

            if(r0.end == r0.begin && r1.end == r1.begin)
            {
                continue;
            }

            const std::size_t gpu_pair = low * (2 * orbitals - low - 1) / 2 + (high - low - 1);

            if(!accumulate_range(r0, gpu_pair, c0_0, w_0))
            {
                return false;
            }

            if(!accumulate_range(r1, gpu_pair, c0_1, w_1))
            {
                return false;
            }
        }
    }

    return true;
}

inline void build_aabb_coefficients_into(const OperatorTables& tables,
                                         const std::size_t num_alpha,
                                         const std::size_t num_beta,
                                         double* out)
{
    std::size_t alpha_pairs = 0;

    if(num_alpha > 1)
    {
        alpha_pairs = num_alpha * (num_alpha - 1) / 2;
    }

    std::size_t beta_pairs = 0;

    if(num_beta > 1)
    {
        beta_pairs = num_beta * (num_beta - 1) / 2;
    }

    if(alpha_pairs == 0 || beta_pairs == 0)
    {
        return;
    }

    std::fill(out, out + beta_pairs * alpha_pairs, 0.0);
    const std::vector<width_t>& rank = tables.layout().rank_in_sector;
    const std::vector<std::uint8_t>& sector_of = tables.layout().sector_of;

    for(std::size_t group = 0; group < tables.num_groups(); group++)
    {
        const GroupData& plan = tables.group(group);

        if(plan.tier != GroupTier::cross_sector_double)
        {
            continue;
        }

        std::size_t a[2];
        std::size_t b[2];
        int na = 0;
        int nb = 0;

        for(const width_t qubit : plan.flips)
        {
            if(sector_of[qubit] == 0)
            {
                a[na++] = rank[qubit];
            }
            else
            {
                b[nb++] = rank[qubit];
            }
        }

        const std::size_t al = std::min(a[0], a[1]);
        const std::size_t ah = std::max(a[0], a[1]);
        const std::size_t bl = std::min(b[0], b[1]);
        const std::size_t bh = std::max(b[0], b[1]);
        const std::size_t a_gpu = al * (2 * num_alpha - al - 1) / 2 + (ah - al - 1);
        const std::size_t b_gpu = bl * (2 * num_beta - bl - 1) / 2 + (bh - bl - 1);
        out[b_gpu * alpha_pairs + a_gpu] = to_value<double>(plan.cross_values[0]);
    }
}

inline void tile_edge_values(const OperatorTables& tables,
                             const HalfKeyView& store,
                             const SectorGroupIndex& groups,
                             const int sector,
                             const std::array<std::size_t, 2>& num_pairs,
                             const std::size_t bra_begin,
                             const std::size_t num_bra,
                             const std::int64_t* single_offsets,
                             const std::uint8_t* single_positions,
                             const std::int64_t* double_offsets,
                             const std::uint8_t* double_positions,
                             double* single_values,
                             std::int8_t* own_signs,
                             std::int8_t* jw_signs,
                             double* double_values)
{
    if(sector < 0 || sector > 1 || checked_add(bra_begin, num_bra) > store.num_half_keys(sector))
    {
        throw std::invalid_argument("Invalid tile sector or bra range.");
    }

#pragma omp parallel
    {
        std::vector<KeyWord> row(store.num_words());

#pragma omp for schedule(dynamic, 64)
        for(std::size_t string = 0; string < num_bra; string++)
        {
            const KeyWord* key = store.half_key(sector, bra_begin + string);
            embed_half_string(store, sector, bra_begin + string, row.data());

            for(std::int64_t edge = single_offsets[string]; edge < single_offsets[string + 1];
                edge++)
            {
                const std::size_t low =
                    std::min(single_positions[2 * edge], single_positions[2 * edge + 1]);
                const std::size_t high =
                    std::max(single_positions[2 * edge], single_positions[2 * edge + 1]);
                single_values[edge] = 0.0;
                own_signs[edge] = 0;
                jw_signs[edge] = static_cast<std::int8_t>(between_sign(key, low, high));

                if(half_bit(key, low) == half_bit(key, high))
                {
                    continue;
                }

                const SingleConnection<double> connection =
                    single_connection<double>(tables,
                                              groups,
                                              sector,
                                              row.data(),
                                              rank_pair_index(low, high),
                                              half_bit(key, low) ? 0 : 1);
                single_values[edge] = connection.value;
                own_signs[edge] = static_cast<std::int8_t>(connection.own_sign);
            }

            for(std::int64_t edge = double_offsets[string]; edge < double_offsets[string + 1];
                edge++)
            {
                std::array<std::size_t, 4> ranks;
                int occupied = 0;

                for(std::size_t flip = 0; flip < 4; flip++)
                {
                    ranks[flip] = double_positions[4 * edge + flip];
                    occupied += half_bit(key, ranks[flip]);
                }

                std::sort(ranks.begin(), ranks.end());
                double_values[edge] = 0.0;

                if(occupied != 2)
                {
                    continue;
                }

                const std::uint32_t group =
                    double_connection_group(groups, sector, num_pairs, ranks);

                if(group != NO_GROUP)
                {
                    double_values[edge] =
                        double_connection_value<double>(tables, group, key, row.data(), ranks);
                }
            }
        }
    }
}

inline void tile_edge_values_split(const OperatorTables& tables,
                                   const HalfKeyView& store,
                                   const SectorGroupIndex& groups,
                                   const int sector,
                                   const std::array<std::size_t, 2>& num_pairs,
                                   const std::size_t bra_begin,
                                   const std::size_t num_bra,
                                   const std::int64_t* single_offsets,
                                   const std::uint8_t* s_p0,
                                   const std::uint8_t* s_p1,
                                   const std::int64_t* double_offsets,
                                   const std::uint8_t* d_p0,
                                   const std::uint8_t* d_p1,
                                   const std::uint8_t* d_p2,
                                   const std::uint8_t* d_p3,
                                   double* single_values,
                                   std::int8_t* own_signs,
                                   std::int8_t* jw_signs,
                                   double* double_values)
{
    if(sector < 0 || sector > 1 || checked_add(bra_begin, num_bra) > store.num_half_keys(sector))
    {
        throw std::invalid_argument("Invalid tile sector or bra range.");
    }

#pragma omp parallel
    {
        std::vector<KeyWord> row(store.num_words());

#pragma omp for schedule(dynamic, 64)
        for(std::size_t string = 0; string < num_bra; string++)
        {
            const KeyWord* key = store.half_key(sector, bra_begin + string);
            embed_half_string(store, sector, bra_begin + string, row.data());

            for(std::int64_t edge = single_offsets[string]; edge < single_offsets[string + 1];
                edge++)
            {
                const std::size_t p0 = s_p0[edge];
                const std::size_t p1 = s_p1[edge];
                std::size_t low = p0;
                std::size_t high = p1;

                if(p1 < p0)
                {
                    low = p1;
                    high = p0;
                }

                single_values[edge] = 0.0;
                own_signs[edge] = 0;
                jw_signs[edge] = static_cast<std::int8_t>(between_sign(key, low, high));

                if(half_bit(key, low) == half_bit(key, high))
                {
                    continue;
                }

                int direction = 1;

                if(half_bit(key, low))
                {
                    direction = 0;
                }

                const SingleConnection<double> connection = single_connection<double>(
                    tables, groups, sector, row.data(), rank_pair_index(low, high), direction);
                single_values[edge] = connection.value;
                own_signs[edge] = static_cast<std::int8_t>(connection.own_sign);
            }

            for(std::int64_t edge = double_offsets[string]; edge < double_offsets[string + 1];
                edge++)
            {
                std::array<std::size_t, 4> ranks = {d_p0[edge], d_p1[edge], d_p2[edge], d_p3[edge]};
                const int occupied = half_bit(key, ranks[0]) + half_bit(key, ranks[1]) +
                                     half_bit(key, ranks[2]) + half_bit(key, ranks[3]);

                double_values[edge] = 0.0;

                if(occupied != 2)
                {
                    continue;
                }

                if(!(ranks[0] < ranks[1] && ranks[1] < ranks[2] && ranks[2] < ranks[3]))
                {
                    std::sort(ranks.begin(), ranks.end());
                }

                const std::uint32_t group =
                    double_connection_group(groups, sector, num_pairs, ranks);

                if(group != NO_GROUP)
                {
                    double_values[edge] =
                        double_connection_value<double>(tables, group, key, row.data(), ranks);
                }
            }
        }
    }
}
