# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# distutils: language = c++
# cython: language_level=3


cimport cython
cimport openmp
from cython.operator cimport dereference as deref
from cython.parallel cimport prange
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.string cimport memcpy
from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.vector cimport vector

import numpy as np

from ...core.constants cimport width_t
from ...core.half_key_view cimport HalfKeyView
from ...core.spmv cimport FulqrumSpMV
from ...core.tensor_product_cpu cimport GroupTier, OperatorTables, SectorLayout


cdef extern from "<array>":
    cdef cppclass PairCounts "std::array<std::size_t, 2>":
        PairCounts()
        size_t& operator[](size_t)


cdef extern from "../../core/src/sector_layout.hpp":
    vector[uint8_t] tile_block_sectors "block_sectors"(width_t width, width_t split)


cdef extern from "../../core/src/tile_connections.hpp":
    cdef cppclass TileSectorGroupIndex "SectorGroupIndex":
        pass

    cdef cppclass TileConnections[T]:
        vector[uint64_t] single_offsets
        vector[uint64_t] single_packed_entries
        vector[T] single_values
        vector[uint64_t] double_offsets
        vector[uint32_t] double_columns
        vector[T] double_values

    TileSectorGroupIndex tile_index_groups "index_sector_groups"(
        const OperatorTables& tables,
        const PairCounts& num_pairs,
    ) except +
    vector[TileConnections[T]] build_tile_connections[T](
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t output_begin,
        size_t output_end,
        const vector[size_t]& block_bounds,
    ) except +
    vector[T] build_tile_cross_table[T](
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t other_begin,
        size_t other_end,
    ) except +
    void tile_edge_values(
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t bra_begin,
        size_t num_bra,
        const int64_t* single_offsets,
        const uint8_t* single_positions,
        const int64_t* double_offsets,
        const uint8_t* double_positions,
        double* single_values,
        int8_t* own_signs,
        int8_t* jw_signs,
        double* double_values,
    ) except +
    vector[T] tile_cross_sector_table "build_cross_sector_table"[T](
        const OperatorTables& tables,
        const PairCounts& num_pairs,
    ) except +
    void build_tile_pair_table_into(
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t other_begin,
        size_t other_end,
        size_t orbitals,
        bool transpose,
        double* out,
        double* out_largest,
        double* out_asymmetry,
    ) nogil except +
    bool extract_linear_pair_table(
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t orbitals,
        size_t other_orbitals,
        double* c0_0,
        double* w_0,
        double* c0_1,
        double* w_1,
    ) nogil except +
    void build_aabb_coefficients_into(
        const OperatorTables& tables,
        size_t num_alpha,
        size_t num_beta,
        double* out,
    ) nogil except +
    void tile_edge_values_split(
        const OperatorTables& tables,
        const HalfKeyView& store,
        const TileSectorGroupIndex& groups,
        int sector,
        const PairCounts& num_pairs,
        size_t bra_begin,
        size_t num_bra,
        const int64_t* single_offsets,
        const uint8_t* s_p0,
        const uint8_t* s_p1,
        const int64_t* double_offsets,
        const uint8_t* d_p0,
        const uint8_t* d_p1,
        const uint8_t* d_p2,
        const uint8_t* d_p3,
        double* single_values,
        int8_t* own_signs,
        int8_t* jw_signs,
        double* double_values,
    ) nogil except +


cdef extern from "../kernels/formats/sell.hpp" namespace "fq::sell":
    const int kSliceRows
    const long long kMaxSlots


cdef extern from "../kernels/formats/edge_word.hpp" namespace "fq::edge_word":
    const int kCrossPairShift
    const int kCrossSignShift
    const uint32_t kCrossMaxPair
    const uint32_t kSignedPairNegative
    uint64_t pack_cross(uint32_t column, uint32_t pair, int sign) noexcept nogil


SELL_SLICE_ROWS = kSliceRows
SELL_MAX_SLOTS = kMaxSlots
CROSS_PAIR_SHIFT = kCrossPairShift
CROSS_SIGN_SHIFT = kCrossSignShift
CROSS_MAX_PAIR = kCrossMaxPair
SIGNED_PAIR_NEGATIVE = kSignedPairNegative
MAX_DIRECTED_PAIRS = 0xFFFF
MAX_TILE_WORDS = 2


ctypedef fused SellEntry:
    int32_t
    double
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def scatter_sell(
    const int64_t[::1] ptr,
    const int64_t[::1] off,
    const SellEntry[::1] values,
    int warp,
    const int32_t[::1] pairs=None,
    const int8_t[::1] signs=None,
):
    """Scatter CSR entries into SELL-C-sigma slices without a per-edge index array.

    When ``pairs`` (and ``signs``) are provided, each ``int32`` column entry is
    packed into a 64-bit cross-edge word via ``pack_cross``.
    """
    cdef Py_ssize_t rows = ptr.shape[0] - 1
    cdef Py_ssize_t block, row, edge, slot, stop, width
    cdef SellEntry[::1] plain
    cdef uint64_t[::1] packed
    cdef bint pack = pairs is not None

    if rows < 0 or warp <= 0 or off.shape[0] != (rows + warp - 1) // warp + 1:
        raise ValueError("invalid SELL dimensions")
    if ptr[0] != 0 or off[0] != 0 or ptr[rows] > values.shape[0]:
        raise ValueError("invalid CSR payload")
    if pack and (
        SellEntry is not int32_t
        or signs is None
        or pairs.shape[0] < ptr[rows]
        or signs.shape[0] < ptr[rows]
    ):
        raise ValueError("invalid packed SELL payload")

    for block in range(off.shape[0] - 1):
        if off[block + 1] < off[block] or off[block + 1] > kMaxSlots:
            raise ValueError("invalid SELL offsets")
        width = (off[block + 1] - off[block]) // warp
        for row in range(block * warp, min(rows, (block + 1) * warp)):
            if ptr[row + 1] < ptr[row] or ptr[row + 1] - ptr[row] > width:
                raise ValueError("CSR row does not fit SELL slice")

    if pack:
        result = np.zeros(off[off.shape[0] - 1], dtype=np.uint64)
        packed = result
    else:
        result = np.zeros(off[off.shape[0] - 1], dtype=np.asarray(values).dtype)
        plain = result

    for block in prange(
        off.shape[0] - 1,
        nogil=True,
        schedule="guided",
        use_threads_if=ptr[rows] >= 65536,
    ):
        stop = min(rows, (block + 1) * warp)
        for row in range(block * warp, stop):
            for edge in range(ptr[row], ptr[row + 1]):
                slot = off[block] + row - block * warp + (edge - ptr[row]) * warp
                if pack:
                    packed[slot] = pack_cross(
                        <uint32_t>values[edge], pairs[edge], signs[edge]
                    )
                else:
                    plain[slot] = values[edge]

    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def retile_sorted(
    const uint64_t[::1] words,
    const int32_t[::1] offsets,
    const int32_t[::1] pairs,
    const int32_t[::1] tiles,
    int tile_rows,
):
    """Stable counting scatter of tile-major, row-sorted groups by pair ID.

    Rewrites the 16-bit row field (bits 32..47) from tile-local to global row
    indices (requiring <= 65536 rows). Returns ``None`` if rows within any pair
    are not strictly increasing.
    """
    cdef Py_ssize_t group, tile, edge, dest, row, pair_id
    cdef Py_ssize_t groups = pairs.shape[0]
    cdef Py_ssize_t count = words.shape[0]
    cdef uint64_t row_mask = (<uint64_t>65535) << 32

    if (
        tile_rows <= 0
        or offsets.shape[0] != groups + 1
        or not tiles.shape[0]
        or tiles[0] != 0
        or tiles[tiles.shape[0] - 1] != groups
        or offsets[0] != 0
        or offsets[groups] != count
    ):
        raise ValueError("invalid clique group layout")

    cdef int64_t[::1] cursor = np.zeros(65536, dtype=np.int64)
    for group in range(groups):
        pair_id = pairs[group]
        if pair_id < 0 or pair_id >= 65536 or offsets[group + 1] <= offsets[group]:
            raise ValueError("invalid clique pair or group length")
        cursor[pair_id] += offsets[group + 1] - offsets[group]

    pair_ids = np.flatnonzero(cursor).astype(np.int32)
    ptr = np.empty(len(pair_ids) + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(np.asarray(cursor)[pair_ids], out=ptr[1:])
    np.asarray(cursor)[pair_ids] = ptr[:len(pair_ids)]

    result = np.empty(count, dtype=np.uint64)
    cdef uint64_t[::1] output = result
    cdef int32_t[::1] previous = np.full(65536, -1, dtype=np.int32)

    for tile in range(tiles.shape[0] - 1):
        if tiles[tile + 1] < tiles[tile] or tiles[tile + 1] > groups:
            raise ValueError("invalid clique tile offsets")
        for group in range(tiles[tile], tiles[tile + 1]):
            pair_id = pairs[group]
            dest = cursor[pair_id]
            for edge in range(offsets[group], offsets[group + 1]):
                row = tile * tile_rows + <Py_ssize_t>((words[edge] >> 32) & 65535)
                if row > 65535:
                    raise ValueError(
                        "LBG needs at most 65536 output rows (16-bit row field)"
                    )
                if row <= previous[pair_id]:
                    return None
                previous[pair_id] = <int32_t>row
                output[dest] = (words[edge] & ~row_mask) | ((<uint64_t>row) << 32)
                dest += 1
            cursor[pair_id] = dest

    return result, ptr, pair_ids


def cross_words(columns, pairs, signs):
    """Pack ``(column, pair, sign)`` arrays into 64-bit cross-edge words."""
    columns = np.asarray(columns, dtype=np.uint32)
    pairs = np.asarray(pairs, dtype=np.uint32)
    signs = np.asarray(signs, dtype=np.int32)
    out = np.empty(columns.size, dtype=np.uint64)
    cdef uint64_t[::1] view = out
    cdef size_t index

    for index in range(columns.size):
        view[index] = pack_cross(columns[index], pairs[index], signs[index])

    return out


cdef const OperatorTables* tables_of(FulqrumSpMV spmv) except NULL:
    spmv._prepare_gpu_tables()
    return &spmv.tables


cdef PairCounts pairs_of(FulqrumSpMV spmv):
    cdef const SectorLayout* layout = &tables_of(spmv).layout()
    cdef PairCounts pairs
    cdef size_t sector
    cdef size_t orbitals

    for sector in range(2):
        orbitals = layout.num_orbitals[sector]
        pairs[sector] = orbitals * (orbitals - 1) // 2 if orbitals > 1 else 0

    return pairs


def tile_input_error(
    FulqrumSpMV spmv,
    int num_alpha_qubits,
    alpha_strings,
    beta_strings,
):
    """Return a human-readable incompatibility reason, or ``None`` if valid."""
    cdef const OperatorTables* tables = tables_of(spmv)
    cdef unique_ptr[HalfKeyView] owned_store = unique_ptr[HalfKeyView](
        new HalfKeyView(spmv.subspace.subspace)
    )
    cdef HalfKeyView* store = owned_store.get()
    cdef const SectorLayout* layout
    cdef PairCounts pairs
    cdef vector[uint8_t] sector_of
    cdef int sector
    cdef size_t index
    cdef size_t word
    cdef size_t words
    cdef size_t count
    cdef const size_t* key

    if spmv.is_real != 1:
        return "the operator has complex values"
    if tables.num_groups() == 0:
        return "the operator has no CPU operator tables"
    if not store.is_tensor_product():
        return "the subspace is not a half-string (tensor-product) subspace"
    if store.split_bit() != num_alpha_qubits:
        return (
            f"the subspace splits at qubit {store.split_bit()}, "
            f"not at {num_alpha_qubits}"
        )

    layout = &tables.layout()
    sector_of = layout.sector_of
    if not layout.valid or sector_of != tile_block_sectors(
        store.width(), store.split_bit()
    ):
        return "the operator tables do not use the block layout of the subspace"
    if tables.count(GroupTier.generic) != 0:
        return f"{tables.count(GroupTier.generic)} groups are in the generic tier"

    pairs = pairs_of(spmv)
    for sector in range(2):
        if 2 * pairs[sector] > MAX_DIRECTED_PAIRS:
            return (
                f"sector {sector} has more than "
                f"{MAX_DIRECTED_PAIRS // 2} orbital pairs"
            )
        if not 1 <= store.half_words(sector) <= MAX_TILE_WORDS:
            return f"sector {sector} is wider than {64 * MAX_TILE_WORDS} qubits"

    cdef const uint64_t[::1] str_view
    cdef bool mismatch

    for sector, strings in enumerate((alpha_strings, beta_strings)):
        strings = np.ascontiguousarray(strings, dtype=np.uint64)
        words = store.half_words(sector)
        count = strings.size // words

        if store.num_half_keys(sector) != count or (
            words > 1 and strings.shape != (count, words)
        ):
            return (
                f"sector {sector} has {store.num_half_keys(sector)} "
                f"strings in the subspace, not {count}"
            )

        str_view = strings.reshape(-1)
        mismatch = False

        for index in range(count):
            key = store.half_key(sector, index)
            for word in range(words):
                if str_view[index * words + word] != <uint64_t>key[word]:
                    mismatch = True
                    break
            if mismatch:
                break

        if mismatch:
            return (
                f"the sector {sector} strings of the subspace differ "
                "from the GPU strings"
            )

    return None


cdef void validate_tile(FulqrumSpMV spmv, HalfKeyView* store, int sector) except *:
    cdef PairCounts pairs
    cdef size_t words

    if sector not in (0, 1):
        raise ValueError("sector must be 0 or 1")
    if not store.is_tensor_product() or spmv.is_real != 1:
        raise ValueError("GPU tile tables require a real half-string operator")
    if (
        tables_of(spmv).count(GroupTier.generic) != 0
        or not tables_of(spmv).layout().valid
    ):
        raise ValueError(
            "GPU tile tables require supported groups and a valid block layout"
        )

    pairs = pairs_of(spmv)
    for half in range(2):
        words = store.half_words(half)
        if not 1 <= words <= MAX_TILE_WORDS or 2 * pairs[half] > MAX_DIRECTED_PAIRS:
            raise ValueError("GPU tile sector exceeds the packed format limits")
        if store.num_half_keys(half) >= 0x100000000:
            raise ValueError("GPU tile columns must fit in uint32")


def sector_tiles(
    FulqrumSpMV spmv,
    int sector,
    size_t bra_begin,
    size_t bra_end,
    block_bounds,
    int threads=0,
):
    """Build single/double connection tiles for ``[bra_begin, bra_end)`` across blocks."""
    cdef unique_ptr[HalfKeyView] owned_store = unique_ptr[HalfKeyView](
        new HalfKeyView(spmv.subspace.subspace)
    )
    cdef HalfKeyView* store = owned_store.get()
    validate_tile(spmv, store, sector)
    cdef PairCounts pairs = pairs_of(spmv)
    cdef TileSectorGroupIndex groups = tile_index_groups(tables_of(spmv)[0], pairs)

    if bra_begin > bra_end or bra_end > store.num_half_keys(sector):
        raise ValueError("Invalid bra string range")
    if len(block_bounds) < 2 or any(
        int(bound) != bound or bound < 0 for bound in block_bounds
    ):
        raise ValueError("Block boundaries must be nonnegative integer indices")
    if (
        any(left > right for left, right in zip(block_bounds[:-1], block_bounds[1:]))
        or block_bounds[-1] > store.num_half_keys(sector)
    ):
        raise ValueError("Block boundaries must be sorted and inside the sector")

    cdef vector[size_t] bounds = [int(bound) for bound in block_bounds]
    cdef vector[TileConnections[double]] tiles
    cdef int previous = openmp.omp_get_max_threads()
    if threads > 0:
        openmp.omp_set_num_threads(threads)
    try:
        tiles = build_tile_connections[double](
            tables_of(spmv)[0],
            deref(store),
            groups,
            sector,
            pairs,
            bra_begin,
            bra_end,
            bounds,
        )
    finally:
        openmp.omp_set_num_threads(previous)

    return [_tile_arrays(tiles[block]) for block in range(tiles.size())]


def edge_values(
    FulqrumSpMV spmv,
    int sector,
    size_t bra_begin,
    single_offsets,
    single_positions,
    double_offsets,
    double_positions,
    int threads=0,
):
    """Evaluate single/double edge values and signs for precomputed flip positions."""
    cdef unique_ptr[HalfKeyView] owned_store = unique_ptr[HalfKeyView](
        new HalfKeyView(spmv.subspace.subspace)
    )
    cdef HalfKeyView* store = owned_store.get()
    validate_tile(spmv, store, sector)
    cdef PairCounts pairs = pairs_of(spmv)
    cdef TileSectorGroupIndex groups = tile_index_groups(tables_of(spmv)[0], pairs)

    cdef int64_t[::1] offsets2 = np.ascontiguousarray(single_offsets, dtype=np.int64)
    cdef int64_t[::1] offsets4 = np.ascontiguousarray(double_offsets, dtype=np.int64)
    cdef size_t num_bra = offsets2.shape[0] - 1
    if offsets4.shape[0] != offsets2.shape[0] or offsets2[0] != 0 or offsets4[0] != 0:
        raise ValueError(
            "The single and double offsets must describe the same bra strings"
        )

    cdef size_t num_singles = offsets2[num_bra]
    cdef size_t num_doubles = offsets4[num_bra]
    positions2 = np.ascontiguousarray(single_positions, dtype=np.uint8)
    positions4 = np.ascontiguousarray(double_positions, dtype=np.uint8)
    if positions2.shape != (num_singles, 2) or positions4.shape != (num_doubles, 4):
        raise ValueError("The flip positions do not match the offsets")

    # Pad by one sentinel element so &view[0] stays valid when num_singles/doubles == 0.
    cdef uint8_t[::1] flips2 = np.ascontiguousarray(
        np.append(positions2.reshape(-1), np.uint8(0))
    )
    cdef uint8_t[::1] flips4 = np.ascontiguousarray(
        np.append(positions4.reshape(-1), np.uint8(0))
    )
    single_values = np.zeros(num_singles + 1, dtype=np.float64)
    own_signs = np.zeros(num_singles + 1, dtype=np.int8)
    jw_signs = np.zeros(num_singles + 1, dtype=np.int8)
    double_values = np.zeros(num_doubles + 1, dtype=np.float64)
    cdef double[::1] values2 = single_values
    cdef int8_t[::1] own = own_signs
    cdef int8_t[::1] jw = jw_signs
    cdef double[::1] values4 = double_values

    cdef int previous = openmp.omp_get_max_threads()
    if threads > 0:
        openmp.omp_set_num_threads(threads)
    try:
        tile_edge_values(
            tables_of(spmv)[0],
            deref(store),
            groups,
            sector,
            pairs,
            bra_begin,
            num_bra,
            &offsets2[0],
            &flips2[0],
            &offsets4[0],
            &flips4[0],
            &values2[0],
            &own[0],
            &jw[0],
            &values4[0],
        )
    finally:
        openmp.omp_set_num_threads(previous)

    return dict(
        single_values=single_values[:num_singles],
        own_signs=own_signs[:num_singles],
        jw_signs=jw_signs[:num_singles],
        double_values=double_values[:num_doubles],
    )


def cross_table(
    FulqrumSpMV spmv,
    int sector,
    size_t other_begin,
    size_t other_end,
    int threads=0,
):
    """Build the ``(other_end - other_begin, 2 * pairs[sector])`` cross table."""
    cdef unique_ptr[HalfKeyView] owned_store = unique_ptr[HalfKeyView](
        new HalfKeyView(spmv.subspace.subspace)
    )
    cdef HalfKeyView* store = owned_store.get()
    validate_tile(spmv, store, sector)
    cdef PairCounts pairs = pairs_of(spmv)
    cdef TileSectorGroupIndex groups = tile_index_groups(tables_of(spmv)[0], pairs)

    if other_begin > other_end or other_end > store.num_half_keys(1 - sector):
        raise ValueError("Invalid other-sector string range")

    cdef vector[double] table
    cdef int previous = openmp.omp_get_max_threads()
    if threads > 0:
        openmp.omp_set_num_threads(threads)
    try:
        table = build_tile_cross_table[double](
            tables_of(spmv)[0],
            deref(store),
            groups,
            sector,
            pairs,
            other_begin,
            other_end,
        )
    finally:
        openmp.omp_set_num_threads(previous)

    return np.asarray(_doubles(table)).reshape(
        other_end - other_begin, 2 * pairs[sector]
    )


def cross_sector_table(FulqrumSpMV spmv):
    """Build the ``(2 * pairs[1], 4 * pairs[0])`` cross-sector interaction table."""
    cdef PairCounts pairs = pairs_of(spmv)
    cdef vector[double] table = tile_cross_sector_table[double](
        tables_of(spmv)[0], pairs
    )
    return np.asarray(_doubles(table)).reshape(2 * pairs[1], 4 * pairs[0])


def fast_aabb_coefficients(FulqrumSpMV spmv, size_t num_alpha, size_t num_beta):
    """Extract flat alpha-beta two-body pair coefficients."""
    cdef size_t alpha_pairs = 0
    cdef size_t beta_pairs = 0

    if num_alpha > 1:
        alpha_pairs = num_alpha * (num_alpha - 1) // 2
    if num_beta > 1:
        beta_pairs = num_beta * (num_beta - 1) // 2

    out = np.empty(beta_pairs * alpha_pairs, dtype=np.float64)
    if beta_pairs == 0 or alpha_pairs == 0:
        return out

    cdef double[::1] view = out
    build_aabb_coefficients_into(tables_of(spmv)[0], num_alpha, num_beta, &view[0])
    return out


cdef class TileTableSession:
    """Reusable session caching operator tables, half-key view, and group index."""

    cdef FulqrumSpMV spmv
    cdef const OperatorTables* tables
    cdef unique_ptr[HalfKeyView] owned_store
    cdef HalfKeyView* store
    cdef PairCounts pairs
    cdef TileSectorGroupIndex groups

    def __cinit__(self, FulqrumSpMV spmv):
        self.spmv = spmv
        self.tables = tables_of(spmv)
        self.owned_store = unique_ptr[HalfKeyView](
            new HalfKeyView(spmv.subspace.subspace)
        )
        self.store = self.owned_store.get()
        validate_tile(spmv, self.store, 0)
        self.pairs = pairs_of(spmv)
        self.groups = tile_index_groups(self.tables[0], self.pairs)

    def pair_table(
        self,
        int sector,
        size_t other_begin,
        size_t other_end,
        size_t orbitals,
        double tolerance,
        bool transpose=False,
        int threads=0,
    ):
        """Build the same-sector pair table and validate excitation symmetry."""
        if sector not in (0, 1):
            raise ValueError("sector must be 0 or 1")

        if other_begin > other_end or other_end > self.store.num_half_keys(1 - sector):
            raise ValueError("Invalid other-sector string range")

        cdef size_t n_rows = other_end - other_begin
        cdef size_t n_pairs = self.pairs[sector]

        if transpose:
            shape = (n_pairs, n_rows)
        else:
            shape = (n_rows, n_pairs)

        if n_rows == 0 or n_pairs == 0:
            return np.zeros(shape, dtype=np.float64)

        out = np.empty(shape, dtype=np.float64)
        cdef double[::1] flat = out.reshape(-1)
        cdef double largest = 0.0
        cdef double asymmetry = 0.0
        cdef int previous = openmp.omp_get_max_threads()

        if threads > 0:
            openmp.omp_set_num_threads(threads)

        try:
            with nogil:
                build_tile_pair_table_into(
                    self.tables[0],
                    deref(self.store),
                    self.groups,
                    sector,
                    self.pairs,
                    other_begin,
                    other_end,
                    orbitals,
                    transpose,
                    &flat[0],
                    &largest,
                    &asymmetry,
                )
        finally:
            openmp.omp_set_num_threads(previous)

        if asymmetry > tolerance * max(largest, 1.0):
            raise ValueError(
                "a same-sector cross factor depends on the excitation direction"
            )

        return out

    def linear_pair_table_weights(
        self,
        int sector,
        size_t orbitals,
        size_t other_orbitals,
    ):
        """Extract affine pair-table weights ``(c0_0, w_0, c0_1, w_1)`` or ``None``."""
        if sector not in (0, 1):
            raise ValueError("sector must be 0 or 1")

        cdef size_t n_pairs = self.pairs[sector]
        c0_0 = np.zeros(n_pairs, dtype=np.float64)
        c0_1 = np.zeros(n_pairs, dtype=np.float64)
        w_0 = np.zeros((other_orbitals, n_pairs), dtype=np.float64)
        w_1 = np.zeros((other_orbitals, n_pairs), dtype=np.float64)

        if n_pairs == 0:
            return c0_0, w_0, c0_1, w_1

        cdef double[::1] c0_0_v = c0_0
        cdef double[::1] c0_1_v = c0_1
        cdef double* w0_ptr = <double*>0
        cdef double* w1_ptr = <double*>0
        cdef double[::1] w0_flat
        cdef double[::1] w1_flat

        if other_orbitals > 0:
            w0_flat = w_0.reshape(-1)
            w1_flat = w_1.reshape(-1)
            w0_ptr = &w0_flat[0]
            w1_ptr = &w1_flat[0]

        cdef bool ok

        with nogil:
            ok = extract_linear_pair_table(
                self.tables[0],
                deref(self.store),
                self.groups,
                sector,
                self.pairs,
                orbitals,
                other_orbitals,
                &c0_0_v[0],
                w0_ptr,
                &c0_1_v[0],
                w1_ptr,
            )

        if not ok:
            return None

        return c0_0, w_0, c0_1, w_1

    def edge_values_split(
        self,
        int sector,
        size_t bra_begin,
        single_offsets,
        s_p0,
        s_p1,
        double_offsets,
        d_p0,
        d_p1,
        d_p2,
        d_p3,
        int threads=0,
    ):
        """Evaluate single/double edge values and signs from split flip-position arrays."""
        if sector not in (0, 1):
            raise ValueError("sector must be 0 or 1")

        cdef int64_t[::1] offsets2 = np.ascontiguousarray(
            single_offsets, dtype=np.int64
        )
        cdef int64_t[::1] offsets4 = np.ascontiguousarray(
            double_offsets, dtype=np.int64
        )
        cdef size_t num_bra = offsets2.shape[0] - 1

        if (
            offsets4.shape[0] != offsets2.shape[0]
            or offsets2[0] != 0
            or offsets4[0] != 0
        ):
            raise ValueError(
                "The single and double offsets must describe the same bra strings"
            )

        cdef size_t num_singles = offsets2[num_bra]
        cdef size_t num_doubles = offsets4[num_bra]
        cdef uint8_t[::1] sp0_v = np.ascontiguousarray(s_p0, dtype=np.uint8)
        cdef uint8_t[::1] sp1_v = np.ascontiguousarray(s_p1, dtype=np.uint8)
        cdef uint8_t[::1] dp0_v = np.ascontiguousarray(d_p0, dtype=np.uint8)
        cdef uint8_t[::1] dp1_v = np.ascontiguousarray(d_p1, dtype=np.uint8)
        cdef uint8_t[::1] dp2_v = np.ascontiguousarray(d_p2, dtype=np.uint8)
        cdef uint8_t[::1] dp3_v = np.ascontiguousarray(d_p3, dtype=np.uint8)

        if sp0_v.shape[0] < num_singles or sp1_v.shape[0] < num_singles:
            raise ValueError("Single flip positions shorter than offsets")

        if (
            dp0_v.shape[0] < num_doubles
            or dp1_v.shape[0] < num_doubles
            or dp2_v.shape[0] < num_doubles
            or dp3_v.shape[0] < num_doubles
        ):
            raise ValueError("Double flip positions shorter than offsets")

        single_values = np.empty(num_singles, dtype=np.float64)
        own_signs = np.empty(num_singles, dtype=np.int8)
        jw_signs = np.empty(num_singles, dtype=np.int8)
        double_values = np.empty(num_doubles, dtype=np.float64)
        cdef double* v2_ptr = <double*>0
        cdef int8_t* own_ptr = <int8_t*>0
        cdef int8_t* jw_ptr = <int8_t*>0
        cdef double* v4_ptr = <double*>0
        cdef const uint8_t* sp0_ptr = <const uint8_t*>0
        cdef const uint8_t* sp1_ptr = <const uint8_t*>0
        cdef const uint8_t* dp0_ptr = <const uint8_t*>0
        cdef const uint8_t* dp1_ptr = <const uint8_t*>0
        cdef const uint8_t* dp2_ptr = <const uint8_t*>0
        cdef const uint8_t* dp3_ptr = <const uint8_t*>0
        cdef double[::1] v2_mv
        cdef int8_t[::1] own_mv
        cdef int8_t[::1] jw_mv
        cdef double[::1] v4_mv

        if num_singles > 0:
            v2_mv = single_values
            own_mv = own_signs
            jw_mv = jw_signs
            v2_ptr = &v2_mv[0]
            own_ptr = &own_mv[0]
            jw_ptr = &jw_mv[0]
            sp0_ptr = &sp0_v[0]
            sp1_ptr = &sp1_v[0]

        if num_doubles > 0:
            v4_mv = double_values
            v4_ptr = &v4_mv[0]
            dp0_ptr = &dp0_v[0]
            dp1_ptr = &dp1_v[0]
            dp2_ptr = &dp2_v[0]
            dp3_ptr = &dp3_v[0]

        cdef int previous = openmp.omp_get_max_threads()

        if threads > 0:
            openmp.omp_set_num_threads(threads)

        try:
            with nogil:
                tile_edge_values_split(
                    self.tables[0],
                    deref(self.store),
                    self.groups,
                    sector,
                    self.pairs,
                    bra_begin,
                    num_bra,
                    &offsets2[0],
                    sp0_ptr,
                    sp1_ptr,
                    &offsets4[0],
                    dp0_ptr,
                    dp1_ptr,
                    dp2_ptr,
                    dp3_ptr,
                    v2_ptr,
                    own_ptr,
                    jw_ptr,
                    v4_ptr,
                )
        finally:
            openmp.omp_set_num_threads(previous)

        return dict(
            single_values=single_values,
            own_signs=own_signs,
            jw_signs=jw_signs,
            double_values=double_values,
        )


def sector_pairs(FulqrumSpMV spmv):
    """Return ``(alpha_pairs, beta_pairs)`` undirected orbital pair counts."""
    cdef PairCounts pairs = pairs_of(spmv)
    return int(pairs[0]), int(pairs[1])


cdef dict _tile_arrays(TileConnections[double]& tile):
    """Unpack a C++ ``TileConnections`` struct into NumPy arrays."""
    packed_entries = np.asarray(_u64(tile.single_packed_entries))
    return dict(
        single_offsets=np.asarray(_u64(tile.single_offsets)),
        columns=(packed_entries & np.uint64(0xFFFFFFFF)).astype(np.uint32),
        directed_pairs=(
            (packed_entries >> np.uint64(32)) & np.uint64(0xFFFF)
        ).astype(np.uint16),
        own_signs=(
            (packed_entries >> np.uint64(48)) & np.uint64(0xFF)
        ).astype(np.uint8).view(np.int8),
        jw_signs=(
            (packed_entries >> np.uint64(56)) & np.uint64(0xFF)
        ).astype(np.uint8).view(np.int8),
        single_values=np.asarray(_doubles(tile.single_values)),
        double_offsets=np.asarray(_u64(tile.double_offsets)),
        double_columns=np.asarray(_u32(tile.double_columns)),
        double_values=np.asarray(_doubles(tile.double_values)),
    )


cdef object _u64(vector[uint64_t]& values):
    cdef size_t n = values.size()
    out = np.empty(n, dtype=np.uint64)
    cdef uint64_t[::1] view = out
    if n > 0:
        memcpy(&view[0], values.data(), n * sizeof(uint64_t))
    return out


cdef object _u32(vector[uint32_t]& values):
    cdef size_t n = values.size()
    out = np.empty(n, dtype=np.uint32)
    cdef uint32_t[::1] view = out
    if n > 0:
        memcpy(&view[0], values.data(), n * sizeof(uint32_t))
    return out


cdef object _doubles(vector[double]& values):
    cdef size_t n = values.size()
    out = np.empty(n, dtype=np.float64)
    cdef double[::1] view = out
    if n > 0:
        memcpy(&view[0], values.data(), n * sizeof(double))
    return out
