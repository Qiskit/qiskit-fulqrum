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


from libc.stdint cimport (
    int8_t,
    int32_t,
    int64_t,
    uint8_t,
    uint32_t,
    uint64_t,
    uintptr_t,
)
from libc.string cimport memset

from ..cuda_runtime import check_cuda_runtime

check_cuda_runtime()


cdef extern from "../kernels/double_class_build.hpp":
    cdef struct FqClassCounts:
        int rows
        int columns
        int tiles
        int classes
        int64_t doubles
        int64_t edges

    cdef struct FqClassPlan:
        const int64_t* offsets
        const int* columns
        const double* values
        const uint64_t* bra
        const uint64_t* src
        int rows
        int cols
        int edges
        int words
        int threshold
        uint64_t* membership
        double screen
        int active
        int infinite
        FqClassCounts* layout
        FqClassCounts total
        void* scratch
        size_t scratch_bytes
        size_t order_bytes
        size_t layout_bytes

    cdef struct FqClassOutput:
        double* blocks
        int64_t* block_offsets
        int* tiles
        int* rows
        int* columns
        int64_t* residual_ptr
        int* residual_columns
        double* residual_values
        unsigned char* in_class

    int fq_class_workspace(FqClassPlan*, void*) nogil
    int fq_class_order(FqClassPlan*, void*, uint64_t*, uint64_t*, void*) nogil
    int fq_class_layout(FqClassPlan*, void*) nogil
    int fq_class_emit(const FqClassPlan*, const FqClassOutput*, bint, void*) nogil


cdef void _check_hbm_available(
    object cupy,
    size_t required_bytes,
    bint release_default_pool,
) except *:
    """Pre-check device HBM against free CUDA memory plus CuPy's default pool.

    When ``release_default_pool`` is True and raw CUDA free memory alone is
    insufficient, cached blocks in CuPy's default pool are returned to CUDA so
    that allocations from an isolated ``MemoryPool`` can succeed.
    """
    free_bytes, total_bytes = cupy.cuda.runtime.memGetInfo()
    default_pool = cupy.get_default_memory_pool()
    avail_bytes = int(free_bytes) + int(default_pool.free_bytes())
    if required_bytes > avail_bytes:
        raise cupy.cuda.memory.OutOfMemoryError(int(required_bytes), int(total_bytes))
    if release_default_pool and required_bytes > int(free_bytes):
        default_pool.free_all_blocks()


def build_double_classes(
    offsets,
    columns,
    values,
    bra,
    src,
    int threshold,
    double screen,
    bint unique_edges,
):
    """Build the class and residual payloads with isolated transient workspace."""
    import cupy
    from .doubles_classes import DoubleClassTables

    cdef FqClassPlan plan
    cdef FqClassOutput output
    current_stream = cupy.cuda.get_current_stream()
    cdef void* stream = <void*><uintptr_t>current_stream.ptr
    cdef int status
    cdef uintptr_t storage_ptr, key_ptr, alternate_ptr
    cdef int64_t n_rows, n_cols, n_edges, total, residual_64
    cdef int residual
    cdef size_t phase1_bytes, phase1_margin, phase3_bytes

    memset(&plan, 0, sizeof(plan))

    for array, dtype in (
        (offsets, cupy.int64),
        (columns, cupy.int32),
        (values, cupy.float64),
        (bra, cupy.uint64),
        (src, cupy.uint64),
    ):
        if (
            not isinstance(array, cupy.ndarray)
            or array.dtype != dtype
            or not array.flags.c_contiguous
        ):
            raise ValueError(
                "expected contiguous device class inputs with native dtypes"
            )

    if (
        offsets.ndim != 1
        or columns.ndim != 1
        or values.ndim != 1
        or bra.ndim not in (1, 2)
        or bra.shape[1:] != src.shape[1:]
        or len(offsets) != len(bra) + 1
    ):
        raise ValueError("invalid double class array shapes")

    n_rows = len(bra)
    n_cols = len(src)
    n_edges = int(offsets[n_rows:].get()[0])
    if (
        n_rows < 0
        or n_rows > 2147483391
        or n_cols < 0
        or n_cols > 2147483391
        or n_edges < 0
        or n_edges > 2147483391
    ):
        raise OverflowError("double class dimensions exceed native int32 limit")

    plan.rows = <int>n_rows
    plan.cols = <int>n_cols
    plan.words = 1 if bra.ndim == 1 else bra.shape[1]
    plan.edges = <int>n_edges
    if plan.edges > min(columns.size, values.size) or (not plan.rows and plan.edges):
        raise ValueError("double class offsets exceed the edge payload")

    plan.offsets = <const int64_t*><uintptr_t>offsets.data.ptr
    plan.columns = <const int*><uintptr_t>columns.data.ptr
    plan.values = <const double*><uintptr_t>values.data.ptr
    plan.bra = <const uint64_t*><uintptr_t>bra.data.ptr
    plan.src = <const uint64_t*><uintptr_t>src.data.ptr
    plan.threshold = threshold
    plan.screen = screen

    # Query transient workspace requirements before allocating from scratch_pool.
    status = fq_class_workspace(&plan, stream)
    if status:
        raise _launch_error("double class workspace", status)

    phase1_bytes = plan.order_bytes + (<size_t>plan.edges) * 16 + plan.scratch_bytes
    phase1_margin = min(
        <size_t>(64 * 1024 * 1024),
        max(<size_t>(1024 * 1024), phase1_bytes // 32),
    )
    _check_hbm_available(cupy, phase1_bytes + phase1_margin, True)

    scratch_pool = cupy.cuda.MemoryPool()
    scratch = storage = keys = alternate = layout = None
    try:
        # Phase 1: classify and order edges using isolated transient buffers.
        with cupy.cuda.using_allocator(scratch_pool.malloc):
            scratch = cupy.empty(plan.scratch_bytes, dtype=cupy.uint8)
            storage = cupy.empty(plan.order_bytes, dtype=cupy.uint8)
            keys = cupy.empty(plan.edges, dtype=cupy.uint64)
            alternate = cupy.empty(plan.edges, dtype=cupy.uint64)

        plan.scratch = <void*><uintptr_t>scratch.data.ptr
        storage_ptr = storage.data.ptr
        key_ptr = keys.data.ptr
        alternate_ptr = alternate.data.ptr
        with nogil:
            status = fq_class_order(
                &plan,
                <void*>storage_ptr,
                <uint64_t*>key_ptr,
                <uint64_t*>alternate_ptr,
                stream,
            )
        if status:
            raise _launch_error("double class ordering", status)

        # Release whichever key buffer was not selected as plan.membership.
        if plan.membership != <uint64_t*>key_ptr:
            keys = None
        if plan.membership != <uint64_t*>alternate_ptr:
            alternate = None

        # Phase 2: compute tile layout and total output sizes.
        _check_hbm_available(cupy, plan.layout_bytes, True)
        with cupy.cuda.using_allocator(scratch_pool.malloc):
            layout = cupy.empty(plan.layout_bytes, dtype=cupy.uint8)

        plan.layout = <FqClassCounts*><uintptr_t>layout.data.ptr
        with nogil:
            status = fq_class_layout(&plan, stream)
        if status:
            raise _launch_error("double class layout", status)

        total = plan.total.doubles
        residual_64 = <int64_t>plan.active + <int64_t>plan.infinite - plan.total.edges
        if (
            total < 0
            or total >= (1LL << 60)
            or residual_64 < 0
            or residual_64 > 2147483391
        ):
            raise OverflowError("class tables exceed the kernel index range")
        residual = <int>residual_64

        # Phase 3: allocate permanent class/residual tables in default pool and emit.
        phase3_bytes = (
            <size_t>(total if total > 2 else 2) * 8
            + <size_t>plan.total.tiles * 24
            + <size_t>plan.total.rows * 4
            + <size_t>plan.total.columns * 4
            + (<size_t>plan.rows + 1) * 8
            + <size_t>residual * 12
            + <size_t>plan.edges
        )
        _check_hbm_available(cupy, phase3_bytes, False)

        blocks = cupy.empty(max(total, 2), dtype=cupy.float64)
        block_offsets = cupy.empty(plan.total.tiles, dtype=cupy.int64)
        tile_info = cupy.empty((plan.total.tiles, 4), dtype=cupy.int32)
        row_members = cupy.empty(plan.total.rows, dtype=cupy.int32)
        col_members = cupy.empty(plan.total.columns, dtype=cupy.int32)
        residual_offsets = cupy.empty(plan.rows + 1, dtype=cupy.int64)
        residual_columns = cupy.empty(residual, dtype=cupy.int32)
        residual_values = cupy.empty(residual, dtype=cupy.float64)
        in_class = cupy.empty(plan.edges, dtype=cupy.bool_)

        output.blocks = <double*><uintptr_t>blocks.data.ptr
        output.block_offsets = <int64_t*><uintptr_t>block_offsets.data.ptr
        output.tiles = <int*><uintptr_t>tile_info.data.ptr
        output.rows = <int*><uintptr_t>row_members.data.ptr
        output.columns = <int*><uintptr_t>col_members.data.ptr
        output.residual_ptr = <int64_t*><uintptr_t>residual_offsets.data.ptr
        output.residual_columns = <int*><uintptr_t>residual_columns.data.ptr
        output.residual_values = <double*><uintptr_t>residual_values.data.ptr
        output.in_class = <unsigned char*><uintptr_t>in_class.data.ptr

        status = fq_class_emit(&plan, &output, unique_edges, stream)
        if status:
            raise _launch_error("double class packing", status)
    finally:
        # Synchronize the stream before freeing scratch_pool so no in-flight
        # kernel accesses reclaimed workspace blocks.
        if (
            scratch is not None
            or storage is not None
            or keys is not None
            or alternate is not None
            or layout is not None
        ):
            try:
                current_stream.synchronize()
            finally:
                scratch = storage = keys = alternate = layout = None
                scratch_pool.free_all_blocks()
        else:
            scratch_pool.free_all_blocks()

    return DoubleClassTables(
        blocks,
        block_offsets,
        tile_info,
        row_members,
        col_members,
        residual_offsets,
        residual_columns,
        residual_values,
        dict(
            classes=plan.total.classes,
            tiles=plan.total.tiles,
            class_edges=plan.total.edges,
            residual_edges=residual,
            block_mib=total * 8 / 2**20,
            fill=plan.total.edges / max(total, 1),
        ),
        in_class,
    )


cdef extern from "../kernels/formats/params.hpp":
    cdef struct FqTileGeometry:
        int32_t bra_a0
        int32_t n_a_bra
        int32_t bra_b0
        int32_t n_b_bra
        int32_t src_a0
        int32_t n_a_src
        int32_t src_b0
        int32_t n_b_src
        int32_t a_start
        int32_t a_stop
        int32_t b_start
        int32_t b_stop
        int32_t n_alpha_src_compact
        int32_t threads_per_block

    cdef struct FqVectors:
        const double* src_in
        double* out_local
        const int32_t* alpha_src_slot
        const int32_t* beta_src_slot

    cdef struct FqDiagonalTables:
        const double* diag_local
        const double* diag_alpha
        const double* diag_beta
        const double* diag_Mb
        const uint64_t* alpha_strings
        int32_t num_alpha
        int32_t reserved

    cdef struct FqAlphaSinglePairTables:
        const int64_t* sell_offsets
        const int32_t* sell_lengths
        const uint64_t* sell_words
        const double* c0_sell
        const double* pair_table
        int32_t num_pairs
        int32_t rows_per_thread
        int32_t hoist_loads
        int32_t reserved

    cdef struct FqAlphaSingleDeltaTables:
        const int64_t* row_offsets
        const int32_t* columns
        const double* c0
        const double* delta
        const uint64_t* beta_strings
        int32_t num_beta
        int32_t rows_per_thread

    cdef struct FqBetaSinglePairTables:
        const int64_t* row_offsets
        const int32_t* columns
        const double* c0
        const uint32_t* signed_pairs
        const double* pair_table
        int32_t table_columns
        int32_t alphas_per_thread
        int32_t block_group
        int32_t hoist_loads

    cdef struct FqBetaSingleDeltaTables:
        const int64_t* row_offsets
        const int32_t* columns
        const double* c0
        const double* delta
        const uint64_t* alpha_strings
        int32_t num_alpha
        int32_t alphas_per_thread

    cdef struct FqAlphaDoubleTables:
        const int64_t* sell_offsets
        const int32_t* sell_lengths
        const int32_t* sell_columns
        const double* values
        int32_t rows_per_thread
        int32_t min_blocks
        int32_t identity_slot
        int32_t block_group

    cdef struct FqBetaDoubleTables:
        const int64_t* row_offsets
        const int32_t* columns
        const double* values
        int32_t alphas_per_thread
        int32_t block_group

    cdef struct FqBetaDoubleClassTables:
        const double* blocks
        const int64_t* block_offsets
        const int32_t* tile_info
        const int32_t* row_members
        const int32_t* col_members
        int32_t* nonfinite
        int32_t num_tiles
        int32_t alpha_group

    cdef struct FqAlphaDoubleClassTables:
        FqBetaDoubleClassTables classes
        double* xt
        double* yt
        int32_t slab
        int32_t n_alpha_src
        FqBetaDoubleTables leftover
        const int32_t* slab_identity

    cdef struct FqCrossSellTables:
        const int64_t* beta_row_offsets
        const int32_t* beta_columns
        const uint8_t* beta_low
        const uint8_t* beta_high
        const uint64_t* beta_strings
        const double* coefficients
        const int64_t* sell_offsets
        const int32_t* sell_lengths
        const uint64_t* sell_words
        int32_t num_alpha
        int32_t num_beta

    cdef struct FqCrossDirectTables:
        const int64_t* sell_offsets
        const int32_t* sell_lengths
        const uint64_t* sell_words
        const uint64_t* beta_words
        const int32_t* tasks
        const double* coefficients
        int32_t num_pairs
        int32_t num_tasks
        const int32_t* order
        int32_t num_rows
        int32_t gated

    cdef struct FqCrossCliqueTables:
        const uint64_t* edge_words
        const int32_t* group_offsets
        const int32_t* group_pairs
        const int32_t* tile_group_offsets
        const int32_t* parent_offsets
        const uint64_t* members
        const int32_t* parent_ids
        const double* coefficients
        int32_t num_parents
        int32_t num_tiles
        int32_t tile_rows
        int32_t orbitals
        int32_t bucket
        int32_t edges_per_batch
        int32_t transposed
        int32_t parent_group
        int32_t mma
        int32_t distinct_rows
        double* panel
        int32_t* nonfinite
        int32_t panel_columns
        int32_t reserved

    cdef struct FqCrossLbgTables:
        const uint64_t* edge_words
        const int32_t* segment_begin
        const int32_t* segment_end
        const int32_t* segment_pair
        double* out_panel
        const int32_t* nonfinite
        int32_t num_segments
        int32_t out_stride

    cdef struct FqCrossRslTables:
        const int32_t* block_first
        const int32_t* block_count
        const uint64_t* members
        double* panel
        const int32_t* tasks
        const uint64_t* beta_words
        const double* coefficients
        const double* coef_table
        const int32_t* nonfinite
        int32_t num_blocks
        int32_t rows_per_job
        int32_t panel_rows
        int32_t num_pairs
        int32_t orbitals
        int32_t members_per_clique

    cdef struct FqTermTables:
        const double* term_header
        const uint64_t* term_inds_vals
        const uint8_t* term_proj_inds
        const uint8_t* term_proj_bits
        const uint32_t* ladder_offsets
        const int8_t* oper_elems
        const uint32_t* pair_keys
        const uint32_t* pair_values
        const uint32_t* pair_empty
        const uint64_t* quad_keys
        const uint32_t* quad_values
        const uint64_t* quad_empty
        const uint64_t* alpha_strings
        const uint64_t* beta_strings
        uint64_t quad_mask
        uint32_t pair_mask
        uint32_t ladder_offset
        int32_t term_inds_stride
        int32_t term_proj_stride
        int32_t num_alpha
        int32_t num_beta

    cdef struct FqSinglesBuildTables:
        const int64_t* row_offsets
        const int32_t* columns
        const uint8_t* low
        const uint8_t* high
        const int32_t* alpha_slot
        const int32_t* beta_slot
        double* c0
        double* delta
        int32_t* error

    cdef struct FqDoublesBuildTables:
        const int64_t* row_offsets
        const int32_t* row_lengths
        const int32_t* columns
        const uint8_t* p0
        const uint8_t* p1
        const uint8_t* p2
        const uint8_t* p3
        const int32_t* alpha_slot
        const int32_t* beta_slot
        double* values


cdef extern from "../kernels/formats/params.hpp":
    cdef enum FqParamStruct:
        kFqTileGeometry
        kFqVectors
        kFqDiagonalTables
        kFqAlphaSinglePairTables
        kFqAlphaSingleDeltaTables
        kFqBetaSinglePairTables
        kFqBetaSingleDeltaTables
        kFqAlphaDoubleTables
        kFqBetaDoubleTables
        kFqCrossSellTables
        kFqCrossDirectTables
        kFqCrossCliqueTables
        kFqTermTables
        kFqSinglesBuildTables
        kFqDoublesBuildTables
        kFqBetaDoubleClassTables
        kFqAlphaDoubleClassTables
        kFqCrossLbgTables
        kFqCrossRslTables
        kFqParamStructCount


cdef extern from "../kernels/sparse_vec_matvec.hpp":
    cdef struct FqSparseDoubles:
        const int64_t* offsets
        const int* lengths
        const int* columns
        const double* values
        FqBetaDoubleClassTables classes

    cdef struct FqSparseSource:
        FqTileGeometry tile
        FqCrossSellTables cross
        FqAlphaSinglePairTables alpha
        FqBetaSinglePairTables beta
        FqSparseDoubles aa
        FqSparseDoubles bb
        int beta_words
        double* output

    int fq_sparse_probe(
        const double* data,
        int64_t size,
        int limit,
        uint64_t* entries,
        void* stream,
    ) nogil
    int fq_sparse_column(
        const FqSparseSource* source,
        int64_t index,
        double value,
        uint64_t* scratch,
        void* stream,
    ) nogil


cdef extern from "../kernels/launch.hpp":
    int fq_unpack_sell(
        const int64_t* ptr,
        const int64_t* off,
        const int* lengths,
        const double* packed,
        double* values,
        int rows,
        const int* columns,
        const int64_t* other_ptr,
        const int* other_columns,
        const double* other_values,
        int* flags,
        void* stream,
    ) nogil
    int fq_rsl_coefficients(
        const int32_t* first,
        const int32_t* count,
        const uint64_t* members,
        const double* coefficients,
        int width,
        int orbitals,
        int pairs,
        int blocks,
        double* table,
        void* stream,
    ) nogil
    int fq_launch_diagonal_minimum(
        const FqTileGeometry* geometry,
        const FqDiagonalTables* tables,
        double* minima,
        int64_t* indices,
        int blocks,
        void* stream,
    ) nogil
    int fq_index_tile(
        const uint64_t* src,
        int columns,
        int* slots,
        unsigned int mask,
        void* stream,
    ) nogil
    int fq_mask_connections(
        const uint64_t* bra,
        int rows,
        const uint64_t* src,
        const int* slots,
        unsigned int mask,
        const uint64_t* flips,
        int count,
        int bits,
        int weight,
        int64_t* ptr,
        int32_t* output,
        void* stream,
    ) nogil
    int fq_tile_connections(
        const uint64_t* bra,
        const uint64_t* src,
        int rows,
        int columns,
        int words,
        bint singles,
        int64_t* ptr2,
        int64_t* ptr4,
        int32_t* output,
        void* stream,
    ) nogil
    int fq_launch_diagonal(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqDiagonalTables* tables,
        void* stream,
    ) nogil
    int fq_launch_diagonal_shifted_inverse(
        const FqTileGeometry* geometry,
        const FqDiagonalTables* tables,
        const double* x,
        double* y,
        long long offset,
        long long count,
        double shift,
        void* stream,
    ) nogil
    int fq_launch_alpha_singles_pair(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqAlphaSinglePairTables* tables,
        void* stream,
    ) nogil
    int fq_launch_alpha_singles_delta(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqAlphaSingleDeltaTables* tables,
        void* stream,
    ) nogil
    int fq_launch_beta_singles_pair(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqBetaSinglePairTables* tables,
        void* stream,
    ) nogil
    int fq_launch_beta_singles_delta(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqBetaSingleDeltaTables* tables,
        void* stream,
    ) nogil
    int fq_launch_alpha_doubles(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqAlphaDoubleTables* tables,
        void* stream,
    ) nogil
    int fq_launch_beta_doubles(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqBetaDoubleTables* tables,
        void* stream,
    ) nogil
    int fq_launch_beta_doubles_class(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqBetaDoubleClassTables* tables,
        void* stream,
    ) nogil
    int fq_launch_alpha_doubles_class(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqAlphaDoubleClassTables* tables,
        void* stream,
    ) nogil
    int fq_launch_cross_sell(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossSellTables* tables,
        void* stream,
    ) nogil
    int fq_launch_cross_direct(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossDirectTables* tables,
        void* stream,
    ) nogil
    int fq_prepare_cross_clique(int max_shared_bytes) nogil
    int fq_launch_build_alpha_doubles(
        const FqTileGeometry* geometry,
        const FqTermTables* terms,
        const FqDoublesBuildTables* tables,
        void* stream,
    ) nogil
    int fq_launch_build_beta_doubles(
        const FqTileGeometry* geometry,
        const FqTermTables* terms,
        const FqDoublesBuildTables* tables,
        void* stream,
    ) nogil
    int fq_launch_build_alpha_singles(
        const FqTileGeometry* geometry,
        const FqTermTables* terms,
        const FqSinglesBuildTables* tables,
        void* stream,
    ) nogil
    int fq_launch_build_beta_singles(
        const FqTileGeometry* geometry,
        const FqTermTables* terms,
        const FqSinglesBuildTables* tables,
        void* stream,
    ) nogil
    int fq_launch_cross_clique(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossCliqueTables* tables,
        void* stream,
    ) nogil
    int fq_cross_clique_panel_row(int bucket) nogil
    int fq_launch_cross_clique_gated(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossCliqueTables* tables,
        void* stream,
    ) nogil
    int fq_launch_cross_clique_pack(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossCliqueTables* tables,
        void* stream,
    ) nogil
    int fq_launch_lbg_finite(
        const double* source,
        long long n,
        int32_t* nonfinite,
        void* stream,
    ) nogil
    int fq_launch_cross_lbg(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossCliqueTables* tables,
        const FqCrossLbgTables* lbg,
        void* stream,
    ) nogil
    int fq_launch_cross_rsl(
        const FqTileGeometry* geometry,
        const FqVectors* vectors,
        const FqCrossRslTables* rsl,
        void* stream,
    ) nogil
    size_t fq_param_struct_size(int which)
    const char* fq_error_name(int status)


def _check_struct_sizes():
    """Verify ABI compatibility between Cython parameter structs and the CUDA library."""
    sizes = {
        kFqTileGeometry: sizeof(FqTileGeometry),
        kFqVectors: sizeof(FqVectors),
        kFqDiagonalTables: sizeof(FqDiagonalTables),
        kFqAlphaSinglePairTables: sizeof(FqAlphaSinglePairTables),
        kFqAlphaSingleDeltaTables: sizeof(FqAlphaSingleDeltaTables),
        kFqBetaSinglePairTables: sizeof(FqBetaSinglePairTables),
        kFqBetaSingleDeltaTables: sizeof(FqBetaSingleDeltaTables),
        kFqAlphaDoubleTables: sizeof(FqAlphaDoubleTables),
        kFqBetaDoubleTables: sizeof(FqBetaDoubleTables),
        kFqCrossSellTables: sizeof(FqCrossSellTables),
        kFqCrossDirectTables: sizeof(FqCrossDirectTables),
        kFqCrossCliqueTables: sizeof(FqCrossCliqueTables),
        kFqTermTables: sizeof(FqTermTables),
        kFqSinglesBuildTables: sizeof(FqSinglesBuildTables),
        kFqDoublesBuildTables: sizeof(FqDoublesBuildTables),
        kFqBetaDoubleClassTables: sizeof(FqBetaDoubleClassTables),
        kFqAlphaDoubleClassTables: sizeof(FqAlphaDoubleClassTables),
        kFqCrossLbgTables: sizeof(FqCrossLbgTables),
        kFqCrossRslTables: sizeof(FqCrossRslTables),
    }
    for which, size in sizes.items():
        if fq_param_struct_size(which) != size:
            raise RuntimeError(
                f"kernel parameter struct {which} has {fq_param_struct_size(which)} "
                f"bytes in libdist_matvec_cuda.so but {size} bytes here; rebuild the "
                "GPU module"
            )


_check_struct_sizes()


def index_tile(
    uintptr_t src,
    int columns,
    uintptr_t slots,
    unsigned int mask,
    uintptr_t stream,
):
    """Build a device-side open-addressed hash index for source strings."""
    cdef int status = fq_index_tile(
        <const uint64_t*>src, columns, <int*>slots, mask, <void*>stream
    )
    if status:
        raise _launch_error("tile index", status)


def mask_connections(
    uintptr_t bra,
    int rows,
    uintptr_t src,
    uintptr_t slots,
    unsigned int mask,
    uintptr_t flips,
    int count,
    int bits,
    int weight,
    uintptr_t ptr,
    uintptr_t output,
    uintptr_t stream,
):
    """Find tile connections on the GPU by probing ``bra ^ flips`` in ``slots``."""
    cdef int status = fq_mask_connections(
        <const uint64_t*>bra,
        rows,
        <const uint64_t*>src,
        <const int*>slots,
        mask,
        <const uint64_t*>flips,
        count,
        bits,
        weight,
        <int64_t*>ptr,
        <int32_t*>output,
        <void*>stream,
    )
    if status:
        raise _launch_error("indexed tile connections", status)


def tile_connections(
    uintptr_t bra,
    uintptr_t src,
    int rows,
    int columns,
    int words,
    bint singles,
    uintptr_t ptr2,
    uintptr_t ptr4,
    uintptr_t output,
    uintptr_t stream,
):
    """Compute dense tile connections (pc=2 and/or pc=4) on the GPU."""
    cdef int status
    with nogil:
        status = fq_tile_connections(
            <const uint64_t*>bra,
            <const uint64_t*>src,
            rows,
            columns,
            words,
            singles,
            <int64_t*>ptr2,
            <int64_t*>ptr4,
            <int32_t*>output,
            <void*>stream,
        )
    if status:
        raise _launch_error("tile connections", status)


def _launch_error(str what, int status):
    return RuntimeError(
        f"{what} failed: {fq_error_name(status).decode()} ({status})"
    )


def param_struct_digest():
    """Return a short SHA-256 digest of all kernel parameter struct sizes."""
    import hashlib

    sizes = ",".join(
        str(fq_param_struct_size(which)) for which in range(<int>kFqParamStructCount)
    )
    return hashlib.sha256(sizes.encode()).hexdigest()[:16]


cdef FqTileGeometry _geometry(tuple values) except *:
    cdef FqTileGeometry geometry
    memset(&geometry, 0, sizeof(geometry))
    (
        geometry.bra_a0,
        geometry.n_a_bra,
        geometry.bra_b0,
        geometry.n_b_bra,
        geometry.src_a0,
        geometry.n_a_src,
        geometry.src_b0,
        geometry.n_b_src,
        geometry.a_start,
        geometry.a_stop,
        geometry.b_start,
        geometry.b_stop,
        geometry.n_alpha_src_compact,
    ) = values[:13]
    geometry.threads_per_block = values[13] if len(values) > 13 else 256
    return geometry


def sparse_probe(data, int limit):
    """Scan a 1D float64 CuPy vector for up to ``limit`` finite nonzeros.

    Returns a ``(count, 2)`` uint64 array of ``(index, raw_bits)`` pairs, or
    ``None`` if more than ``limit`` nonzeros or any non-finite value is found.
    """
    import cupy

    if (
        not isinstance(data, cupy.ndarray)
        or data.dtype != cupy.float64
        or not data.flags.c_contiguous
        or not 0 < limit <= 256
    ):
        raise ValueError("invalid sparse input or limit")

    entries = cupy.empty((limit + 1, 2), dtype=cupy.uint64)
    cdef int status = fq_sparse_probe(
        <const double*><uintptr_t>data.data.ptr,
        data.size,
        limit,
        <uint64_t*><uintptr_t>entries.data.ptr,
        <void*><uintptr_t>cupy.cuda.get_current_stream().ptr,
    )
    if status:
        raise _launch_error("sparse probe", status)

    host = entries.get()
    count = int(host[0, 0])
    if count > limit:
        return None
    return host[1 : count + 1]


cdef void _sparse_doubles(
    FqSparseDoubles* target,
    object classes,
    object entries,
) except *:
    if classes is not None:
        target.classes.blocks = <const double*><uintptr_t>classes.blocks.data.ptr
        target.classes.block_offsets = (
            <const int64_t*><uintptr_t>classes.block_offsets.data.ptr
        )
        target.classes.tile_info = <const int32_t*><uintptr_t>classes.tile_info.data.ptr
        target.classes.row_members = (
            <const int32_t*><uintptr_t>classes.row_members.data.ptr
        )
        target.classes.col_members = (
            <const int32_t*><uintptr_t>classes.col_members.data.ptr
        )
        target.classes.num_tiles = classes.num_tiles

    if entries is not None:
        target.offsets = <const int64_t*><uintptr_t>entries[0].data.ptr
        if len(entries) == 4:
            target.lengths = <const int*><uintptr_t>entries[1].data.ptr
        target.columns = <const int*><uintptr_t>entries[-2].data.ptr
        target.values = <const double*><uintptr_t>entries[-1].data.ptr


def launch_sparse_source(launch, entries, scratch):
    """Accumulate one source tile's active sparse columns into ``launch.out`` serially on ``launch.stream`` (no FP atomics)."""
    cdef FqSparseSource source
    cdef int status
    cdef void* stream = <void*><uintptr_t>launch.stream
    cdef uint64_t* work = <uint64_t*><uintptr_t>scratch.data.ptr

    memset(&source, 0, sizeof(source))
    source.tile = _geometry(launch.geometry)
    source.output = <double*><uintptr_t>launch.out
    view, pair = launch.view, launch.pair

    source.cross.sell_offsets = (
        <const int64_t*><uintptr_t>view["d_alpha2_sell_off"].data.ptr
    )
    source.cross.sell_lengths = (
        <const int32_t*><uintptr_t>view["d_alpha2_sell_len"].data.ptr
    )
    source.cross.sell_words = (
        <const uint64_t*><uintptr_t>view["d_alpha2_sell_pack"].data.ptr
    )
    source.cross.beta_row_offsets = (
        <const int64_t*><uintptr_t>view["d_beta2_ptr"].data.ptr
    )
    source.cross.beta_columns = <const int32_t*><uintptr_t>view["d_beta2_j"].data.ptr
    source.cross.beta_low = <const uint8_t*><uintptr_t>view["d_beta2_p0"].data.ptr
    source.cross.beta_high = <const uint8_t*><uintptr_t>view["d_beta2_p1"].data.ptr
    source.cross.beta_strings = <const uint64_t*><uintptr_t>launch.beta_strings.data.ptr
    source.beta_words = (
        1 if launch.beta_strings.ndim == 1 else launch.beta_strings.shape[1]
    )
    source.cross.num_alpha = launch.num_alpha
    source.cross.num_beta = launch.num_beta

    if launch.cross is not None and launch.coefficients is not None:
        source.cross.coefficients = (
            <const double*><uintptr_t>launch.coefficients.data.ptr
        )

    if launch.same_beta:
        if pair is not None and pair.aa_enable:
            source.alpha.c0_sell = <const double*><uintptr_t>pair.aa_c0_sell
            source.alpha.pair_table = <const double*><uintptr_t>pair.aa_t
            source.alpha.num_pairs = pair.aa_pairs
        form = launch.aaaa_class
        if form is not None:
            _sparse_doubles(&source.aa, form.classes, form.leftover or form.residual)
        elif launch.caches["aaaa"] is not None:
            _sparse_doubles(
                &source.aa,
                None,
                (
                    view["d_alpha4_sell_off"],
                    view["d_alpha4_sell_len"],
                    view["d_alpha4_sell_j"],
                    launch.caches["aaaa"],
                ),
            )

    if launch.same_alpha:
        if pair is not None and pair.bb_enable:
            source.beta.c0 = <const double*><uintptr_t>launch.caches["bb_c0"].data.ptr
            source.beta.signed_pairs = <const uint32_t*><uintptr_t>pair.bb_word
            source.beta.pair_table = <const double*><uintptr_t>pair.bb_t
            source.beta.table_columns = pair.bb_t_cols
        form = launch.bbbb_class
        if form is not None:
            residual = (
                None
                if form.residual_values is None
                else (
                    form.residual_offsets,
                    form.residual_columns,
                    form.residual_values,
                )
            )
            _sparse_doubles(&source.bb, form, residual)
        elif launch.caches["bbbb"] is not None:
            _sparse_doubles(
                &source.bb,
                None,
                (view["d_beta4_ptr"], view["d_beta4_j"], launch.caches["bbbb"]),
            )

    for index, value in entries:
        status = fq_sparse_column(&source, index, value, work, stream)
        if status:
            raise _launch_error("sparse input column", status)


cdef FqVectors _vectors(
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
):
    cdef FqVectors vectors
    memset(&vectors, 0, sizeof(vectors))
    vectors.src_in = <const double*>src_in
    vectors.out_local = <double*>out_local
    vectors.alpha_src_slot = <const int32_t*>alpha_slot
    vectors.beta_src_slot = <const int32_t*>beta_slot
    return vectors


def unpack_sell(
    uintptr_t ptr,
    uintptr_t off,
    uintptr_t lengths,
    uintptr_t packed,
    uintptr_t values,
    int rows,
    uintptr_t columns,
    uintptr_t other_ptr,
    uintptr_t other_columns,
    uintptr_t other_values,
    uintptr_t flags,
    uintptr_t stream,
):
    """Unpack SELL-stored double values into CSR layout on the GPU."""
    cdef int status = fq_unpack_sell(
        <const int64_t*>ptr,
        <const int64_t*>off,
        <const int*>lengths,
        <const double*>packed,
        <double*>values,
        rows,
        <const int*>columns,
        <const int64_t*>other_ptr,
        <const int*>other_columns,
        <const double*>other_values,
        <int*>flags,
        <void*>stream,
    )
    if status:
        raise _launch_error("unpack double values", status)


def rsl_coefficients(
    uintptr_t first,
    uintptr_t count,
    uintptr_t members,
    uintptr_t coefficients,
    int width,
    int orbitals,
    int pairs,
    int blocks,
    uintptr_t table,
    uintptr_t stream,
):
    """Build the per-block RSL coefficient lookup table on the GPU."""
    cdef int status = fq_rsl_coefficients(
        <const int32_t*>first,
        <const int32_t*>count,
        <const uint64_t*>members,
        <const double*>coefficients,
        width,
        orbitals,
        pairs,
        blocks,
        <double*>table,
        <void*>stream,
    )
    if status:
        raise _launch_error("RSL coefficients", status)


def launch_diagonal_minimum(
    tuple geometry,
    uintptr_t diag_local,
    uintptr_t diag_alpha,
    uintptr_t diag_beta,
    uintptr_t diag_Mb,
    uintptr_t alpha_strings,
    int num_alpha,
    uintptr_t minima,
    uintptr_t indices,
    int blocks,
    uintptr_t stream,
):
    """Reduce per-block diagonal minima and argmin indices on the GPU."""
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqDiagonalTables tables
    memset(&tables, 0, sizeof(tables))
    tables.diag_local = <const double*>diag_local
    tables.diag_alpha = <const double*>diag_alpha
    tables.diag_beta = <const double*>diag_beta
    tables.diag_Mb = <const double*>diag_Mb
    tables.alpha_strings = <const uint64_t*>alpha_strings
    tables.num_alpha = num_alpha

    cdef int status = fq_launch_diagonal_minimum(
        &tile,
        &tables,
        <double*>minima,
        <int64_t*>indices,
        blocks,
        <void*>stream,
    )
    if status:
        raise _launch_error("diagonal minimum", status)


def launch_diagonal(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t diag_local,
    uintptr_t diag_alpha,
    uintptr_t diag_beta,
    uintptr_t diag_Mb,
    uintptr_t alpha_strings,
    int num_alpha,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqDiagonalTables tables
    memset(&tables, 0, sizeof(tables))
    tables.diag_local = <const double*>diag_local
    tables.diag_alpha = <const double*>diag_alpha
    tables.diag_beta = <const double*>diag_beta
    tables.diag_Mb = <const double*>diag_Mb
    tables.alpha_strings = <const uint64_t*>alpha_strings
    tables.num_alpha = num_alpha
    tables.reserved = 0

    cdef int status
    with nogil:
        status = fq_launch_diagonal(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("diagonal kernel launch", status)


def launch_diagonal_shifted_inverse(
    tuple geometry,
    uintptr_t diag_local,
    uintptr_t diag_alpha,
    uintptr_t diag_beta,
    uintptr_t diag_Mb,
    uintptr_t alpha_strings,
    int num_alpha,
    uintptr_t x,
    uintptr_t y,
    long long offset,
    long long count,
    double shift,
    uintptr_t stream,
):
    """y = x / (d - shift) on local elements offset .. offset + count (clamped Jacobi)."""
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqDiagonalTables tables
    memset(&tables, 0, sizeof(tables))
    tables.diag_local = <const double*>diag_local
    tables.diag_alpha = <const double*>diag_alpha
    tables.diag_beta = <const double*>diag_beta
    tables.diag_Mb = <const double*>diag_Mb
    tables.alpha_strings = <const uint64_t*>alpha_strings
    tables.num_alpha = num_alpha
    tables.reserved = 0

    cdef int status
    with nogil:
        status = fq_launch_diagonal_shifted_inverse(
            &tile,
            &tables,
            <const double*>x,
            <double*>y,
            offset,
            count,
            shift,
            <void*>stream,
        )
    if status:
        raise _launch_error("diagonal shifted-inverse kernel launch", status)


def launch_alpha_singles_pair(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t sell_offsets,
    uintptr_t sell_lengths,
    uintptr_t sell_words,
    uintptr_t c0_sell,
    uintptr_t pair_table,
    int num_pairs,
    int rows_per_thread,
    uintptr_t stream,
    bint hoist_loads=False,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqAlphaSinglePairTables tables
    memset(&tables, 0, sizeof(tables))
    tables.sell_offsets = <const int64_t*>sell_offsets
    tables.sell_lengths = <const int32_t*>sell_lengths
    tables.sell_words = <const uint64_t*>sell_words
    tables.c0_sell = <const double*>c0_sell
    tables.pair_table = <const double*>pair_table
    tables.num_pairs = num_pairs
    tables.rows_per_thread = rows_per_thread
    tables.hoist_loads = 1 if hoist_loads else 0

    cdef int status
    with nogil:
        status = fq_launch_alpha_singles_pair(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("alpha singles (pair table) kernel launch", status)


def launch_alpha_singles_delta(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t row_offsets,
    uintptr_t columns,
    uintptr_t c0,
    uintptr_t delta,
    uintptr_t beta_strings,
    int num_beta,
    int rows_per_thread,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqAlphaSingleDeltaTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*>row_offsets
    tables.columns = <const int32_t*>columns
    tables.c0 = <const double*>c0
    tables.delta = <const double*>delta
    tables.beta_strings = <const uint64_t*>beta_strings
    tables.num_beta = num_beta
    tables.rows_per_thread = rows_per_thread

    cdef int status
    with nogil:
        status = fq_launch_alpha_singles_delta(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("alpha singles (delta) kernel launch", status)


def launch_beta_singles_pair(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t row_offsets,
    uintptr_t columns,
    uintptr_t c0,
    uintptr_t signed_pairs,
    uintptr_t pair_table,
    int table_columns,
    int alphas_per_thread,
    uintptr_t stream,
    int block_group=0,
    bint hoist_loads=False,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqBetaSinglePairTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*>row_offsets
    tables.columns = <const int32_t*>columns
    tables.c0 = <const double*>c0
    tables.signed_pairs = <const uint32_t*>signed_pairs
    tables.pair_table = <const double*>pair_table
    tables.table_columns = table_columns
    tables.alphas_per_thread = alphas_per_thread
    tables.block_group = block_group
    tables.hoist_loads = 1 if hoist_loads else 0

    cdef int status
    with nogil:
        status = fq_launch_beta_singles_pair(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("beta singles (pair table) kernel launch", status)


def launch_beta_singles_delta(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t row_offsets,
    uintptr_t columns,
    uintptr_t c0,
    uintptr_t delta,
    uintptr_t alpha_strings,
    int num_alpha,
    int alphas_per_thread,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqBetaSingleDeltaTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*>row_offsets
    tables.columns = <const int32_t*>columns
    tables.c0 = <const double*>c0
    tables.delta = <const double*>delta
    tables.alpha_strings = <const uint64_t*>alpha_strings
    tables.num_alpha = num_alpha
    tables.alphas_per_thread = alphas_per_thread

    cdef int status
    with nogil:
        status = fq_launch_beta_singles_delta(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("beta singles (delta) kernel launch", status)


def launch_alpha_doubles(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t sell_offsets,
    uintptr_t sell_lengths,
    uintptr_t sell_columns,
    uintptr_t values,
    int rows_per_thread,
    int min_blocks,
    bint identity_slot,
    uintptr_t stream,
    int block_group=0,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqAlphaDoubleTables tables
    memset(&tables, 0, sizeof(tables))
    tables.sell_offsets = <const int64_t*>sell_offsets
    tables.sell_lengths = <const int32_t*>sell_lengths
    tables.sell_columns = <const int32_t*>sell_columns
    tables.values = <const double*>values
    tables.rows_per_thread = rows_per_thread
    tables.min_blocks = min_blocks
    tables.identity_slot = 1 if identity_slot else 0
    tables.block_group = block_group

    cdef int status
    with nogil:
        status = fq_launch_alpha_doubles(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("alpha doubles kernel launch", status)


def launch_beta_doubles(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t row_offsets,
    uintptr_t columns,
    uintptr_t values,
    int alphas_per_thread,
    uintptr_t stream,
    int block_group=0,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqBetaDoubleTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*>row_offsets
    tables.columns = <const int32_t*>columns
    tables.values = <const double*>values
    tables.alphas_per_thread = alphas_per_thread
    tables.block_group = block_group

    cdef int status
    with nogil:
        status = fq_launch_beta_doubles(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("beta doubles kernel launch", status)


def launch_beta_doubles_class(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t blocks,
    uintptr_t block_offsets,
    uintptr_t tile_info,
    uintptr_t row_members,
    uintptr_t col_members,
    uintptr_t nonfinite,
    int num_tiles,
    int alpha_group,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqBetaDoubleClassTables tables
    memset(&tables, 0, sizeof(tables))
    tables.blocks = <const double*>blocks
    tables.block_offsets = <const int64_t*>block_offsets
    tables.tile_info = <const int32_t*>tile_info
    tables.row_members = <const int32_t*>row_members
    tables.col_members = <const int32_t*>col_members
    tables.nonfinite = <int32_t*>nonfinite
    tables.num_tiles = num_tiles
    tables.alpha_group = alpha_group

    cdef int status
    with nogil:
        status = fq_launch_beta_doubles_class(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("beta doubles class kernel launch", status)


def launch_alpha_doubles_class(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t alpha_slot,
    uintptr_t beta_slot,
    uintptr_t blocks,
    uintptr_t block_offsets,
    uintptr_t tile_info,
    uintptr_t row_members,
    uintptr_t col_members,
    uintptr_t nonfinite,
    int num_tiles,
    int alpha_group,
    uintptr_t xt,
    uintptr_t yt,
    int slab,
    int n_alpha_src,
    uintptr_t stream,
    uintptr_t leftover_offsets=0,
    uintptr_t leftover_columns=0,
    uintptr_t leftover_values=0,
    uintptr_t slab_identity=0,
    int leftover_alphas_per_thread=4,
    int leftover_block_group=0,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, alpha_slot, beta_slot)
    cdef FqAlphaDoubleClassTables tables
    memset(&tables, 0, sizeof(tables))
    tables.classes.blocks = <const double*>blocks
    tables.classes.block_offsets = <const int64_t*>block_offsets
    tables.classes.tile_info = <const int32_t*>tile_info
    tables.classes.row_members = <const int32_t*>row_members
    tables.classes.col_members = <const int32_t*>col_members
    tables.classes.nonfinite = <int32_t*>nonfinite
    tables.classes.num_tiles = num_tiles
    tables.classes.alpha_group = alpha_group
    tables.xt = <double*>xt
    tables.yt = <double*>yt
    tables.slab = slab
    tables.n_alpha_src = n_alpha_src
    tables.leftover.row_offsets = <const int64_t*>leftover_offsets
    tables.leftover.columns = <const int32_t*>leftover_columns
    tables.leftover.values = <const double*>leftover_values
    tables.leftover.alphas_per_thread = leftover_alphas_per_thread
    tables.leftover.block_group = leftover_block_group
    tables.slab_identity = <const int32_t*>slab_identity

    cdef int status
    with nogil:
        status = fq_launch_alpha_doubles_class(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("alpha doubles class launch", status)


def launch_cross_sell(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t beta_slot,
    uintptr_t beta_row_offsets,
    uintptr_t beta_columns,
    uintptr_t beta_low,
    uintptr_t beta_high,
    uintptr_t beta_strings,
    uintptr_t coefficients,
    uintptr_t sell_offsets,
    uintptr_t sell_lengths,
    uintptr_t sell_words,
    int num_alpha,
    int num_beta,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, beta_slot)
    cdef FqCrossSellTables tables
    memset(&tables, 0, sizeof(tables))
    tables.beta_row_offsets = <const int64_t*>beta_row_offsets
    tables.beta_columns = <const int32_t*>beta_columns
    tables.beta_low = <const uint8_t*>beta_low
    tables.beta_high = <const uint8_t*>beta_high
    tables.beta_strings = <const uint64_t*>beta_strings
    tables.coefficients = <const double*>coefficients
    tables.sell_offsets = <const int64_t*>sell_offsets
    tables.sell_lengths = <const int32_t*>sell_lengths
    tables.sell_words = <const uint64_t*>sell_words
    tables.num_alpha = num_alpha
    tables.num_beta = num_beta

    cdef int status
    with nogil:
        status = fq_launch_cross_sell(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("cross SELL kernel launch", status)


def launch_cross_direct(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t sell_offsets,
    uintptr_t sell_lengths,
    uintptr_t sell_words,
    uintptr_t beta_words,
    uintptr_t tasks,
    uintptr_t coefficients,
    int num_pairs,
    int num_tasks,
    uintptr_t stream,
    uintptr_t order=0,
    int num_rows=0,
    uintptr_t gate=0,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, gate)
    cdef FqCrossDirectTables tables
    memset(&tables, 0, sizeof(tables))
    tables.sell_offsets = <const int64_t*>sell_offsets
    tables.sell_lengths = <const int32_t*>sell_lengths
    tables.sell_words = <const uint64_t*>sell_words
    tables.beta_words = <const uint64_t*>beta_words
    tables.tasks = <const int32_t*>tasks
    tables.coefficients = <const double*>coefficients
    tables.order = <const int32_t*>order
    tables.num_pairs = num_pairs
    tables.num_tasks = num_tasks
    tables.num_rows = num_rows
    tables.gated = 1 if gate else 0

    cdef int status
    with nogil:
        status = fq_launch_cross_direct(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("cross direct kernel launch", status)


def prepare_cross_clique(int max_shared_bytes):
    cdef int status
    with nogil:
        status = fq_prepare_cross_clique(max_shared_bytes)
    if status:
        raise _launch_error("clique kernel preparation", status)


def launch_cross_clique(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t edge_words,
    uintptr_t group_offsets,
    uintptr_t group_pairs,
    uintptr_t tile_group_offsets,
    uintptr_t parent_offsets,
    uintptr_t members,
    uintptr_t parent_ids,
    uintptr_t coefficients,
    int num_parents,
    int num_tiles,
    int tile_rows,
    int orbitals,
    int bucket,
    int edges_per_batch,
    bint transposed,
    uintptr_t stream,
    int parent_group=0,
    bint mma=False,
    bint distinct_rows=False,
    uintptr_t panel=0,
    uintptr_t nonfinite=0,
    int panel_columns=0,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, 0)
    cdef FqCrossCliqueTables tables
    memset(&tables, 0, sizeof(tables))
    tables.edge_words = <const uint64_t*>edge_words
    tables.group_offsets = <const int32_t*>group_offsets
    tables.group_pairs = <const int32_t*>group_pairs
    tables.tile_group_offsets = <const int32_t*>tile_group_offsets
    tables.parent_offsets = <const int32_t*>parent_offsets
    tables.members = <const uint64_t*>members
    tables.parent_ids = <const int32_t*>parent_ids
    tables.coefficients = <const double*>coefficients
    tables.num_parents = num_parents
    tables.num_tiles = num_tiles
    tables.tile_rows = tile_rows
    tables.orbitals = orbitals
    tables.bucket = bucket
    tables.edges_per_batch = edges_per_batch
    tables.transposed = 1 if transposed else 0
    tables.parent_group = parent_group
    tables.mma = 1 if mma else 0
    tables.distinct_rows = 1 if distinct_rows else 0
    tables.panel = <double*>panel
    tables.nonfinite = <int32_t*>nonfinite
    tables.panel_columns = panel_columns

    cdef int status
    with nogil:
        status = fq_launch_cross_clique(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("cross clique kernel launch", status)


def clique_panel_row(int bucket):
    return fq_cross_clique_panel_row(bucket)


cdef FqCrossCliqueTables _clique_tables(tuple c) except *:
    cdef FqCrossCliqueTables tables
    memset(&tables, 0, sizeof(tables))
    tables.edge_words = <const uint64_t*><uintptr_t>c[0]
    tables.group_offsets = <const int32_t*><uintptr_t>c[1]
    tables.group_pairs = <const int32_t*><uintptr_t>c[2]
    tables.tile_group_offsets = <const int32_t*><uintptr_t>c[3]
    tables.parent_offsets = <const int32_t*><uintptr_t>c[4]
    tables.members = <const uint64_t*><uintptr_t>c[5]
    tables.parent_ids = <const int32_t*><uintptr_t>c[6]
    tables.coefficients = <const double*><uintptr_t>c[7]
    tables.num_parents = c[8]
    tables.num_tiles = c[9]
    tables.tile_rows = c[10]
    tables.orbitals = c[11]
    tables.bucket = c[12]
    tables.edges_per_batch = c[13]
    tables.mma = 1
    tables.distinct_rows = 1 if c[14] else 0
    tables.panel = <double*><uintptr_t>c[15]
    tables.nonfinite = <int32_t*><uintptr_t>c[16]
    tables.panel_columns = c[17]
    return tables


def launch_lbg_finite(
    uintptr_t source,
    long long n,
    uintptr_t nonfinite,
    uintptr_t stream,
):
    cdef int status
    with nogil:
        status = fq_launch_lbg_finite(
            <const double*>source, n, <int32_t*>nonfinite, <void*>stream
        )
    if status:
        raise _launch_error("lbg finiteness scan", status)


def launch_cross_clique_gated(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    tuple clique,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, 0)
    cdef FqCrossCliqueTables tables = _clique_tables(clique)
    cdef int status
    with nogil:
        status = fq_launch_cross_clique_gated(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("cross clique fallback launch", status)


def launch_cross_clique_pack(
    tuple geometry,
    uintptr_t src_in,
    tuple clique,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, 0, 0, 0)
    cdef FqCrossCliqueTables tables = _clique_tables(clique)
    cdef int status
    with nogil:
        status = fq_launch_cross_clique_pack(&tile, &vectors, &tables, <void*>stream)
    if status:
        raise _launch_error("cross clique pack launch", status)


def launch_cross_lbg(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    tuple clique,
    uintptr_t edge_words,
    uintptr_t segment_begin,
    uintptr_t segment_end,
    uintptr_t segment_pair,
    int num_segments,
    uintptr_t out_panel,
    int out_stride,
    uintptr_t nonfinite,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, 0)
    cdef FqCrossCliqueTables tables = _clique_tables(clique)
    cdef FqCrossLbgTables lbg
    memset(&lbg, 0, sizeof(lbg))
    lbg.edge_words = <const uint64_t*>edge_words
    lbg.segment_begin = <const int32_t*>segment_begin
    lbg.segment_end = <const int32_t*>segment_end
    lbg.segment_pair = <const int32_t*>segment_pair
    lbg.out_panel = <double*>out_panel
    lbg.nonfinite = <const int32_t*>nonfinite
    lbg.num_segments = num_segments
    lbg.out_stride = out_stride

    cdef int status
    with nogil:
        status = fq_launch_cross_lbg(&tile, &vectors, &tables, &lbg, <void*>stream)
    if status:
        raise _launch_error("cross lbg launch", status)


def launch_cross_rsl(
    tuple geometry,
    uintptr_t src_in,
    uintptr_t out_local,
    uintptr_t block_first,
    uintptr_t block_count,
    uintptr_t members,
    uintptr_t panel,
    uintptr_t tasks,
    uintptr_t beta_words,
    uintptr_t coefficients,
    uintptr_t coef_table,
    uintptr_t nonfinite,
    int num_blocks,
    int rows_per_job,
    int panel_rows,
    int num_pairs,
    int orbitals,
    int members_per_clique,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqVectors vectors = _vectors(src_in, out_local, 0, 0)
    cdef FqCrossRslTables rsl
    memset(&rsl, 0, sizeof(rsl))
    rsl.block_first = <const int32_t*>block_first
    rsl.block_count = <const int32_t*>block_count
    rsl.members = <const uint64_t*>members
    rsl.panel = <double*>panel
    rsl.tasks = <const int32_t*>tasks
    rsl.beta_words = <const uint64_t*>beta_words
    rsl.coefficients = <const double*>coefficients
    rsl.coef_table = <const double*>coef_table
    rsl.nonfinite = <const int32_t*>nonfinite
    rsl.num_blocks = num_blocks
    rsl.rows_per_job = rows_per_job
    rsl.panel_rows = panel_rows
    rsl.num_pairs = num_pairs
    rsl.orbitals = orbitals
    rsl.members_per_clique = members_per_clique

    cdef int status
    with nogil:
        status = fq_launch_cross_rsl(&tile, &vectors, &rsl, <void*>stream)
    if status:
        raise _launch_error("cross rsl launch", status)


cdef FqTermTables _terms(tuple values) except *:
    cdef FqTermTables terms
    memset(&terms, 0, sizeof(terms))
    terms.term_header = <const double*><uintptr_t>values[0]
    terms.term_inds_vals = <const uint64_t*><uintptr_t>values[1]
    terms.term_proj_inds = <const uint8_t*><uintptr_t>values[2]
    terms.term_proj_bits = <const uint8_t*><uintptr_t>values[3]
    terms.ladder_offsets = <const uint32_t*><uintptr_t>values[4]
    terms.oper_elems = <const int8_t*><uintptr_t>values[5]
    terms.pair_keys = <const uint32_t*><uintptr_t>values[6]
    terms.pair_values = <const uint32_t*><uintptr_t>values[7]
    terms.pair_empty = <const uint32_t*><uintptr_t>values[8]
    terms.quad_keys = <const uint64_t*><uintptr_t>values[9]
    terms.quad_values = <const uint32_t*><uintptr_t>values[10]
    terms.quad_empty = <const uint64_t*><uintptr_t>values[11]
    terms.alpha_strings = <const uint64_t*><uintptr_t>values[12]
    terms.beta_strings = <const uint64_t*><uintptr_t>values[13]
    terms.quad_mask = values[14]
    terms.pair_mask = values[15]
    terms.ladder_offset = values[16]
    terms.term_inds_stride = values[17]
    terms.term_proj_stride = values[18]
    terms.num_alpha = values[19]
    terms.num_beta = values[20]
    return terms


cdef FqSinglesBuildTables _singles_build(tuple values) except *:
    cdef FqSinglesBuildTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*><uintptr_t>values[0]
    tables.columns = <const int32_t*><uintptr_t>values[1]
    tables.low = <const uint8_t*><uintptr_t>values[2]
    tables.high = <const uint8_t*><uintptr_t>values[3]
    tables.alpha_slot = <const int32_t*><uintptr_t>values[4]
    tables.beta_slot = <const int32_t*><uintptr_t>values[5]
    tables.c0 = <double*><uintptr_t>values[6]
    tables.delta = <double*><uintptr_t>values[7]
    tables.error = <int32_t*><uintptr_t>values[8]
    return tables


cdef FqDoublesBuildTables _doubles_build(tuple values) except *:
    cdef FqDoublesBuildTables tables
    memset(&tables, 0, sizeof(tables))
    tables.row_offsets = <const int64_t*><uintptr_t>values[0]
    tables.row_lengths = <const int32_t*><uintptr_t>values[1]
    tables.columns = <const int32_t*><uintptr_t>values[2]
    tables.p0 = <const uint8_t*><uintptr_t>values[3]
    tables.p1 = <const uint8_t*><uintptr_t>values[4]
    tables.p2 = <const uint8_t*><uintptr_t>values[5]
    tables.p3 = <const uint8_t*><uintptr_t>values[6]
    tables.alpha_slot = <const int32_t*><uintptr_t>values[7]
    tables.beta_slot = <const int32_t*><uintptr_t>values[8]
    tables.values = <double*><uintptr_t>values[9]
    return tables


def build_alpha_doubles(
    tuple geometry,
    tuple terms,
    tuple tables,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqTermTables term_tables = _terms(terms)
    cdef FqDoublesBuildTables build = _doubles_build(tables)
    cdef int status
    with nogil:
        status = fq_launch_build_alpha_doubles(
            &tile, &term_tables, &build, <void*>stream
        )
    if status:
        raise _launch_error("alpha doubles build launch", status)


def build_beta_doubles(
    tuple geometry,
    tuple terms,
    tuple tables,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqTermTables term_tables = _terms(terms)
    cdef FqDoublesBuildTables build = _doubles_build(tables)
    cdef int status
    with nogil:
        status = fq_launch_build_beta_doubles(
            &tile, &term_tables, &build, <void*>stream
        )
    if status:
        raise _launch_error("beta doubles build launch", status)


def build_alpha_singles(
    tuple geometry,
    tuple terms,
    tuple tables,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqTermTables term_tables = _terms(terms)
    cdef FqSinglesBuildTables build = _singles_build(tables)
    cdef int status
    with nogil:
        status = fq_launch_build_alpha_singles(
            &tile, &term_tables, &build, <void*>stream
        )
    if status:
        raise _launch_error("alpha singles build launch", status)


def build_beta_singles(
    tuple geometry,
    tuple terms,
    tuple tables,
    uintptr_t stream,
):
    cdef FqTileGeometry tile = _geometry(geometry)
    cdef FqTermTables term_tables = _terms(terms)
    cdef FqSinglesBuildTables build = _singles_build(tables)
    cdef int status
    with nogil:
        status = fq_launch_build_beta_singles(
            &tile, &term_tables, &build, <void*>stream
        )
    if status:
        raise _launch_error("beta singles build launch", status)
