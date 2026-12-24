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

"""Unit tests for distributed GPU table layouts, packing, sizing, and CSR builders."""

import numpy as np
import pytest

from fulqrum.gpu.distributed.tables import (
    ArmCacheLengths,
    SourceTables,
    TableOptions,
    TileTables,
    _alpha2_apid_asign,
    _alpha2_sell,
    _sell_layout,
    alpha_tables,
    arm_cache_sizes,
    array_bytes,
    beta_tables,
    hbm_fit_error,
    pair_table,
    values_on_edges,
)
from fulqrum.test.conftest import gpu_available


def test_host_diagonal_argmin_preserves_first_index():
    """host_diagonal_argmin breaks ties and NaNs by returning the lowest index and rejects empty arrays."""
    tile_build = pytest.importorskip("fulqrum.gpu.distributed.tile_build")
    values = np.ones(524291, dtype=np.float64)
    values[-1] = -1.0
    assert tile_build.host_diagonal_argmin(values) == values.size - 1

    values[127] = -1.0
    assert tile_build.host_diagonal_argmin(values) == 127

    values[135731] = values[-1] = np.nan
    assert tile_build.host_diagonal_argmin(values) == 135731

    with pytest.raises(ValueError, match="empty diagonal"):
        tile_build.host_diagonal_argmin(values[:0])


LAUNCH_NAMES = {
    "d_alpha2_ptr",
    "d_alpha2_j",
    "d_alpha2_p0",
    "d_alpha2_p1",
    "d_alpha2_apid",
    "d_alpha2_asign",
    "d_alpha2_sell_off",
    "d_alpha2_sell_len",
    "d_alpha2_sell_pack",
    "d_alpha4_ptr",
    "d_alpha4_j",
    "d_alpha4_p0",
    "d_alpha4_p1",
    "d_alpha4_p2",
    "d_alpha4_p3",
    "d_alpha4_sell_off",
    "d_alpha4_sell_len",
    "d_alpha4_sell_j",
    "d_alpha4_sell_p0",
    "d_alpha4_sell_p1",
    "d_alpha4_sell_p2",
    "d_alpha4_sell_p3",
    "d_beta2_ptr",
    "d_beta2_j",
    "d_beta2_p0",
    "d_beta2_p1",
    "d_beta4_ptr",
    "d_beta4_j",
    "d_beta4_p0",
    "d_beta4_p1",
    "d_beta4_p2",
    "d_beta4_p3",
}


def _singles():
    ptr = np.array([0, 3, 7, 10, 13, 16])
    j = np.array([1, 2, 3, 0, 2, 3, 4, 0, 1, 4, 0, 1, 4, 1, 2, 3])
    p0 = np.array([1, 0, 1, 1, 0, 2, 0, 0, 0, 1, 1, 2, 0, 0, 1, 0], dtype=np.uint8)
    p1 = np.array([2, 2, 3, 2, 1, 3, 3, 2, 1, 3, 3, 3, 2, 3, 3, 2], dtype=np.uint8)
    return ptr, j, p0, p1, p0, p1


def _doubles(rows=5):
    ptr = np.array([0] + [1] * rows)
    position = np.array([0], dtype=np.uint8)
    return ptr, np.array([4]), position, position + 1, position + 2, position + 3


ROWS = np.array([0b0011, 0b0101, 0b0110, 0b1001, 0b1100], dtype=np.uint64)


def _options(factored=True):
    return TableOptions(4, factored)


def test_pair_ids_and_signs_match_the_documented_example():
    """_alpha2_apid_asign encodes pair ids and fermionic parity signs with expected dtypes."""
    ptr, _, p0, p1, _, _ = _singles()

    apid, asign = _alpha2_apid_asign(ptr, p0, p1, ROWS, 4)

    assert apid.dtype == np.int32 and asign.dtype == np.int8
    np.testing.assert_array_equal(apid[:3], [3, 1, 4])
    np.testing.assert_array_equal(asign[:3], [1, -1, 1])


def test_sell_layout_puts_edge_k_of_row_a_at_its_slot():
    """_sell_layout computes 32-row slice offsets, row lengths, and strided destination slots."""
    ptr = np.array([0, 2, 2, 5])

    off, row_len, dst = _sell_layout(ptr)

    np.testing.assert_array_equal(off, [0, 96])
    np.testing.assert_array_equal(row_len, [2, 0, 3])
    np.testing.assert_array_equal(dst, [0, 32, 2, 34, 66])


def test_alpha2_sell_pack_holds_column_pair_id_and_sign():
    """_alpha2_sell packs 32-bit column, 16-bit pair id, and signed 16-bit parity into uint64 words."""
    ptr, j, p0, p1, _, _ = _singles()
    apid, asign = _alpha2_apid_asign(ptr, p0, p1, ROWS, 4)

    off, _, pack = _alpha2_sell(ptr, j, apid, asign)
    _, _, dst = _sell_layout(ptr)

    np.testing.assert_array_equal(pack[dst] & 0xFFFFFFFF, j)
    np.testing.assert_array_equal((pack[dst] >> 32) & 0xFFFF, apid)
    np.testing.assert_array_equal(
        ((pack[dst] >> 48) & 0xFFFF).astype(np.uint16).view(np.int16), asign
    )
    assert int(off[-1]) == pack.size


@pytest.mark.parametrize("factored", [True, False])
def test_launch_view_has_every_launcher_name(factored):
    """SourceTables.launch_view exposes all kernel argument names with expected int64/int32/uint8 dtypes."""
    tables = SourceTables(
        alpha_tables(_singles(), _doubles(), ROWS, _options(factored)),
        beta_tables(_singles(), _doubles()),
    )
    view = tables.launch_view

    assert set(view) == LAUNCH_NAMES
    assert (view["d_alpha2_apid"] is not None) == factored
    assert (view["d_alpha2_sell_pack"] is not None) == factored
    assert view["d_alpha4_sell_j"] is not None
    assert (
        view["d_alpha2_ptr"].dtype == np.int64 and view["d_alpha2_p0"].dtype == np.uint8
    )

    offsets = (
        "d_alpha2_ptr",
        "d_alpha4_ptr",
        "d_beta2_ptr",
        "d_beta4_ptr",
        "d_alpha2_sell_off",
        "d_alpha4_sell_off",
    )

    for name in offsets:
        if view[name] is not None:
            assert view[name].dtype == np.int64, name

    for name in ("d_alpha2_j", "d_beta2_j", "d_alpha4_sell_j", "d_alpha4_sell_len"):
        assert view[name].dtype == np.int32, name


def test_arm_cache_lengths_skip_caches_the_kernel_does_not_read():
    """arm_cache_lengths zeroes unused sector caches and accounts for SELL padding when enabled."""
    tables = SourceTables(
        alpha_tables(_singles(), _doubles(), ROWS, _options()),
        beta_tables(_singles(), _doubles()),
    )

    full = tables.arm_cache_lengths(True, True, False, True)

    assert full == ArmCacheLengths(1, 1, 16, 16)
    assert tables.arm_cache_lengths(True, False, False, True) == ArmCacheLengths(
        0, 1, 0, 16
    )
    assert tables.arm_cache_lengths(False, True, False, True) == ArmCacheLengths(
        1, 0, 16, 0
    )
    assert tables.arm_cache_lengths(False, False, False, False) == full
    assert tables.arm_cache_lengths(True, True, True, True).aaaa == 32


def test_arm_cache_sizes_hold_one_delta_per_edge_and_other_sector_orbital():
    """arm_cache_sizes scales singles delta caches by the opposite sector's orbital count."""
    lengths = ArmCacheLengths(3, 5, 7, 11)

    sizes = arm_cache_sizes(lengths, 4, 6)

    assert sizes == {
        "aaaa": 3,
        "bbbb": 5,
        "aa_c0": 7,
        "aa_cpb": 42,
        "bb_c0": 11,
        "bb_cpb": 44,
    }
    assert arm_cache_sizes(ArmCacheLengths(0, 0, 0, 0), 4, 6)["aa_cpb"] == 0


def test_tile_bytes_split_into_connection_and_aabb_only_tables():
    """TileTables partitions total byte accounting cleanly into connection_bytes and cross_sector_bytes."""
    alpha = alpha_tables(_singles(), _doubles(), ROWS, _options())
    beta = beta_tables(_singles(), _doubles())
    tile = TileTables(
        {0: alpha},
        {0: beta},
        {0: SourceTables(alpha, beta), 1: SourceTables(alpha, beta)},
    )

    cross = array_bytes((alpha.apid, alpha.asign, alpha.singles_sell))

    assert tile.cross_sector_bytes() == cross > 0
    assert tile.connection_bytes() + cross == array_bytes(alpha) + array_bytes(beta)


def test_hbm_fit_error_reports_only_when_the_prediction_exceeds_the_limit():
    """hbm_fit_error returns None within the HBM fraction limit and formats a breakdown when exceeded."""
    assert hbm_fit_error({"a": 40, "b": 45}, 100, 200, 0.85) is None

    message = hbm_fit_error({"a": 40, "b": 46}, 100, 200, 0.85)

    assert "predicted=86 B" in message and "'b': 46" in message


def test_hbm_fit_error_checks_only_pending_bytes_against_free_memory():
    """hbm_fit_error compares pending bytes against free HBM while enforcing total resident + pending <= cap."""
    resident = {"operator": 150}

    assert hbm_fit_error(resident, 40, 200, 1.0, {"scratch": 40}) is None

    message = hbm_fit_error(resident, 40, 200, 1.0, {"scratch": 41})

    assert "pending=41 B" in message and "resident=150 B" in message
    assert hbm_fit_error(resident, 100, 200, 1.0, {"scratch": 51}) is not None


def test_values_on_edges_follow_the_gpu_edge_order():
    """values_on_edges aligns host CSR values to GPU CSR column order and zero-fills unmatched GPU edges."""
    gpu_ptr, gpu_columns = np.array([0, 3, 4]), np.array([2, 0, 1, 1])
    host_offsets, host_columns, host_values = (
        np.array([0, 2, 3]),
        np.array([0, 2, 1]),
        np.array([5.0, 7.0, 9.0]),
    )

    values = values_on_edges(
        gpu_ptr, gpu_columns, host_offsets, host_columns, host_values
    )

    np.testing.assert_array_equal(values, [7.0, 5.0, 0.0, 9.0])


def test_values_on_edges_refuses_a_host_edge_without_a_gpu_edge():
    """values_on_edges raises ValueError if a host edge has no matching column in the GPU CSR."""
    with pytest.raises(ValueError, match="no GPU connection"):
        values_on_edges(
            np.array([0, 1]),
            np.array([0]),
            np.array([0, 2]),
            np.array([0, 1]),
            np.array([1.0, 2.0]),
        )


def test_pair_table_maps_core_pairs_to_gpu_pair_ids():
    """pair_table reorders core (p < q) orbital pair factors into the GPU triangular pair-id layout."""
    orbitals = 4
    core = [(p, q) for q in range(orbitals) for p in range(q)]
    factors = np.repeat(np.arange(len(core), dtype=float), 2)[None, :] * np.array(
        [[1.0], [2.0]]
    )

    table = pair_table(factors, orbitals, 1e-12)

    for index, (p, q) in enumerate(core):
        gpu = p * (2 * orbitals - p - 1) // 2 + (q - p - 1)
        np.testing.assert_array_equal(table[:, gpu], [index, 2 * index])


def test_pair_table_refuses_direction_dependent_factors():
    """pair_table rejects asymmetric forward/reverse pair factors beyond tolerance while accepting rounding noise."""
    factors = np.array([[1.0, 1.0 + 1e-6]])

    with pytest.raises(ValueError, match="direction"):
        pair_table(factors, 2, 1e-12)

    np.testing.assert_array_equal(
        pair_table(np.array([[1.0, 1.0 + 1e-15]]), 2, 1e-12), [[1.0]]
    )


def test_alpha2_sell_pack_words_equal_the_kernel_format():
    """_alpha2_sell packed words match cross_words() and use 32-row SELL slices."""
    from fulqrum.gpu.distributed.tile_tables import SELL_SLICE_ROWS, cross_words

    ptr, j, p0, p1, _, _ = _singles()
    apid, asign = _alpha2_apid_asign(ptr, p0, p1, ROWS, 4)

    _, _, pack = _alpha2_sell(ptr, j, apid, asign)
    _, _, slots = _sell_layout(ptr)

    assert SELL_SLICE_ROWS == 32
    np.testing.assert_array_equal(pack[slots], cross_words(j, apid, asign))


def test_csr_row_pointers_keep_values_beyond_int32():
    """_csr preserves int64 row pointers exceeding INT32_MAX without truncation."""
    from fulqrum.gpu.distributed.tables import _csr

    ptr = np.array([0, 2**31 - 1, 2**31 + 7, 2**33], dtype=np.int64)

    table = _csr((ptr, np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.uint8)))

    assert table.ptr.dtype == np.int64
    np.testing.assert_array_equal(table.ptr, ptr)


def test_connection_builders_give_int64_row_pointers():
    """All CSR connection builders (dense, masks, hybrid, empty) emit int64 row pointers."""
    tile_build = pytest.importorskip("fulqrum.gpu.distributed.tile_build")
    from fulqrum.gpu.distributed.tile_discovery import (
        _build_tile_flip_csr_hybrid,
        _empty_csr_table,
    )

    bra = np.array([0b0011, 0b0101, 0b0110], dtype=np.uint64)
    src = np.array([0b0011, 0b1001, 0b1010], dtype=np.uint64)

    dense = tile_build.build_tile_flip_csr_dense(bra, src, 2, 1)
    masks = tile_build.build_tile_flip_csr_masks(
        bra,
        src,
        np.array([0b0110], dtype=np.uint64),
        np.zeros((1, 4), dtype=np.uint8),
        1,
    )
    hybrid = _build_tile_flip_csr_hybrid(
        bra, src, [(np.uint64(0b0110), (np.uint8(1), np.uint8(2)))], 2
    )

    for name, result in (
        ("dense", dense),
        ("masks", masks),
        ("hybrid", hybrid),
        ("empty", _empty_csr_table(3)),
    ):
        assert result[0].dtype == np.int64, name

    assert int(dense[0][-1]) > 0


def test_clique_offsets_that_do_not_fit_int32_raise():
    """_int32 accepts INT32_MAX and raises OverflowError on values exceeding int32."""
    from fulqrum.gpu.distributed.aabb_parents import _int32

    np.testing.assert_array_equal(
        _int32([0, 5, 2**31 - 1], "group offsets"), [0, 5, 2**31 - 1]
    )

    with pytest.raises(OverflowError, match="group offsets do not fit int32"):
        _int32([0, 2**31], "group offsets")


def test_native_mask_positions_are_validated_before_scanning():
    """build_tile_flip_csr_masks validates that mask positions have 4 columns before scanning."""
    native = pytest.importorskip("fulqrum.gpu.distributed.tile_build")
    strings = np.array([1], dtype=np.uint64)
    masks = np.array([3], dtype=np.uint64)
    positions = np.array([[0, 1]], dtype=np.uint8)

    with pytest.raises(ValueError, match="Mask positions"):
        native.build_tile_flip_csr_masks(strings, strings, masks, positions, 1)


def test_native_mask_probe_matches_csr_for_all_ones_key():
    """exists_only mask probe matches full CSR construction even for the UINT64_MAX sentinel key."""
    native = pytest.importorskip("fulqrum.gpu.distributed.tile_build")
    maximum = (1 << 64) - 1
    bra = np.array([maximum - 3], dtype=np.uint64)
    masks = np.array([3], dtype=np.uint64)
    positions = np.array([[0, 1, 0, 0]], dtype=np.uint8)

    for keys, want in [([], False), ([7], False), ([7, maximum], True)]:
        src = np.array(keys, dtype=np.uint64)
        probe = native.build_tile_flip_csr_masks(
            bra, src, masks, None, 1, exists_only=True
        )
        csr = native.build_tile_flip_csr_masks(bra, src, masks, positions, 1)
        assert probe == bool(csr[0][-1]) == want


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.skipif(not gpu_available(), reason="CUDA device required")
def test_gpu_csr_matches_native_across_chunks_and_warp_tails(words):
    """GPU dense CSR discovery matches native CPU builder across chunk boundaries and partial warps."""
    native = pytest.importorskip("fulqrum.gpu.distributed.tile_build")
    from fulqrum.gpu.distributed.tile_discovery import _gpu_csr_pair

    rng = np.random.default_rng(234)
    keys = rng.integers(0, 256, size=(140, words), dtype=np.uint64)

    if words == 1:
        keys = keys[:, 0]
    else:
        keys[:, 1] <<= np.uint64(56)

    bra, src = keys[:39], keys[39:]

    got = _gpu_csr_pair(bra, src, chunk_edges=65)

    for bits, table in zip((2, 4), got):
        build = (
            native.build_tile_flip_csr_dense
            if words == 1
            else native.build_tile_flip_csr_dense_words
        )
        expected = build(bra, src, bits, 1)
        for actual, reference in zip(table, expected):
            np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("indexed_doubles", [True, False])
@pytest.mark.parametrize("fixed_weight", [True, False])
@pytest.mark.skipif(not gpu_available(), reason="CUDA device required")
def test_indexed_csr_matches_native_mask_order(indexed_doubles, fixed_weight):
    """GPU indexed-mask CSR preserves exact native mask order, including UINT64_MAX keys."""
    from itertools import combinations

    from fulqrum.gpu.distributed.tile_discovery import (
        _build_tile_flip_csr_hybrid,
        _gpu_csr_pair,
    )

    rng = np.random.default_rng(7)
    src = np.array(
        [sum(1 << bit for bit in group) for group in combinations(range(14), 5)],
        dtype=np.uint64,
    )

    if not fixed_weight:
        src[0] = np.iinfo(np.uint64).max

    rng.shuffle(src)
    bra = src[::29].copy()
    bra[0] = np.uint64((1 << 64) - 4)
    masks = []

    for bits in (2, 4):
        selected = [
            (np.uint64(sum(1 << bit for bit in group)), group)
            for group in combinations(range(14), bits)
        ]
        masks.append(selected[:93][::-1] if bits == 2 or indexed_doubles else [])

    actual = _gpu_csr_pair(bra, src, *masks, chunk_edges=117)

    for bits, flips, table in zip((2, 4), masks, actual):
        expected = _build_tile_flip_csr_hybrid(bra, src, flips, bits)
        for got, want in zip(table, expected):
            np.testing.assert_array_equal(got, want)


def test_linear_retile_matches_comparison_sort():
    """Linear-time int32 retiling matches the int64 comparison-sort fallback bit-for-bit."""
    from fulqrum.gpu.distributed.aabb_lbg import retile
    from fulqrum.gpu.distributed.aabb_parents import clique_edge_group_plan

    rows = np.arange(12001, dtype=np.int64)
    ids = (rows * 31) % 517
    words = (ids.astype(np.uint64) << np.uint64(32)) | rows.astype(np.uint64)
    words[::3] |= np.uint64(1 << 63)
    plan = clique_edge_group_plan(words, rows, len(rows), 64)
    pointers = [plan[key] for key in ("group_ptr", "group_bpid", "tile_group_ptr")]

    expected = retile(plan["words"], *(ptr.astype(np.int64) for ptr in pointers), 64)
    actual = retile(plan["words"], *pointers, 64)

    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)


def test_sell_scatter_checks_slice_capacity_and_payload():
    """scatter_sell raises ValueError when slice capacity or payload length is insufficient."""
    from fulqrum.gpu.distributed.tile_tables import scatter_sell

    ptr = np.array([0, 2], np.int64)

    with pytest.raises(ValueError, match="slice"):
        scatter_sell(ptr, np.array([0, 32], np.int64), np.ones(2), 32)

    with pytest.raises(ValueError, match="payload"):
        scatter_sell(ptr, np.array([0, 64], np.int64), np.ones(1), 32)


@pytest.mark.parametrize("dummy_len", [0, 1])
@pytest.mark.parametrize("words", [1, 2])
def test_zero_edge_alpha_tables_handle_dummy_and_empty_payloads(dummy_len, words):
    """Zero-edge alpha/beta tables build empty SELL arrays cleanly for both empty and 1-element dummy payloads."""
    ptr = np.zeros(len(ROWS) + 1, dtype=np.int64)
    singles = (
        ptr,
        np.zeros(dummy_len, dtype=np.int32),
        np.zeros(dummy_len, dtype=np.uint8),
        np.zeros(dummy_len, dtype=np.uint8),
    )
    doubles = (
        ptr,
        np.zeros(dummy_len, dtype=np.int32),
        np.zeros(dummy_len, dtype=np.uint8),
        np.zeros(dummy_len, dtype=np.uint8),
        np.zeros(dummy_len, dtype=np.uint8),
        np.zeros(dummy_len, dtype=np.uint8),
    )
    row_alpha = ROWS if words == 1 else np.column_stack([ROWS, np.zeros_like(ROWS)])

    apid, asign = _alpha2_apid_asign(ptr, singles[2], singles[3], row_alpha, 4)
    assert apid.shape == (0,) and apid.dtype == np.int32
    assert asign.shape == (0,) and asign.dtype == np.int8

    alpha = alpha_tables(singles, doubles, row_alpha, _options(factored=True))
    assert alpha.apid.shape == (0,) and alpha.apid.dtype == np.int32
    assert alpha.asign.shape == (0,) and alpha.asign.dtype == np.int8
    assert alpha.singles_sell.pack.shape == (0,)
    assert alpha.singles_sell.pack.dtype == np.uint64
    np.testing.assert_array_equal(alpha.singles_sell.off, [0, 0])
    np.testing.assert_array_equal(
        alpha.singles_sell.length, np.zeros(len(ROWS), dtype=np.int32)
    )
    assert alpha.doubles_sell.j.shape == (0,)
    np.testing.assert_array_equal(alpha.doubles_sell.off, [0, 0])
    np.testing.assert_array_equal(
        alpha.doubles_sell.length, np.zeros(len(ROWS), dtype=np.int32)
    )

    beta = beta_tables(singles, doubles)
    sources = SourceTables(alpha, beta)
    assert sources.arm_cache_lengths(True, True, False, True) == ArmCacheLengths(
        dummy_len, dummy_len, dummy_len, dummy_len
    )
    assert sources.arm_cache_lengths(True, True, True, True) == ArmCacheLengths(
        0, dummy_len, dummy_len, dummy_len
    )


def test_alpha2_sell_ignores_unused_tail_and_validates_active_edges():
    """_alpha2_sell ignores dummy entries beyond nnz=0 while rejecting invalid pair-id, asign, or short payloads on active edges."""
    empty_ptr = np.zeros(4, dtype=np.int64)
    off, length, pack = _alpha2_sell(
        empty_ptr,
        np.zeros(1, dtype=np.int32),
        np.array([-1], dtype=np.int32),
        np.array([0], dtype=np.int8),
    )
    assert pack.shape == (0,)
    np.testing.assert_array_equal(off, [0, 0])
    np.testing.assert_array_equal(length, [0, 0, 0])

    one_ptr = np.array([0, 1, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="pair-id"):
        _alpha2_sell(
            one_ptr,
            np.array([0], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            np.array([1], dtype=np.int8),
        )

    with pytest.raises(ValueError, match="asign"):
        _alpha2_sell(
            one_ptr,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int8),
        )

    with pytest.raises(ValueError, match="payload"):
        _alpha2_sell(
            one_ptr,
            np.array([0], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int8),
        )
