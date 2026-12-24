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

"""Tests of the whole-line placement."""

import itertools
import os

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.gpu.full_strs.lines import (
    equal_cut,
    local_rows,
    line_owners,
    line_violations,
    place,
    transpose_plan,
    tree_order,
)

ORACLE = os.environ.get("FQ_TEST_REAL_ORACLE", "")
NUM_ORBITALS = 12
ELECTRONS = 4


def all_strings():
    return np.array(
        [
            sum(1 << o for o in occupied)
            for occupied in itertools.combinations(range(NUM_ORBITALS), ELECTRONS)
        ],
        dtype=np.uint64,
    )


def make_keys(num_dets, seed):
    """Return random determinants as ``(n, 2)`` keys; every string appears."""
    rng = np.random.default_rng(seed)
    strings = all_strings()
    alpha = rng.choice(strings.size, size=num_dets)
    beta = rng.choice(strings.size, size=num_dets)
    pairs = np.unique(np.column_stack((alpha, beta)), axis=0)
    extra = np.column_stack((np.arange(strings.size), rng.permutation(strings.size)))
    pairs = np.unique(np.concatenate((pairs, extra)), axis=0)

    return np.column_stack((strings[pairs[:, 0]], strings[pairs[:, 1]]))


def reference_tree_owner(strings, counts, size, num_orbitals):
    n = int(counts.sum())
    bits = ((strings[:, None] >> np.arange(num_orbitals, dtype=np.uint64)) & np.uint64(1)).astype(np.int64)
    occupation = (bits * counts[:, None]).sum(0) / n
    tree = np.argsort(np.abs(occupation - 0.5), kind="stable")
    key = sum(bits[:, o].astype(np.uint64) << np.uint64(num_orbitals - 1 - i) for i, o in enumerate(tree))
    order = np.argsort(key, kind="stable")
    c = counts[order]
    middle = np.cumsum(c) - c / 2.0
    owner = np.empty(strings.size, np.int32)
    owner[order] = np.minimum((middle * size / n).astype(np.int64), size - 1)

    return owner


@pytest.mark.parametrize("size", [1, 2, 7, 64])
def test_tree_owners_equal_the_reference(size):
    rng = np.random.default_rng(size)
    strings = all_strings()
    counts = rng.integers(1, 400, size=strings.size).astype(np.int64)
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS)
    assert np.array_equal(owners, reference_tree_owner(strings, counts, size, NUM_ORBITALS))
    assert np.array_equal(
        owners, line_owners(strings[:, None], counts, size, NUM_ORBITALS)[0]
    )


def test_cut_points_and_a_custom_cut():
    starts = equal_cut(np.full(10, 3), 5)
    assert starts.tolist() == [0, 2, 4, 6, 8, 10]
    strings = all_strings()
    counts = np.ones(strings.size, dtype=np.int64)
    seen = []

    def halves(weights, size):
        seen.append(weights.size)
        return np.array([0, weights.size // 3, weights.size])

    owners, _ = line_owners(strings, counts, 2, NUM_ORBITALS, cut=halves)
    assert seen == [strings.size]
    assert np.bincount(owners).tolist() == [strings.size // 3, strings.size - strings.size // 3]


def test_the_most_undecided_orbital_splits_first():
    # The strings of 3 orbitals; orbital 1 is occupied in exactly half, the others in none or all.
    strings = np.array([0b011, 0b111, 0b001, 0b101], dtype=np.uint64)
    counts = np.ones(4, dtype=np.int64)
    order = tree_order(strings, counts, 3)
    assert order.tolist() == [2, 3, 0, 1]


def test_violations_name_hubs_and_small_spins():
    counts = np.array([1000] + [1] * 100, dtype=np.int64)
    found = line_violations(counts, 4)
    assert [item[:3] for item in found] == [("hub", 0, 1000)]
    assert line_violations(np.ones(3, dtype=np.int64), 4)[0][0] == "few_strings"
    assert line_violations(np.ones(4, dtype=np.int64), 4) == []


def test_one_rank_has_no_violations_whatever_the_counts():
    assert line_violations(np.array([1000] + [1] * 100, dtype=np.int64), 1) == []
    assert line_violations(np.ones(3, dtype=np.int64), 1) == []


@pytest.mark.parametrize("size", [8, 16])
def test_the_largest_rank_exceeds_the_mean_by_less_than_one_line(size):
    counts = np.random.default_rng(1).integers(1, 50, size=500).astype(np.int64)
    owners, _ = line_owners(np.arange(500, dtype=np.uint64), counts, size, 9, order="given")
    own = np.bincount(owners, weights=counts, minlength=size)
    assert own.max() <= counts.sum() / size + counts.max()


@pytest.mark.skipif(not os.path.isdir(ORACLE), reason="set FQ_TEST_REAL_ORACLE to the directory of the real 1B owner maps")
@pytest.mark.parametrize("size", [64, 256])
def test_owners_equal_the_real_list_maps(size):
    strings = np.fromfile(f"{ORACLE}/strings.bin", dtype=np.uint64)
    counts = np.fromfile(f"{ORACLE}/cnt.bin", dtype=np.int64)
    maps = np.fromfile(f"{ORACLE}/owners.bin", dtype=np.int32).reshape(-1, strings.size)
    names = [line.split() for line in open(f"{ORACLE}/configs.txt")]
    expected = maps[names.index(["tree", str(size)])]
    owners, _ = line_owners(strings, counts, size, 36)
    assert np.array_equal(owners, expected)


def run_place(keys, size, blocks=1):
    parts = np.array_split(keys[np.random.default_rng(5).permutation(len(keys))], size)
    # Each rank also gets keys of other ranks.
    parts = [np.concatenate((part, keys[rank::11])) for rank, part in enumerate(parts)]

    return run_ranks(
        LocalComm.create(size, timeout=300.0),
        lambda comm: place(comm, parts[comm.Get_rank()], NUM_ORBITALS, blocks=blocks),
    )


def packed(alpha, beta):
    return (alpha.astype(np.uint64) << np.uint64(32)) | beta.astype(np.uint64)


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_the_layouts_partition_the_determinants(size):
    keys = make_keys(20_000, 3)
    placed = run_place(keys, size)
    every = np.sort(np.concatenate([packed(*p.dets_alpha_line) for p in placed]))
    assert np.array_equal(every, np.sort(np.concatenate([packed(*p.dets_beta_line) for p in placed])))
    assert len(every) == len(np.unique(every)) == placed[0].num_rows == len(np.unique(keys, axis=0))
    for rank, p in enumerate(placed):
        assert np.all(p.owners[0][p.dets_alpha_line[0]] == rank)
        assert np.all(p.owners[1][p.dets_beta_line[1]] == rank)
        assert np.array_equal(p.owners[0], placed[0].owners[0])
        assert np.array_equal(p.counts[1], placed[0].counts[1])


@pytest.mark.parametrize("size, blocks", [(2, 1), (3, 1), (5, 1), (2, 3), (3, 2), (5, 4)])
def test_the_transposes_move_every_element_to_its_row(size, blocks):
    placed = run_place(make_keys(20_000, 4), size, blocks)
    value = {}
    for rank, p in enumerate(placed):
        for a, b in zip(*p.dets_alpha_line):
            value[(int(a), int(b))] = len(value) + 1
    x_alpha_line = []
    for p in placed:
        x = np.zeros(len(p.dets_alpha_line[0]))
        x[p.rows_alpha_line.row] = [
            value[(int(a), int(b))] for a, b in zip(*p.dets_alpha_line)
        ]
        x_alpha_line.append(x)

    sent = [x_alpha_line[r][p.plan.pack] for r, p in enumerate(placed)]
    for q, p in enumerate(placed):
        assert p.plan.num_blocks == blocks
        alpha_in_beta_line, beta_in_beta_line = p.dets_beta_line
        block_of = np.zeros(len(beta_in_beta_line), dtype=np.int64)
        for block, rows in enumerate(p.blocks_beta_line):
            if rows is not None:
                block_of[
                    np.flatnonzero(np.isin(beta_in_beta_line, rows.beta_strings))
                ] = block
        for block, rows in enumerate(p.blocks_beta_line):
            chunks = []
            for s, other in enumerate(placed):
                first = other.plan.send_displs[block][q]
                count = other.plan.send_counts[block][q]
                chunks.append(sent[s][first : first + count])
                assert count == p.plan.recv_counts[block][s]
            if rows is None:
                assert not sum(len(c) for c in chunks)
                continue
            first = p.plan.recv_displs[block][0]
            unpack = p.plan.unpack[first : first + p.plan.recv_counts[block].sum()]
            x_beta_line = np.zeros(len(rows.dets))
            x_beta_line[unpack] = np.concatenate(chunks)
            want = np.zeros_like(x_beta_line)
            mine = block_of == block
            want[rows.row] = [
                value[(int(a), int(b))]
                for a, b in zip(alpha_in_beta_line[mine], beta_in_beta_line[mine])
            ]
            assert np.array_equal(x_beta_line, want)
        assert np.array_equal(
            sorted(p.plan.pack.tolist()), list(range(len(p.dets_alpha_line[0])))
        )
        assert len(p.plan.unpack) == len(p.dets_beta_line[0])
        # Each block's beta lines are whole lines, and blocks hold consecutive lines.
        held = [rows.beta_strings for rows in p.blocks_beta_line if rows is not None]
        assert sum(len(h) for h in held) == len(np.unique(beta_in_beta_line))


def test_the_plan_needs_no_communicator():
    alpha = np.array([0, 0, 1, 1, 2])
    beta = np.array([0, 1, 0, 1, 1])
    owner = np.array([0, 0, 0], dtype=np.int32)
    rows = np.arange(5, dtype=np.int32)
    plan = transpose_plan(alpha, beta, rows, alpha, beta, rows, owner, owner, 1)
    assert plan.send_counts.tolist() == plan.recv_counts.tolist() == [[5]]
    assert plan.pack.tolist() == [0, 1, 2, 3, 4]


def test_no_rank_is_empty_when_there_are_as_many_strings_as_ranks():
    owners, found = line_owners(
        np.arange(40, dtype=np.uint64), np.array([1] * 38 + [500, 500]), 8, 9, order="given"
    )
    assert not any(item[0] == "empty_rank" for item in found)
    assert np.bincount(owners, minlength=8).min() >= 1


@pytest.mark.parametrize("num_orbitals", [72, 128])
def test_tree_order_above_64_orbitals(num_orbitals):
    rng = np.random.default_rng(num_orbitals)
    words = rng.integers(0, 1 << 62, size=(200, 2), dtype=np.uint64)
    counts = rng.integers(1, 9, size=200).astype(np.int64)
    order = tree_order(words, counts, num_orbitals)
    assert sorted(order.tolist()) == list(range(200))
    bits = np.column_stack(
        [(words[:, o // 64] >> np.uint64(o % 64)) & np.uint64(1) for o in range(num_orbitals)]
    )
    occupied = (bits * counts[:, None]).sum(0)
    first = np.argsort(np.abs(2 * occupied - counts.sum()), kind="stable")[0]
    # The most undecided orbital splits the order into a block of zeros, then a block of ones.
    column = bits[order, first]
    assert np.all(np.diff(column.astype(int)) >= 0)


def expected_local_ids(ids):
    """Return the global string ids by local id and the local id of each determinant, from numpy alone.

    Local ids go by decreasing determinant count, ties by ascending global id.
    """
    strings, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    order = np.lexsort((strings, -counts))
    rank = np.empty(strings.size, dtype=np.int64)
    rank[order] = np.arange(strings.size)

    return strings[order], counts[order], rank[inverse.ravel()]


def check_local_index(bitmaps, tables, alpha, beta, counts):
    """Assert that the views describe the determinants with local string ids ``alpha`` and ``beta``.

    ``bitmaps`` is ``bitmap_views()``, ``tables`` the four ``parent_views(cls)``, ``counts`` the determinants of each
    local string of both spins. Only decoded meaning is compared: set bits, row order and parent totals.
    """
    rows = np.arange(len(alpha))
    assert np.array_equal(np.lexsort((beta, alpha)), rows)
    values = bitmaps["alpha_words"]
    span = bitmaps["alpha_start"][alpha] + beta // 64 // 7 * 8
    slot = beta // 64 % 7
    bits = values[span + 1 + slot]
    shift = (beta % 64).astype(np.uint64)
    assert np.all(bits >> shift & np.uint64(1))
    line_of = np.repeat(np.arange(len(bitmaps["alpha_start"]) - 1), np.diff(bitmaps["alpha_start"]))
    is_prefix = (np.arange(values.size) - bitmaps["alpha_start"][line_of]) % 8 == 0
    assert np.bitwise_count(values[~is_prefix]).sum() == len(alpha)
    earlier = sum(
        np.where(k < slot, np.bitwise_count(values[np.minimum(span + 1 + k, values.size - 1)]), 0).astype(np.int64)
        for k in range(6)
    )
    below = bits & ((np.uint64(1) << shift) - np.uint64(1))
    prefix = values[span] & np.uint64(0xFFFFFFFF)
    assert np.array_equal(prefix.astype(np.int64) + earlier + np.bitwise_count(below), rows)
    at = bitmaps["beta_start"][beta] + alpha // 64
    shift = (alpha % 64).astype(np.uint64)
    assert np.all(bitmaps["beta_words"][at] >> shift & np.uint64(1))
    assert np.bitwise_count(bitmaps["beta_words"]).sum() == len(alpha)
    for spin, table in enumerate(tables):
        if table["strings"].size:
            per_parent = np.add.reduceat(counts[spin // 2][table["strings"]], table["string_start"][:-1])
            assert np.array_equal(per_parent, table["num_dets"][: len(per_parent)])


@pytest.mark.parametrize("size", [1, 3])
def test_the_local_index_decodes_to_the_determinants_of_the_rank(size):
    from fulqrum.gpu.full_strs.lines import local_index  # noqa: PLC0415

    placed = run_place(make_keys(20_000, 9), size)
    for p in placed:
        for alpha, beta in (p.dets_alpha_line, p.dets_beta_line):
            rows = local_rows(alpha, beta)
            index, held = local_index(p.strings, rows, NUM_ORBITALS)
            held_a, counts_a, local_a = expected_local_ids(alpha)
            held_b, counts_b, local_b = expected_local_ids(beta)
            assert np.array_equal(rows.alpha_strings, held_a) and np.array_equal(rows.beta_strings, held_b)
            assert np.array_equal(held[0], p.strings[0][held_a]) and np.array_equal(held[1], p.strings[1][held_b])
            order = np.lexsort((local_b, local_a))
            row = np.empty(order.size, dtype=np.int64)
            row[order] = np.arange(order.size)
            assert np.array_equal(rows.row, row)
            tables = [index.parent_views(c) for c in range(4)]
            check_local_index(index.bitmap_views(), tables, local_a[order], local_b[order], (counts_a, counts_b))


def test_the_local_index_check_rejects_a_flipped_bit_and_a_swapped_pair_of_strings():
    from fulqrum.gpu.full_strs.lines import local_index  # noqa: PLC0415

    p = run_place(make_keys(2_000, 4), 1)[0]
    alpha, beta = p.dets_alpha_line
    rows = local_rows(alpha, beta)
    index, _ = local_index(p.strings, rows, NUM_ORBITALS)
    _, counts_a, local_a = expected_local_ids(alpha)
    _, counts_b, local_b = expected_local_ids(beta)
    order = np.lexsort((local_b, local_a))
    local_a, local_b = local_a[order], local_b[order]
    tables = [index.parent_views(c) for c in range(4)]
    bitmaps = {name: np.array(view) for name, view in index.bitmap_views().items()}
    check_local_index(bitmaps, tables, local_a, local_b, (counts_a, counts_b))
    flipped = dict(bitmaps, alpha_words=bitmaps["alpha_words"].copy())
    start = int(bitmaps["alpha_start"][1])
    flipped["alpha_words"][start + 1] ^= np.uint64(1) << np.uint64(63)
    with pytest.raises(AssertionError):
        check_local_index(flipped, tables, local_a, local_b, (counts_a, counts_b))
    swapped = np.where(local_a == 0, 1, np.where(local_a == 1, 0, local_a))
    with pytest.raises(AssertionError):
        check_local_index(bitmaps, tables, swapped, local_b, (counts_a, counts_b))
