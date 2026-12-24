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


"""The chunked pair-table build gives the same bytes as the build with whole-array
temporaries."""

from math import comb

import numpy as np
import pytest

from fulqrum.gpu.full_strs import operator_tables
from fulqrum.gpu.full_strs.operator_tables import (
    pair_tables,
    plane_counts,
    sector_strings,
)


def reference_quads(num_orbitals):
    rows = np.arange(num_orbitals, dtype=np.int32)[:, None]
    for size in range(2, 5):
        parts = [
            np.column_stack(
                (
                    rows[: comb(top, size - 1)],
                    np.full(comb(top, size - 1), top, np.int32),
                )
            )
            for top in range(size - 1, num_orbitals)
        ]
        rows = np.concatenate(parts) if parts else np.empty((0, size), np.int32)

    return rows


def reference_pair_tables(
    tables, kinds, num_orbitals, doubles_planes=2, mixed_planes=2
):
    """Return the tables with a full-length temporary for every step."""
    num_pairs = num_orbitals * (num_orbitals - 1) // 2
    occupied = np.array(
        [
            [string >> k & 1 for k in range(num_orbitals)]
            for string in sector_strings(tables["reference"])
        ]
    )
    values = tables["single_value"].reshape(2, num_pairs, 2)[:, :, 0]
    deltas = tables["single_delta"].reshape(2, num_pairs, 2, 2, num_orbitals)[:, :, 0]
    singles = np.concatenate(
        (
            (values + (deltas * occupied).sum(axis=(2, 3)))[:, :, None],
            (deltas * (1 - 2 * occupied)).reshape(2, num_pairs, 2 * num_orbitals),
        ),
        axis=2,
    )
    singles[np.array(kinds) == "union"] *= -1
    a, b, c, d = reference_quads(num_orbitals).T
    values = tables["double_value"].reshape(2, -1, 3)
    doubles = np.zeros((2, num_pairs, num_pairs))
    for slot, (p, q, r, s) in enumerate(((a, b, c, d), (a, c, b, d), (a, d, b, c))):
        one, other = q * (q - 1) // 2 + p, s * (s - 1) // 2 + r
        doubles[:, one, other] = doubles[:, other, one] = values[:, :, slot]
    values = tables["mixed_value"].reshape(num_pairs, num_pairs, 2)
    planes = [0] if mixed_planes == 1 else [0, 1]
    if kinds[0] != kinds[1]:
        planes.reverse()
    mixed = np.empty((len(planes), num_pairs, num_pairs))
    for out, plane in zip(mixed, planes):
        np.multiply(values[:, :, plane].T, 1 if kinds[0] == kinds[1] else -1, out=out)

    return singles, doubles[:doubles_planes], mixed


def random_tables(m, equal, seed=0, same_doubles=False):
    num_pairs = m * (m - 1) // 2
    quads = comb(m, 4)
    rng = np.random.default_rng(seed)
    mixed = rng.standard_normal((num_pairs, num_pairs, 2))
    if equal:
        mixed[:, :, 1] = mixed[:, :, 0]
    doubles = rng.standard_normal((2, quads, 3))
    if same_doubles:
        doubles[1] = doubles[0]

    return {
        "reference": np.array(
            ([(1 << min(m // 2, 64)) - 1] + [0] * ((m + 63) // 64 - 1)) * 2,
            dtype=np.uint64,
        ),
        "single_value": rng.standard_normal(2 * num_pairs * 2),
        "single_delta": rng.standard_normal(2 * num_pairs * 2 * 2 * m),
        "double_value": doubles.reshape(-1),
        "mixed_value": mixed.reshape(-1),
    }


def assert_same_bytes(got, want):
    assert len(got[1]) == len(want[1]) and len(got[2]) == len(want[2])
    for new, old in zip(got, want):
        assert new.shape == old.shape and new.dtype == old.dtype
        assert new.tobytes() == old.tobytes()


KINDS = [
    ("union", "union"),
    ("union", "intersection"),
    ("intersection", "union"),
    ("intersection", "intersection"),
]
COUNTS = [(1, 1), (1, 2), (2, 1), (2, 2)]


@pytest.mark.parametrize("m", [4, 5, 8, 16, 36, 64])
@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("kinds", KINDS)
def test_the_tables_equal_the_whole_array_build_byte_for_byte(m, counts, kinds):
    tables = random_tables(m, counts[1] == 1)

    assert_same_bytes(
        pair_tables(tables, kinds, m, *counts),
        reference_pair_tables(tables, kinds, m, *counts),
    )


@pytest.mark.parametrize("m", [8, 16, 23])
@pytest.mark.parametrize("counts", COUNTS)
def test_small_chunks_give_the_same_bytes(m, counts, monkeypatch):
    tables = random_tables(m, counts[1] == 1)
    want = reference_pair_tables(tables, KINDS[1], m, *counts)
    monkeypatch.setattr(operator_tables, "QUAD_CHUNK", 7)
    monkeypatch.setattr(operator_tables, "MIXED_BLOCK_ROWS", 5)

    assert_same_bytes(pair_tables(tables, KINDS[1], m, *counts), want)


def test_the_tables_equal_the_whole_array_build_at_128_orbitals():
    tables = random_tables(128, True, same_doubles=True)

    assert_same_bytes(
        pair_tables(tables, KINDS[1], 128, 1, 1),
        reference_pair_tables(tables, KINDS[1], 128, 1, 1),
    )


def test_one_plane_of_the_doubles_is_the_first_plane_of_two():
    tables = random_tables(12, True, same_doubles=True)
    one = pair_tables(tables, KINDS[0], 12, 1, 1)
    two = pair_tables(tables, KINDS[0], 12, 2, 1)

    assert one[1].shape[0] == 1 and two[1].shape[0] == 2
    assert one[1][0].tobytes() == two[1][0].tobytes() == two[1][1].tobytes()


@pytest.mark.parametrize("m", [4, 9, 30])
def test_the_blocks_cover_the_sets_of_four_in_rank_order(m, monkeypatch):
    monkeypatch.setattr(operator_tables, "QUAD_CHUNK", 11)
    blocks = list(operator_tables.quad_blocks(m))
    got = np.concatenate([np.column_stack(rows[1:]) for rows in blocks])

    assert np.array_equal(got, reference_quads(m))
    assert [rows[0] for rows in blocks] == np.cumsum(
        [0] + [len(rows[1]) for rows in blocks[:-1]]
    ).tolist()


def test_equal_planes_give_one_plane_for_both_tables():
    assert plane_counts(random_tables(10, True, same_doubles=True)) == (1, 1)


def test_different_planes_give_two_planes():
    assert plane_counts(random_tables(10, False)) == (2, 2)
    assert plane_counts(random_tables(10, True)) == (2, 1)
    assert plane_counts(random_tables(10, False, same_doubles=True)) == (1, 2)


@pytest.mark.parametrize("name", ["double_value", "mixed_value"])
@pytest.mark.parametrize("position", [0, -1, 400])
def test_a_change_of_one_last_bit_gives_two_planes(name, position):
    tables = random_tables(10, True, same_doubles=True)
    values = (
        tables[name].reshape(2, -1)
        if name == "double_value"
        else tables[name].reshape(-1, 2).T.copy()
    )
    values[1, position] = np.nextafter(values[1, position], np.inf)
    tables[name] = (
        values.reshape(-1) if name == "double_value" else values.T.reshape(-1)
    )
    want = (2, 1) if name == "double_value" else (1, 2)

    assert plane_counts(tables) == want


@pytest.mark.parametrize("name", ["double_value", "mixed_value"])
def test_a_tolerance_is_not_used(name):
    tables = random_tables(10, True, same_doubles=True)
    values = (
        tables[name].reshape(2, -1)
        if name == "double_value"
        else tables[name].reshape(-1, 2).T.copy()
    )
    values[1] *= 1 + 1e-15
    tables[name] = (
        values.reshape(-1) if name == "double_value" else values.T.reshape(-1)
    )

    assert plane_counts(tables)[0 if name == "double_value" else 1] == 2


@pytest.mark.parametrize("name", ["double_value", "mixed_value"])
@pytest.mark.parametrize("where", ["both", "first", "second"])
def test_a_nan_gives_two_planes(name, where):
    tables = random_tables(10, True, same_doubles=True)
    values = (
        tables[name].reshape(2, -1)
        if name == "double_value"
        else tables[name].reshape(-1, 2).T.copy()
    )
    for plane in {"both": (0, 1), "first": (0,), "second": (1,)}[where]:
        values[plane, 5] = np.nan
    tables[name] = (
        values.reshape(-1) if name == "double_value" else values.T.reshape(-1)
    )

    assert plane_counts(tables)[0 if name == "double_value" else 1] == 2


@pytest.mark.parametrize("name", ["double_value", "mixed_value"])
def test_zero_and_minus_zero_give_two_planes(name):
    tables = random_tables(10, True, same_doubles=True)
    values = (
        tables[name].reshape(2, -1)
        if name == "double_value"
        else tables[name].reshape(-1, 2).T.copy()
    )
    values[0, 3], values[1, 3] = 0.0, -0.0
    tables[name] = (
        values.reshape(-1) if name == "double_value" else values.T.reshape(-1)
    )

    assert plane_counts(tables)[0 if name == "double_value" else 1] == 2


def test_the_detector_looks_at_every_chunk(monkeypatch):
    monkeypatch.setattr(operator_tables, "COMPARE_ELEMENTS", 7)
    tables = random_tables(10, True, same_doubles=True)
    values = tables["double_value"].reshape(2, -1)
    values[1, -1] = np.nextafter(values[1, -1], np.inf)

    assert plane_counts(tables) == (2, 1)
