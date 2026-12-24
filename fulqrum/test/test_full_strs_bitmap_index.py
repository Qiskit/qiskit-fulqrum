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

"""The bitmap index of the determinants of a rank."""

import itertools

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks

host_module = pytest.importorskip("fulqrum.gpu.full_strs.host")


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("num_rows", [0, 1, 20_000])
def test_strings_and_ids_equal_numpy(words, num_rows):
    module = (
        host_module
        if words == 1
        else pytest.importorskip("fulqrum.gpu.full_strs.host_w2")
    )
    # Zero words and shared low words are included.
    keys = np.random.default_rng(3).integers(0, 60, size=(num_rows, 2 * words))
    keys = keys.astype(np.uint64) << np.uint64(57)
    for spin in (0, 1):
        half = keys[:, spin * words : (spin + 1) * words]
        # np.unique orders rows by their first word; strings go by their last.
        expected = np.unique(half[:, ::-1], axis=0)[:, ::-1]
        strings = module.unique_strings(keys, spin)
        assert np.array_equal(strings, expected)
        assert np.array_equal(strings[module.string_ids(strings, keys, spin)], half)
        if num_rows > 1:
            with pytest.raises(ValueError, match="not in the list"):
                module.string_ids(strings[1:], keys, spin)


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("ranks", [1, 3])
def test_may_be_product(words, ranks):
    from fulqrum.gpu.full_strs.tile_dispatch import may_be_product  # noqa: PLC0415

    if words == 2:
        pytest.importorskip("fulqrum.gpu.full_strs.host_w2")
    keys = np.zeros((35, 2 * words), dtype=np.uint64)
    pairs = np.array(list(itertools.product(range(5), range(7))))
    keys[:, [words - 1, 2 * words - 1]] = pairs

    def body(comm, rows):
        return may_be_product(comm, rows[comm.Get_rank() :: ranks], words)

    for rows, expected in ((keys, True), (keys[:-1], False)):
        found = run_ranks(
            LocalComm.create(ranks, timeout=300.0), lambda comm: body(comm, rows)
        )
        assert found == [expected] * ranks


def string_set(count, num_electrons, num_orbitals):
    """Return one spin as ``BitmapIndex`` input: strings holding the first ``num_electrons`` orbitals."""
    rng = np.random.default_rng(num_electrons)
    strings = np.array(
        [[sum(1 << int(o) for o in rng.permutation(num_orbitals)[:num_electrons])] for _ in range(count)],
        dtype=np.uint64,
    )
    strings = np.unique(strings, axis=0)
    ones = np.ones(len(strings), dtype=np.int64)

    return strings, ones, ones


@pytest.mark.parametrize(
    "alpha_electrons, beta_electrons, kinds",
    [
        (7, 3, ("union", "intersection")),
        (5, 5, ("intersection", "intersection")),
        (2, 8, ("intersection", "union")),
    ],
)
def test_the_default_kinds_use_the_smaller_side_of_each_spin(alpha_electrons, beta_electrons, kinds):
    alpha = string_set(8, alpha_electrons, 10)
    beta = string_set(8, beta_electrons, 10)
    index = host_module.BitmapIndex(alpha, beta, 10, bitmaps=False)

    assert index.kinds == kinds


def alpha_beta(words):
    """Return two spins of one-word strings widened to ``words`` words, as
    ``BitmapIndex`` input."""
    spins = []
    for electrons in (5, 4):
        strings, num_dets, num_bits = string_set(10, electrons, 9)
        wide = np.zeros((len(strings), words), dtype=np.uint64)
        wide[:, 0] = strings[:, 0]
        spins.append((wide, num_dets, num_bits))

    return spins


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("classes", [(0,), (1, 2), (2, 3), (0, 1), (0, 1, 2, 3)])
def test_a_class_mask_builds_only_the_named_tables(words, classes):
    module = (
        host_module
        if words == 1
        else pytest.importorskip("fulqrum.gpu.full_strs.host_w2")
    )
    alpha, beta = alpha_beta(words)
    full = module.BitmapIndex(alpha, beta, 9, "union", "intersection", bitmaps=False)
    masked = module.BitmapIndex(
        alpha, beta, 9, "union", "intersection", bitmaps=False, classes=classes
    )

    assert full.built_classes == (0, 1, 2, 3)
    assert masked.built_classes == tuple(sorted(classes))
    for cls in range(4):
        if cls not in classes:
            with pytest.raises(IndexError, match="was not built"):
                masked.parent_views(cls)
            continue
        want, got = full.parent_views(cls), masked.parent_views(cls)
        assert got.keys() == want.keys()
        for name in want:
            assert got[name].tobytes() == want[name].tobytes()
    assert masked.parents_per_beta == (full.parents_per_beta if 2 in classes else 0)


def test_a_class_mask_must_name_a_real_class():
    alpha, beta = alpha_beta(1)
    with pytest.raises(ValueError, match="at least one"):
        host_module.BitmapIndex(
            alpha, beta, 9, "union", "intersection", bitmaps=False, classes=()
        )
    with pytest.raises(IndexError, match="class 4"):
        host_module.BitmapIndex(
            alpha, beta, 9, "union", "intersection", bitmaps=False, classes=(4,)
        )
