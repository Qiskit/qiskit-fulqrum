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

"""GPU tests of the clique finder against a brute-force enumeration of the connected pairs."""

import numpy as np
import pytest

from fulqrum.test.full_strs_cases import (
    CASES,
    LARGEST_CASE,
    WIDE_CASES,
    clique_pairs,
    clustered_case,
    connected_pairs,
    found_cliques,
    hermitian_operator,
    make_case,
)
from fulqrum.test.gpu_support import requires_gpu
from fulqrum.test.test_full_strs_two_words import cpu_reference

# The mixed class of the line layouts needs the union kind on the alpha side.
LINES_KIND_PAIRS = [("union", "intersection"), ("union", "union")]
KIND_PAIRS = [
    ("intersection", "intersection"),
    ("intersection", "union"),
    ("union", "intersection"),
    ("union", "union"),
]


def finder_input(case, kinds=(None, None), classes=None):
    """Return the ``BitmapIndex`` of a case from the rank-local index builder, and its
    keys in row order.

    ``classes`` names the parent tables to build; None builds all four.
    """
    from fulqrum.gpu.full_strs.lines import (
        local_index,  # noqa: PLC0415
        local_rows,  # noqa: PLC0415
    )

    op, keys = make_case(case)
    keys = np.unique(keys, axis=0)
    words = keys.shape[1] // 2
    strings, ids = [], []
    for spin in range(2):
        unique, inverse = np.unique(keys[:, spin * words : (spin + 1) * words], axis=0, return_inverse=True)
        strings.append(unique)
        ids.append(inverse.ravel())
    rows = local_rows(ids[0], ids[1])
    index, held = local_index(strings, rows, op.width // 2, *kinds, classes=classes)
    mask = np.uint64(0xFFFFFFFF)
    alpha, beta = rows.dets >> np.uint64(32), rows.dets & mask
    row_keys = np.hstack((held[0][alpha.astype(np.int64)], held[1][beta.astype(np.int64)]))

    return index, row_keys, words


def sizes(cliques):
    return [len(clique) for clique in cliques]


def same_pairs(found, want):
    assert len(found) == len(want)
    assert np.array_equal(found, want) if len(want) else True


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scratch_bytes", [1, 1 << 14, 1 << 27])
@pytest.mark.parametrize("kinds", [(None, None), *KIND_PAIRS])
@pytest.mark.parametrize("case", [*CASES, *WIDE_CASES])
def test_the_cliques_connect_every_connected_pair_exactly_once(case, kinds, scratch_bytes):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, keys, words = finder_input(case, kinds)
    finder = CliqueFinder(index, scratch_bytes)
    cliques = found_cliques(finder)
    got = clique_pairs(cliques, keys, words)
    want = connected_pairs(keys, words)
    for cls in range(5):
        same_pairs(got[cls], want[cls])
    assert finder.num_cliques == sum(len(g) for g in cliques)
    assert finder.num_members == sum(len(g) for rows in cliques for g in rows)


@requires_gpu
@pytest.mark.gpu
def test_the_pair_check_rejects_a_duplicated_pair_and_a_dropped_member():
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, keys, words = finder_input("half_filled")
    cliques = found_cliques(CliqueFinder(index, 1 << 14))
    want = connected_pairs(keys, words)
    cls = next(c for c in range(5) if len(want[c]))
    duplicated = [list(g) for g in cliques]
    duplicated[cls].append(duplicated[cls][0])
    got = clique_pairs(duplicated, keys, words)
    with pytest.raises(AssertionError):
        same_pairs(got[cls], want[cls])
    dropped = [list(g) for g in cliques]
    biggest = max(range(len(dropped[cls])), key=lambda k: len(dropped[cls][k]))
    dropped[cls][biggest] = dropped[cls][biggest][:-1]
    got = clique_pairs(dropped, keys, words)
    with pytest.raises(AssertionError):
        same_pairs(got[cls], want[cls])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [(0, 1), (2, 3), (4,), (1, 2), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("case", [*CASES, WIDE_CASES[0]])
def test_the_finder_finds_only_the_selected_classes(case, classes):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, _keys, _words = finder_input(case)
    everything = found_cliques(CliqueFinder(index, 1 << 14))
    finder = CliqueFinder(index, 1 << 14, classes=classes)
    found = found_cliques(finder)
    for cls in range(5):
        assert (sorted(found[cls]) == sorted(everything[cls])) if cls in classes else not found[cls]
    assert finder.num_cliques == sum(len(everything[cls]) for cls in classes)


def tables_needed(classes):
    """Return the parent tables a finder of ``classes`` reads: the mixed class reads
    both single tables."""
    return tuple(
        sorted(
            {cls for cls in classes if cls < 4} | ({0, 2} if 4 in classes else set())
        )
    )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [(0, 1), (2, 3), (4,), (1, 2), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("kinds", LINES_KIND_PAIRS)
@pytest.mark.parametrize("case", [*CASES, WIDE_CASES[0]])
def test_a_finder_on_an_index_built_for_its_classes_finds_the_same_cliques(
    case, kinds, classes
):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    full, _keys, _words = finder_input(case, kinds)
    masked, _keys, _words = finder_input(case, kinds, classes=tables_needed(classes))
    assert masked.built_classes == tables_needed(classes)
    want = CliqueFinder(full, 1 << 14, classes=classes)
    got = CliqueFinder(masked, 1 << 14, classes=classes)
    found, expected = found_cliques(got), found_cliques(want)
    for cls in range(5):
        assert sorted(found[cls]) == sorted(expected[cls])
    assert got.num_cliques == want.num_cliques
    assert got.num_members == want.num_members
    for cls in tables_needed(classes):
        for name in ("string_start", "strings", "orbitals", "word_start", "cell_start"):
            assert np.array_equal(
                got._arrays[cls, name].get(), want._arrays[cls, name].get()
            )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [(0, 1), (2, 3), (4,), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("kinds", LINES_KIND_PAIRS)
@pytest.mark.parametrize("case", [*CASES, WIDE_CASES[0]])
def test_the_upload_bytes_equal_the_bytes_the_finder_uploads(case, kinds, classes):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, _keys, _words = finder_input(case, kinds, classes=tables_needed(classes))
    parts = CliqueFinder.upload_bytes(index, classes)
    finder = CliqueFinder(index, 1 << 14, classes=classes)

    assert set(parts) == {"bitmaps", *tables_needed(classes)}
    assert sum(parts.values()) == sum(array.nbytes for array in finder._arrays.values())
    assert parts["bitmaps"] == sum(
        array.nbytes for key, array in finder._arrays.items() if isinstance(key, str)
    )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [(0, 1), (2, 3), (4,), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("kinds", LINES_KIND_PAIRS)
@pytest.mark.parametrize("case", [*CASES, WIDE_CASES[0]])
def test_the_constructor_holds_the_uploads_and_the_count_arrays_at_its_peak(
    case, kinds, classes
):
    import cupy  # noqa: PLC0415
    from cupy.cuda import memory_hook  # noqa: PLC0415

    from fulqrum.gpu.full_strs.cliques import CliqueFinder, Scratch  # noqa: PLC0415

    class Peak(memory_hook.MemoryHook):
        name = "peak"

        def __init__(self):
            self.live, self.peak, self.sizes = 0, 0, {}

        def malloc_postprocess(self, **kwargs):
            self.live += kwargs["mem_size"]
            self.sizes[kwargs["mem_ptr"]] = kwargs["mem_size"]
            self.peak = max(self.peak, self.live)

        def free_postprocess(self, **kwargs):
            self.live -= self.sizes.pop(kwargs["mem_ptr"], 0)

    index, _keys, _words = finder_input(case, kinds, classes=tables_needed(classes))
    scratch = Scratch()
    CliqueFinder(index, 1 << 14, classes=classes, scratch=scratch)
    cupy.get_default_memory_pool().free_all_blocks()
    hook = Peak()
    with hook:
        CliqueFinder(index, 1 << 14, classes=classes, scratch=scratch)
    modelled = sum(
        CliqueFinder.upload_bytes(index, classes).values()
    ) + CliqueFinder.count_bytes(index, classes)

    # The pool rounds each block up to 512 bytes; the constructor also makes a few small
    # arrays.
    assert modelled + 256 * 512 >= hook.peak
    assert hook.peak + 256 * 512 >= modelled


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "built, classes",
    [
        ((0, 1), (2,)),
        ((0, 1), (3,)),
        ((2, 3), (0,)),
        ((0, 1), (4,)),
        ((0, 3), (4,)),
        ((1, 2), (4,)),
    ],
)
def test_a_finder_refuses_a_class_whose_table_was_not_built(built, classes):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, _keys, _words = finder_input(next(iter(CASES)), classes=built)
    with pytest.raises(IndexError, match="was not built"):
        CliqueFinder(index, classes=classes)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", ["half_filled", "unequal_spins", "few_electrons", "full_alpha", "large_cliques"])
def test_the_mixed_parent_pairs_count_the_pairs_of_one_alpha_and_one_beta_move(case):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, keys, words = finder_input(case)
    cliques, members, pairs = CliqueFinder(index, 1 << 14, classes=(4,)).parent_counts(
        4
    )
    assert int(pairs.sum()) == 2 * len(connected_pairs(keys, words)[4])
    assert pairs.dtype == np.int64 and cliques.shape == members.shape == pairs.shape
    assert np.all(pairs >= 0)


@requires_gpu
@pytest.mark.gpu
def test_the_finder_refuses_unknown_classes():
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, _keys, _words = finder_input(next(iter(CASES)))
    for classes in ((), (5,), (-1,)):
        with pytest.raises(ValueError, match="classes must be indices"):
            CliqueFinder(index, classes=classes)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("size", [2, 3, 8])
@pytest.mark.parametrize("case", CASES)
def test_ranks_split_the_cliques(case, size):
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    index, keys, words = finder_input(case)
    cliques = [[] for _ in range(5)]
    for rank in range(size):
        found = found_cliques(CliqueFinder(index, 1 << 14, rank, size))
        for cls in range(5):
            cliques[cls] += found[cls]
    got = clique_pairs(cliques, keys, words)
    want = connected_pairs(keys, words)
    for cls in range(5):
        same_pairs(got[cls], want[cls])


@requires_gpu
@pytest.mark.gpu
def test_cases_reach_every_clique_size_branch_and_the_two_word_search():
    from fulqrum.gpu.full_strs.cliques import CliqueFinder  # noqa: PLC0415

    large = sizes(found_cliques(CliqueFinder(finder_input("large_cliques")[0], 1 << 27))[1])
    assert max(large) >= 256
    huge = sizes(
        found_cliques(CliqueFinder(finder_input("huge_cliques")[0], 1 << 27))[1]
    )
    assert max(huge) > 1024
    middle = sizes(found_cliques(CliqueFinder(finder_input("half_filled")[0], 1 << 27))[1])
    assert any(4 < size < 256 for size in large + middle)
    for case in (*WIDE_CASES[1:], LARGEST_CASE):
        assert CliqueFinder(finder_input(case)[0])._wide_orbitals
    assert not CliqueFinder(finder_input("huge_cliques")[0])._wide_orbitals


def check_matvec(op, keys, norb, options):
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    ham = FullStrsGPUHamiltonian(op, keys, engine="general", _options=options)
    order = np.lexsort(ham.keys.T)
    reference = cpu_reference(op, ham.keys[order], norb)
    x = np.random.default_rng(8).normal(size=ham.n_local)
    expected = reference.matvec(x[order])
    for _ in range(2):
        y = ham.matvec(x)[order]
        assert np.max(np.abs(y - expected)) <= 1e-12 * np.max(np.abs(expected))
    np.testing.assert_allclose(
        ham.diag_local[order], np.asarray(reference.diagonal_vector()).real, rtol=0, atol=1e-12
    )

    return ham


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kinds", LINES_KIND_PAIRS)
@pytest.mark.parametrize("case", [*CASES, *WIDE_CASES, LARGEST_CASE])
def test_matvec_equals_the_core_hamiltonian(case, kinds):
    op, keys = make_case(case)
    options = dict(zip(("alpha_kind", "beta_kind"), kinds))
    check_matvec(op, keys, op.width // 2, options)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kinds", LINES_KIND_PAIRS)
def test_matvec_of_an_operator_without_orbital_symmetry(kinds):
    norb, keys = clustered_case(11, 7, 4, 3)
    options = dict(zip(("alpha_kind", "beta_kind"), kinds))
    check_matvec(hermitian_operator(norb, 12), keys, norb, options)
