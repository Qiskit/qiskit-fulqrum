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

"""Tests comparing the bitmap group index against the stored group index."""

import itertools

import numpy as np
import pytest

from fulqrum import FermionicOperator
from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.test.test_full_strs_coefficients import random_operator
from fulqrum.test.test_full_strs_gpu import KIND_PAIRS, requires_gpu
from fulqrum.test.test_full_strs_matvec import clustered_keys

distribute_dets = pytest.importorskip(
    "fulqrum.gpu.full_strs.bitmap_rows"
).distribute_dets
host_module = pytest.importorskip("fulqrum.gpu.full_strs.host")
host_words = pytest.importorskip("fulqrum.gpu.full_strs.host_words")


def all_strings(norb, electrons):
    """Return every string with the given number of electrons."""
    return [
        sum(1 << k for k in occupied)
        for occupied in itertools.combinations(range(norb), electrons)
    ]


def clustered_case(seed, norb, num_alpha, num_beta):
    keys = clustered_keys(
        np.random.default_rng(seed), norb, num_alpha, num_beta, 3000, 60
    )
    return norb, np.unique(keys, axis=0)


def few_electron_case(norb, betas, share=1.0):
    """Return two alpha electrons on many orbitals, with the given beta strings."""
    keys = np.array(
        list(itertools.product(all_strings(norb, 2), betas)), dtype=np.uint64
    )
    return norb, keys[np.random.default_rng(5).random(len(keys)) < share]


CASES = {
    "half_filled": lambda: clustered_case(1, 10, 5, 4),
    "unequal_spins": lambda: clustered_case(2, 10, 7, 3),
    "few_electrons": lambda: clustered_case(3, 9, 2, 6),
    "no_beta_electrons": lambda: clustered_case(4, 8, 4, 0),
    "full_alpha": lambda: clustered_case(5, 6, 6, 3),
    "one_row": lambda: (6, np.array([[0b111, 0b11]], dtype=np.uint64)),
    "large_groups": lambda: few_electron_case(26, [1, 2, 4]),
    "huge_groups": lambda: few_electron_case(48, [1, 2, 4]),
    "wide_alpha_masks": lambda: few_electron_case(36, [1, 2, 4], 0.3),
    "wide_beta_masks": lambda: few_electron_case(8, [1 << k for k in range(40)], 0.7),
}
# Cases with their orbitals spread over more than 64 orbitals; see spread_case.
WIDE_CASES = [
    f"{case}_72"
    for case in ("half_filled", "unequal_spins", "large_groups", "wide_alpha_masks")
]
# Maximum orbital count (128); its coefficient tables use ~2 GB.
LARGEST_CASE = "half_filled_128"


def make_case(case):
    """Return the operator and the keys of a case."""
    if case not in CASES:
        name, norb = case.rsplit("_", 1)
        return spread_case(name, int(norb))
    norb, keys = CASES[case]()
    norb = max(norb, int(keys.max()).bit_length())
    active = np.unique(np.r_[: min(norb, 5), max(norb - 5, 0) : norb])
    return random_operator(norb, 7, active=active), keys


def spread_case(case, wide_norb):
    """Return a case with its orbitals spread over ``wide_norb`` orbitals, as two-word keys."""
    norb, keys = CASES[case]()
    norb = max(norb, int(keys.max()).bit_length())
    position = np.arange(norb) * (wide_norb - 1) // (norb - 1)
    bits = keys[:, :, None] >> np.arange(norb, dtype=np.uint64) & np.uint64(1)
    words = np.zeros((len(keys), 2, 2), dtype=np.uint64)
    for k, at in enumerate(position):
        words[:, :, at // 64] |= bits[:, :, k] << np.uint64(at % 64)
    active = position[np.unique(np.r_[: min(norb, 5), max(norb - 5, 0) : norb])]
    return hermitian_operator(wide_norb, 7, active), words.reshape(-1, 4)


def hermitian_operator(norb, seed, orbitals=None):
    """Return a random real operator whose integrals differ by spin and have no other symmetry.

    Only ``orbitals``, all by default, have nonzero integrals.
    """
    rng = np.random.default_rng(seed)
    orbitals = range(norb) if orbitals is None else [int(k) for k in orbitals]
    terms = []
    for p, q in itertools.product(orbitals, repeat=2):
        for shift in (0, norb):
            value = rng.normal()
            terms.append(("+-", [p + shift, q + shift], value))
            terms.append(("+-", [q + shift, p + shift], value))
    for p, q, r, s in itertools.product(orbitals, repeat=4):
        for one, two in ((0, 0), (0, norb), (norb, norb)):
            if one == two and (p == r or q == s):
                continue
            value = 0.1 * rng.normal()
            left, right = [p + one, r + two], [q + one, s + two]
            terms.append(("++--", left + right[::-1], value))
            terms.append(("++--", right + left[::-1], value))
    return FermionicOperator(2 * norb, terms).extended_jw_transformation()


def make_index(case, kinds=(None, None)):
    """Return the bitmap index and the block of keys of a case."""
    op, keys = make_case(case)
    return distribute_dets(LocalComm.create(1)[0], keys, op.width // 2, *kinds)[:2]


def make_host(case, kinds=(None, None), num_slices=2):
    op, keys = make_case(case)
    module = host_words.host_module(keys.shape[1] // 2)
    return module.HostOperator(op, keys, *kinds, num_slices=num_slices)


def stored_groups(host):
    """Return the groups of each class as sorted tuples of rows."""
    groups = [[] for _ in range(5)]
    for chunk, cls in itertools.product(range(host.num_chunks), range(5)):
        members, sizes, _ = host.chunk_views(chunk, cls)
        for group in np.split(members, np.cumsum(sizes)[:-1]) if sizes.size else ():
            groups[cls].append(tuple(sorted(group.tolist())))
    return [sorted(rows) for rows in groups]


@pytest.mark.parametrize("case", CASES)
def test_bitmaps_hold_the_determinants(case):
    index, block = make_index(case)
    keys = block.keys
    assert index.num_rows == len(keys)
    expected = np.unique(make_case(case)[1], axis=0)
    assert np.array_equal(np.unique(keys, axis=0), expected)

    def ids(words):
        strings, inverse, counts = np.unique(
            words, return_inverse=True, return_counts=True
        )
        rank = np.empty(strings.size, dtype=np.int64)
        rank[np.argsort(-counts, kind="stable")] = np.arange(strings.size)
        return rank[inverse.ravel()]

    alpha, beta = ids(keys[:, 0]), ids(keys[:, 1])
    rows = np.arange(len(keys))
    assert np.array_equal(np.lexsort((beta, alpha)), rows)

    views = index.bitmap_views()
    words = views["alpha_words"].reshape(-1, 3).astype(np.uint64)
    bits = words[:, 0] | words[:, 1] << np.uint64(32)
    at = views["alpha_start"][alpha] + beta // 64
    shift = (beta % 64).astype(np.uint64)
    assert np.all(bits[at] >> shift & np.uint64(1))
    assert np.bitwise_count(bits).sum() == len(keys)
    below = bits[at] & ((np.uint64(1) << shift) - np.uint64(1))
    assert np.array_equal(words[at, 2] + np.bitwise_count(below), rows)

    at = views["beta_start"][beta] + alpha // 64
    shift = (alpha % 64).astype(np.uint64)
    assert np.all(views["beta_words"][at] >> shift & np.uint64(1))
    assert np.bitwise_count(views["beta_words"]).sum() == len(keys)


def test_an_incomplete_index_raises():
    strings = (
        np.array([[1], [2]], dtype=np.uint64),
        np.array([1, 1]),
        np.array([1, 2]),
    )
    index = host_module.BitmapIndex(strings, strings, 2)
    index.add_dets(np.array([0], dtype=np.uint64))
    with pytest.raises(RuntimeError, match="1 of 2 determinants"):
        index.finish()


@pytest.mark.parametrize(
    ("case", "ranks"),
    [("half_filled", 2), ("half_filled", 3), ("half_filled", 5), (WIDE_CASES[0], 3)],
)
def test_the_rows_do_not_depend_on_the_ranks(case, ranks):
    _op, keys = make_case(case)
    index, block = make_index(case)
    # Each rank also gets keys of other ranks.
    parts = [np.concatenate((p, keys[::7])) for p in np.array_split(keys[::-1], ranks)]

    def body(comm):
        return distribute_dets(comm, parts[comm.Get_rank()], block.num_orbitals)

    results = run_ranks(LocalComm.create(ranks, timeout=300.0), body)
    assert np.array_equal(np.concatenate([b.keys for _, b, _ in results]), block.keys)
    stride = -(-len(keys) // ranks)
    for rank, (other, other_block, _) in enumerate(results):
        assert other_block.row_start == rank * stride
        for views in ("bitmap_views", *range(4)):
            got, want = (
                i.bitmap_views() if views == "bitmap_views" else i.table_views(views)
                for i in (other, index)
            )
            assert all(np.array_equal(got[name], want[name]) for name in want)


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


def test_too_many_ranks_raise():
    _op, keys = make_case("half_filled")

    def body(comm):
        with pytest.raises(ValueError, match="cannot fill 6 ranks"):
            distribute_dets(comm, keys[:8], 10)

    run_ranks(LocalComm.create(6, timeout=300.0), body)


def found_groups(finder):
    """Return the groups of each class as sorted tuples of rows."""
    import cupy  # noqa: PLC0415

    stream = cupy.cuda.Stream(non_blocking=True)
    groups = [[] for _ in range(5)]
    for cls, view in finder.group_views(stream):
        base = finder._scratch.data.ptr
        offset = (view.offsets - base) // 4
        scratch = finder._scratch[: finder._scratch.size // 4 * 4].view(np.int32)
        offsets = scratch[offset : offset + view.num_groups + 1].get(stream=stream)
        members = np.empty(view.num_members, dtype=np.int32)
        stream.synchronize()
        cupy.cuda.runtime.memcpy(
            members.ctypes.data,
            view.members,
            members.nbytes,
            cupy.cuda.runtime.memcpyDeviceToHost,
        )
        assert offsets[0] == 0 and offsets[-1] == view.num_members
        for bucket in range(7):
            sizes = np.diff(offsets)[
                view.bucket_start[bucket] : view.bucket_start[bucket + 1]
            ]
            assert np.all(np.minimum(np.log2(sizes).astype(int) - 1, 6) == bucket)
        for group in np.split(members, offsets[1:-1]):
            groups[cls].append(tuple(sorted(group.tolist())))
    return groups


def renumbered(groups, rows):
    return [
        sorted(tuple(sorted(rows[list(group)].tolist())) for group in members)
        for members in groups
    ]


def key_order(keys):
    """Return the position of each key in (beta, alpha) order."""
    position = np.empty(len(keys), dtype=np.int64)
    position[np.lexsort(keys.T)] = np.arange(len(keys))
    return position


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scratch_bytes", [1, 1 << 14, 1 << 27])
@pytest.mark.parametrize("kinds", [(None, None), *KIND_PAIRS])
@pytest.mark.parametrize("case", [*CASES, *WIDE_CASES])
def test_groups_equal_the_stored_groups(case, kinds, scratch_bytes):
    from fulqrum.gpu.full_strs.bitmap import GroupFinder  # noqa: PLC0415

    index, block = make_index(case, kinds)
    finder = GroupFinder(index, scratch_bytes)
    stored = stored_groups(make_host(case, kinds))
    assert renumbered(found_groups(finder), key_order(block.keys)) == stored
    assert finder.num_groups == sum(len(rows) for rows in stored)
    assert finder.num_members == sum(len(g) for rows in stored for g in rows)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("size", [2, 3, 8])
@pytest.mark.parametrize("case", CASES)
def test_ranks_split_the_groups(case, size):
    from fulqrum.gpu.full_strs.bitmap import GroupFinder  # noqa: PLC0415

    index, block = make_index(case)
    groups = [[] for _ in range(5)]
    for rank in range(size):
        found = found_groups(GroupFinder(index, 1 << 14, rank, size))
        for cls in range(5):
            groups[cls] += found[cls]
    assert renumbered(groups, key_order(block.keys)) == stored_groups(make_host(case))


def test_cases_reach_every_group_size_branch():
    sizes = [len(g) for g in stored_groups(make_host("large_groups"))[1]]
    assert max(sizes) >= 256
    huge = [len(g) for g in stored_groups(make_host("huge_groups"))[1]]
    assert max(huge) > 1024
    assert any(4 < size < 256 for size in sizes) or any(
        4 < len(g) < 256 for g in stored_groups(make_host("half_filled"))[1]
    )


@requires_gpu
@pytest.mark.gpu
def test_wide_cases_reach_the_two_word_group_search():
    from fulqrum.gpu.full_strs.bitmap import GroupFinder  # noqa: PLC0415

    for case in (*WIDE_CASES[1:], LARGEST_CASE):
        assert GroupFinder(make_index(case)[0])._wide_orbitals
    assert not GroupFinder(make_index("huge_groups")[0])._wide_orbitals


def check_matvec(op, keys, options=None):
    """Compare the bitmap index with the stored index, and return both Hamiltonians."""
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    stored = FullStrsGPUHamiltonian(op, keys, engine="general", group_index="stored")
    bitmap = FullStrsGPUHamiltonian(op, keys, group_index="bitmap", _options=options)
    assert (stored.group_index, bitmap.group_index) == ("stored", "bitmap")
    order = np.lexsort(bitmap.keys.T)
    assert np.array_equal(bitmap.keys[order], stored.keys)
    np.testing.assert_allclose(
        bitmap.diag_local[order], stored.diag_local, rtol=1e-13, atol=1e-13
    )

    x = np.random.default_rng(8).normal(size=len(keys))
    expected = stored.matvec(x[order])
    for _ in range(2):
        y = bitmap.matvec(x)[order]
        assert np.max(np.abs(y - expected)) <= 1e-12 * np.max(np.abs(expected))
    return stored, bitmap


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kinds", KIND_PAIRS)
@pytest.mark.parametrize("case", [*CASES, *WIDE_CASES, LARGEST_CASE])
def test_matvec_equals_the_stored_index(case, kinds):
    options = dict(zip(("alpha_kind", "beta_kind"), kinds))
    bitmap = check_matvec(*make_case(case), options)[1]
    assert bitmap._layout.finder.kinds == kinds
    assert not hasattr(bitmap._layout, "keys")
    # The operators of the wide cases have no orbital symmetry.
    assert (bitmap._layout._tables["opposite_offset"] > 0) == (case not in CASES)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kinds", KIND_PAIRS)
def test_matvec_of_an_operator_without_orbital_symmetry(kinds):
    norb, keys = clustered_case(11, 7, 4, 3)
    options = dict(zip(("alpha_kind", "beta_kind"), kinds))
    op = hermitian_operator(norb, 12)
    stored, bitmap = check_matvec(op, keys, options)
    tables = stored._host.table_views()
    mixed = tables["mixed_value"].reshape(-1, 2)
    assert np.abs(mixed[:, 0] - mixed[:, 1]).max() > 0.01
    doubles = tables["double_value"].reshape(2, -1)
    assert np.abs(doubles[0] - doubles[1]).max() > 0.01
    assert bitmap._layout._tables["opposite_offset"] > 0


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", ["half_filled", WIDE_CASES[0]])
@pytest.mark.parametrize("rank", [1, 2])
def test_rdms_equal_the_stored_index(rank, case):
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case(case)
    stored = FullStrsGPUHamiltonian(op, keys, engine="general", group_index="stored")
    bitmap = FullStrsGPUHamiltonian(op, keys, group_index="bitmap")
    order = np.lexsort(bitmap.keys.T)
    x = np.random.default_rng(9).normal(size=len(keys))
    expected = stored.compute_rdms(x[order], rank=rank)
    for got, want in zip(bitmap.compute_rdms(x, rank=rank), expected):
        for block, reference in zip(got, want):
            np.testing.assert_allclose(block, reference, rtol=0, atol=1e-9)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("case", "ranks"),
    [("half_filled", 2), ("half_filled", 3), ("half_filled", 5), (WIDE_CASES[0], 3)],
)
def test_ranks_equal_one_rank(case, ranks):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case(case)
    x = np.random.default_rng(10).normal(size=len(keys))

    def run(h):
        local = slice(h.row_start, h.row_start + h.n_local)
        y = [h.matvec(x[local]) for _ in range(2)]
        rdms = [h.compute_rdms(x[local], rank=2) for _ in range(2)]
        return h.keys, h.diag_local, y, rdms

    one = run(FullStrsGPUHamiltonian(op, keys, engine="general"))
    parts = np.array_split(keys, ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        h = FullStrsGPUHamiltonian(
            op, parts[comm.Get_rank()], comm=comm, group_index="bitmap"
        )
        assert h.group_index == "bitmap" and h.shape == (len(keys), len(keys))
        return run(h)

    results = run_ranks(LocalComm.create(ranks, timeout=300.0), body)
    for field in (0, 1):
        got = np.concatenate([result[field] for result in results])
        np.testing.assert_allclose(got, one[field], rtol=1e-14)
    for call in range(2):
        y = np.concatenate([result[2][call] for result in results])
        assert np.max(np.abs(y - one[2][0])) <= 1e-12 * np.max(np.abs(one[2][0]))
        for result in results:
            for got, want in zip(result[3][call], one[3][0]):
                for block, reference in zip(got, want):
                    np.testing.assert_allclose(block, reference, rtol=0, atol=1e-9)


@requires_gpu
@pytest.mark.gpu
def test_eigenvalue_equals_the_stored_index():
    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    values = []
    for group_index in ("stored", "bitmap"):
        h = FullStrsGPUHamiltonian(op, keys, engine="general", group_index=group_index)
        evals = distributed_primme_eigsh(
            h,
            1,
            tol=1e-9,
            method="PRIMME_GD_plusK",
            ncv=4,
            minRestartSize=2,
            maxPrevRetain=1,
            precond_diag_local=h.diag_local,
            gpu=True,
        )[0]
        values.append(evals[0])
    assert abs(values[0] - values[1]) <= 1e-8


@requires_gpu
@pytest.mark.gpu
def test_auto_uses_the_bitmap_index_when_the_groups_do_not_fit():
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    h = FullStrsGPUHamiltonian(op, keys, engine="general", group_index="auto")
    assert h.group_index == "stored"
    h = FullStrsGPUHamiltonian(
        op,
        keys,
        engine="general",
        group_index="auto",
        _options={"device_budget_bytes": 1},
    )
    assert h.group_index == "bitmap"


@requires_gpu
@pytest.mark.gpu
def test_default_is_the_bitmap_index_where_it_is_supported(monkeypatch):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")

    def default(keys=keys, **arguments):
        h = FullStrsGPUHamiltonian(op, keys, **arguments)
        return h.engine, h.group_index

    assert default() == ("general", "bitmap")
    assert default(_options={"num_slices": 3}) == ("general", "stored")

    alpha, beta = np.unique(keys[:, 0])[:8], np.unique(keys[:, 1])[:8]
    product = np.array([(a, b) for b in beta for a in alpha], dtype=np.uint64)
    assert default(product)[0] == "tile"

    def body(comm):
        cupy.cuda.Device(0).use()
        return default(np.array_split(keys, 2)[comm.Get_rank()], comm=comm)

    ranks = run_ranks(LocalComm.create(2, timeout=300.0), body)
    assert ranks == [("general", "bitmap")] * 2

    def ranks_with_options(comm):
        cupy.cuda.Device(0).use()
        part = np.array_split(keys, 2)[comm.Get_rank()]
        return default(part, comm=comm, _options={"recut": False})

    ranks = run_ranks(LocalComm.create(2, timeout=300.0), ranks_with_options)
    assert ranks == [("general", "stored")] * 2

    monkeypatch.setenv("FQ_FORCE_KEY_WORDS", "2")
    assert default() == ("general", "bitmap")


@requires_gpu
@pytest.mark.gpu
def test_unsupported_uses_raise():
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    with pytest.raises(ValueError, match="group_index must be None or one of"):
        FullStrsGPUHamiltonian(op, keys, group_index="other")
    with pytest.raises(ValueError, match="tile"):
        FullStrsGPUHamiltonian(op, keys, engine="tile", group_index="bitmap")


def one_alpha_electron(num_strings, norb=72):
    """Return one alpha electron on each of the first orbitals: all alpha strings share one key.

    The operator acts on the first and the last four alpha strings.
    """
    rows = [
        [1 << k, 0, beta, 0] if k < 64 else [0, 1 << (k - 64), beta, 0]
        for k in range(num_strings)
        for beta in (1, 2, 4)
    ]
    active = [0, 1, 2, 3, *range(num_strings - 4, num_strings)]
    return hermitian_operator(norb, 7, active), np.array(rows, dtype=np.uint64)


@requires_gpu
@pytest.mark.gpu
def test_too_many_strings_on_one_key_use_the_stored_index():
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    check_matvec(*one_alpha_electron(64))
    op, keys = one_alpha_electron(72)
    with pytest.raises(ValueError, match="72 alpha strings"):
        FullStrsGPUHamiltonian(op, keys, engine="general", group_index="bitmap")
    for group_index in (None, "auto"):
        h = FullStrsGPUHamiltonian(op, keys, engine="general", group_index=group_index)
        assert h.group_index == "stored"


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", ["half_filled", "large_groups"])
def test_matvec_of_padded_keys(case, monkeypatch):
    monkeypatch.setenv("FQ_FORCE_KEY_WORDS", "2")
    bitmap = check_matvec(*make_case(case))[1]
    assert bitmap.keys.shape[1] == 4 and not bitmap._layout.finder._wide_orbitals
