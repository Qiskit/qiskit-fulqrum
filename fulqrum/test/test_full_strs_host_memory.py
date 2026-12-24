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


"""The general engine frees its host copies after the build and serves keys and the diagonal on demand."""

import numpy as np
import pytest

from fulqrum.test.full_strs_cases import make_case
from fulqrum.test.gpu_support import requires_gpu
from fulqrum.test.held_arrays import held_arrays
from fulqrum.test.test_full_strs_lines_gpu import single_rank_hamiltonian


def build(options=None):
    op, keys = make_case("half_filled")

    return single_rank_hamiltonian(op, keys, options), keys


def is_kept(path):
    """Return True for the arrays that stay by design: the determinant ids of the rows and the orbital energies."""
    rows = path.endswith("._rows.dets") or (
        path.startswith("ham._layout._blocks_beta_line[") and path.endswith(".dets")
    )

    return rows or path.endswith("._layout._energies")


@requires_gpu
@pytest.mark.gpu
def test_the_host_walk_holds_no_array_of_n_local_elements_except_dets():
    ham, _ = build()
    ham.keys, ham.diag_local, ham.diag_local_device
    big = {
        path: array.size
        for path, array in held_arrays(ham).items()
        if isinstance(array, np.ndarray)
        and array.size >= ham.n_local
        and not is_kept(path)
    }
    assert not big, big


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("stored", [False, True])
def test_reading_keys_and_the_diagonal_leaves_no_array_on_the_hamiltonian(stored):
    ham, _ = build({"lines_stored_diagonal": stored})
    before = {path: id(array) for path, array in held_arrays(ham).items()}
    ham.keys, ham.diag_local, ham.diag_local_device
    after = {path: id(array) for path, array in held_arrays(ham).items()}
    assert set(after) == set(before)
    assert after == before


@requires_gpu
@pytest.mark.gpu
def test_keys_are_the_input_rows_and_each_access_is_a_new_array():
    ham, keys = build()
    first, second = ham.keys, ham.keys
    assert first is not second and np.array_equal(first, second)
    assert first.shape == keys.shape and first.dtype == np.uint64
    assert np.array_equal(np.unique(first, axis=0), np.unique(keys, axis=0))


@requires_gpu
@pytest.mark.gpu
def test_the_device_diagonal_equals_the_host_diagonal_in_both_modes():
    import cupy  # noqa: PLC0415

    computed, _ = build({"lines_stored_diagonal": False})
    stored, _ = build({"lines_stored_diagonal": True})
    assert np.array_equal(computed.keys, stored.keys)
    for ham in (computed, stored):
        device = ham.diag_local_device
        assert (
            isinstance(device, cupy.ndarray)
            and device.dtype == np.float64
            and device.shape == (ham.n_local,)
        )
        host = ham.diag_local
        assert isinstance(host, np.ndarray) and host is not ham.diag_local
        assert np.array_equal(cupy.asnumpy(device), host)
    np.testing.assert_allclose(
        computed.diag_local, stored.diag_local, rtol=0, atol=1e-12
    )


@requires_gpu
@pytest.mark.gpu
def test_the_stored_diagonal_is_the_buffer_the_matvec_reads_and_the_computed_one_is_new():
    stored, _ = build({"lines_stored_diagonal": True})
    assert stored.diag_local_device is stored.diag_local_device
    computed, _ = build({"lines_stored_diagonal": False})
    assert computed.diag_local_device is not computed.diag_local_device


@requires_gpu
@pytest.mark.gpu
def test_the_diagonal_properties_are_read_only():
    ham, _ = build()
    with pytest.raises(AttributeError):
        ham.diag_local = np.zeros(ham.n_local)
    with pytest.raises(AttributeError):
        ham.diag_local_device = None


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("gpu", [False, True])
def test_a_solve_with_the_aliased_diagonal_leaves_it_and_the_matvec_unchanged(gpu):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    ham = FullStrsGPUHamiltonian(
        op, keys, engine="general", _options={"lines_stored_diagonal": True}
    )
    diagonal = ham.diag_local_device
    copy = diagonal.copy()
    x = np.random.default_rng(3).normal(size=ham.n_local)
    before = ham.matvec(x)
    repeat = ham.matvec(x)
    bound = max(1e-15, 3 * np.max(np.abs(repeat - before)) / np.max(np.abs(before)))
    start = np.zeros(ham.n_local)
    start[int(diagonal.argmin())] = 1.0
    distributed_primme_eigsh(
        ham,
        1,
        tol=1e-12,
        maxiter=5,
        return_unconverged=True,
        method="PRIMME_GD_plusK",
        ncv=4,
        minRestartSize=2,
        maxPrevRetain=1,
        precond_diag_local=diagonal,
        v0_local=start,
        gpu=gpu,
    )
    cupy.cuda.Device().synchronize()
    assert cupy.array_equal(ham.diag_local_device, copy)
    after = ham.matvec(x)
    assert np.max(np.abs(after - before)) <= bound * np.max(np.abs(before))


@requires_gpu
@pytest.mark.gpu
def test_the_mixed_accounting_keeps_the_member_and_pair_counts_after_the_build():
    ham, _ = build()
    mixed = ham.accounting["mixed"]
    assert mixed["members"] > 0 and mixed["pairs"] >= mixed["members"]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks, blocks", [(2, 2), (3, 2), (4, 16)])
def test_every_rank_and_every_beta_line_block_holds_only_the_kept_arrays(ranks, blocks):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op,
            parts[comm.Get_rank()],
            comm=comm,
            engine="general",
            _options={"lines_blocks": blocks},
        )
        ham.keys, ham.diag_local, ham.diag_local_device
        held = held_arrays(ham)
        big = {
            path: array.size
            for path, array in held.items()
            if isinstance(array, np.ndarray)
            and array.size >= ham.n_local
            and not is_kept(path)
        }
        row_ids = {
            path: array.size for path, array in held.items() if path.endswith(".row")
        }
        present_blocks = [
            block for block in ham._layout._blocks_beta_line if block is not None
        ]
        kept = [
            path
            for path in held
            if path.startswith("ham._layout._blocks_beta_line[")
            and path.endswith(".dets")
        ]
        empty = len(ham._layout._blocks_beta_line) - len(present_blocks)
        return (
            big,
            row_ids,
            len(ham._layout._blocks_beta_line),
            ham._layout.mixed is not None,
            len(kept),
            len(present_blocks),
            empty,
        )

    results = run_ranks(LocalComm.create(ranks, timeout=120.0), body)
    for big, row_ids, num_blocks, mixed, kept, present, _ in results:
        assert not big, big
        assert num_blocks == blocks and mixed
        assert set(row_ids.values()) <= {0}, row_ids
        assert kept >= present
    if blocks == 16:
        assert sum(result[-1] for result in results) > 0


def count_row_keys(monkeypatch):
    """Return the list that records each call that builds the row keys during a layout
    build."""
    from fulqrum.gpu.full_strs import lines_layout  # noqa: PLC0415

    calls = []
    real = lines_layout.row_keys

    def counting(*args, **kwargs):
        calls.append(1)

        return real(*args, **kwargs)

    monkeypatch.setattr(lines_layout, "row_keys", counting)

    return calls


@requires_gpu
@pytest.mark.gpu
def test_the_default_build_does_not_build_the_row_keys(monkeypatch):
    calls = count_row_keys(monkeypatch)
    ham, _ = build()

    assert calls == []
    assert ham.n_local > 0


@requires_gpu
@pytest.mark.gpu
def test_a_stored_diagonal_builds_the_row_keys_once_and_holds_the_right_diagonal(
    monkeypatch,
):
    calls = count_row_keys(monkeypatch)
    stored, _ = build({"lines_stored_diagonal": True})
    assert len(calls) == 1
    calls.clear()
    computed, _ = build()

    assert calls == []
    assert np.allclose(stored.diag_local, computed.diag_local, rtol=0, atol=1e-13)


@requires_gpu
@pytest.mark.gpu
def test_a_diagonal_term_on_three_orbitals_builds_the_row_keys_and_enters_the_diagonal(
    monkeypatch,
):
    import fulqrum as fq  # noqa: PLC0415

    op, keys = make_case("half_filled")
    norb = op.width // 2
    extra = fq.QubitOperator(op.width, [("111", [0, 1, norb + 1], 0.3)])
    extra.set_type(op.type)
    base = single_rank_hamiltonian(op, keys)
    calls = count_row_keys(monkeypatch)
    wide = single_rank_hamiltonian(op + extra, keys)

    assert len(calls) == 1
    got_keys = wide.keys
    both = (got_keys[:, 0] & 1) & (got_keys[:, 0] >> 1 & 1) & (got_keys[:, 1] >> 1 & 1)
    assert np.allclose(
        wide.diag_local - base.diag_local,
        0.3 * both.astype(np.float64),
        rtol=0,
        atol=1e-13,
    )
    assert both.sum() > 0


@requires_gpu
@pytest.mark.gpu
def test_classes_without_beta_and_mixed_build_the_row_keys_and_the_diagonal(
    monkeypatch,
):
    full, _ = build()
    calls = count_row_keys(monkeypatch)
    alpha_only, _ = build({"lines_classes": ("alpha",)})

    assert len(calls) == 1
    assert np.allclose(alpha_only.diag_local, full.diag_local, rtol=0, atol=1e-13)


@requires_gpu
def test_the_host_pair_tables_are_freed_before_the_transposes_and_the_mixed_chunks(
    monkeypatch,
):
    import gc  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    from fulqrum.gpu.full_strs import lines_layout  # noqa: PLC0415

    real = lines_layout.pair_tables
    seen = []
    alive_at = {}

    def spy(*args, **kwargs):
        tables = real(*args, **kwargs)
        seen.extend(weakref.ref(table) for table in tables)

        return tables

    def watch(name, cls):
        class Watched(cls):
            def __init__(self, *args, **kwargs):
                gc.collect()
                alive_at[name] = [ref() is not None for ref in seen]
                super().__init__(*args, **kwargs)

        return Watched

    monkeypatch.setattr(lines_layout, "pair_tables", spy)
    monkeypatch.setattr(
        lines_layout, "Transposes", watch("transposes", lines_layout.Transposes)
    )
    monkeypatch.setattr(
        lines_layout, "MixedChunks", watch("mixed", lines_layout.MixedChunks)
    )
    op, keys = make_case("half_filled")
    single_rank_hamiltonian(op, keys, {"lines_classes": ("alpha", "beta", "mixed")})

    assert len(seen) == 3
    assert alive_at == {"transposes": [False] * 3, "mixed": [False] * 3}
