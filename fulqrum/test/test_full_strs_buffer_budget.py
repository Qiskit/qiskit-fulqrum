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


"""The buffer budget gives the chunk, scratch and transpose sizes, and the refusals name
it."""

import logging
import re

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.gpu.full_strs.buffer_budget import (
    DEFAULT_BUDGET_BYTES,
    MIN_BUDGET_BYTES,
    derived_sizes,
    resolve_budget,
)
from fulqrum.test.full_strs_cases import make_case
from fulqrum.test.gpu_support import requires_gpu

MIB = 1 << 20


def test_the_default_budget_gives_the_sizes_of_the_fixed_buffers():
    from fulqrum.gpu.full_strs.cliques import SCRATCH_BYTES  # noqa: PLC0415
    from fulqrum.gpu.full_strs.lines_layout import (  # noqa: PLC0415
        CHUNK_BYTES,
        ROUND_BYTES,
    )

    sizes = derived_sizes(DEFAULT_BUDGET_BYTES)

    assert DEFAULT_BUDGET_BYTES == 768 * MIB
    assert sizes == {
        "chunk_bytes": CHUNK_BYTES,
        "scratch_bytes": SCRATCH_BYTES,
        "transpose_bytes": ROUND_BYTES,
    }


@pytest.mark.parametrize("budget", [12 * MIB, 96 * MIB, 3 * 1024 * MIB])
def test_a_budget_splits_into_a_third_a_sixth_and_a_twelfth(budget):
    assert derived_sizes(budget) == {
        "chunk_bytes": budget // 3,
        "scratch_bytes": budget // 6,
        "transpose_bytes": budget // 12,
    }


def test_the_budget_is_none_for_the_default_and_refused_below_the_floor():
    assert resolve_budget(None) == DEFAULT_BUDGET_BYTES
    assert resolve_budget(MIN_BUDGET_BYTES) == MIN_BUDGET_BYTES
    with pytest.raises(ValueError, match="at least 12582912 bytes"):
        resolve_budget(MIN_BUDGET_BYTES - 1)
    with pytest.raises(ValueError, match="integer"):
        resolve_budget(1_500_000_000.5)
    with pytest.raises(ValueError, match="integer"):
        resolve_budget(True)


def record_sizes(monkeypatch):
    """Record the chunk, scratch and transpose round bytes that the layout passes on."""
    from fulqrum.gpu.full_strs import lines_layout  # noqa: PLC0415

    seen = {"chunk": [], "scratch": [], "transpose": []}

    class Mixed(lines_layout.MixedChunks):
        def __init__(self, *args, **kwargs):
            seen["chunk"].append(args[9])
            seen["scratch"].append(args[11])
            super().__init__(*args, **kwargs)

    class Finder(lines_layout.CliqueFinder):
        def __init__(self, *args, **kwargs):
            seen["scratch"].append(kwargs.get("scratch_bytes"))
            super().__init__(*args, **kwargs)

    class Transposes(lines_layout.Transposes):
        def __init__(self, *args, **kwargs):
            seen["transpose"].append(
                kwargs.get("round_bytes", args[5] if len(args) > 5 else None)
            )
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(lines_layout, "MixedChunks", Mixed)
    monkeypatch.setattr(lines_layout, "CliqueFinder", Finder)
    monkeypatch.setattr(lines_layout, "Transposes", Transposes)

    return seen


def build_ranks(ranks, budget=None, options=None):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op,
            parts[comm.Get_rank()],
            comm=comm,
            engine="general",
            buffer_budget_bytes=budget,
            _options=options,
        )
        y = np.array(ham.matvec(np.cos(np.arange(ham.n_local) * 0.1)))

        return ham.keys, y, ham.accounting

    return run_ranks(LocalComm.create(ranks, timeout=120.0), body)


@requires_gpu
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("budget", [None, 12 * MIB, 96 * MIB])
def test_the_layout_gets_the_sizes_that_the_budget_gives(ranks, budget, monkeypatch):
    seen = record_sizes(monkeypatch)
    results = build_ranks(ranks, budget)
    total = (768 * MIB) if budget is None else budget

    assert set(seen["chunk"]) == {total // 3}
    assert set(seen["transpose"]) == {total // 12}
    assert set(seen["scratch"]) == {total // 6}
    assert all(
        r[2]["buffer_budget_bytes"]
        == (DEFAULT_BUDGET_BYTES if budget is None else budget)
        for r in results
    )


@requires_gpu
def test_the_test_hooks_override_the_sizes_that_the_budget_gives(monkeypatch):
    seen = record_sizes(monkeypatch)
    build_ranks(
        2,
        96 * MIB,
        {
            "lines_chunk_bytes": 40_000,
            "lines_transpose_bytes": 70_000,
            "scratch_bytes": 50_000_000,
        },
    )

    assert set(seen["chunk"]) == {40_000}
    assert set(seen["transpose"]) == {70_000}
    assert set(seen["scratch"]) == {50_000_000}


@requires_gpu
@pytest.mark.parametrize("ranks", [1, 2, 3])
def test_y_at_the_floor_budget_equals_y_at_the_default(ranks):
    want = np.concatenate([r[1] for r in build_ranks(ranks)])
    got = np.concatenate([r[1] for r in build_ranks(ranks, MIN_BUDGET_BYTES)])

    assert np.abs(got - want).max() <= 1e-14 * np.abs(want).max()


@requires_gpu
def test_a_budget_below_the_floor_raises_the_same_error_on_every_rank():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, 2)

    def body(comm):
        cupy.cuda.Device(0).use()
        try:
            FullStrsGPUHamiltonian(
                op,
                parts[comm.Get_rank()],
                comm=comm,
                engine="general",
                buffer_budget_bytes=MIN_BUDGET_BYTES - 1,
            )
        except ValueError as error:
            return str(error)

        return None

    first, second = run_ranks(LocalComm.create(2, timeout=60.0), body)

    assert first is not None
    assert first == second
    assert "buffer_budget_bytes must be at least" in first


@requires_gpu
def test_the_tile_engine_refuses_a_buffer_budget():
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")

    with pytest.raises(ValueError, match="takes no general-engine options"):
        FullStrsGPUHamiltonian(op, keys, engine="tile", buffer_budget_bytes=96 * MIB)


@requires_gpu
def test_the_first_refusal_names_the_budget_and_a_smaller_one_that_fits(monkeypatch):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    def figures(
        placement,
        num_orbitals,
        classes,
        scratch_bytes,
        rank=0,
        size=1,
        transpose_bytes=None,
        *_,
        **__,
    ):
        return {
            "fixed": 6 * scratch_bytes + 12 * transpose_bytes,
            "scaled": 0,
            "tables": 0,
            "scratch": scratch_bytes,
            "transposes": transpose_bytes,
            "strings": 0,
        }

    available = 1200 * MIB
    monkeypatch.setattr(memory_estimate, "estimate_layout_bytes", figures)
    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + available,
    )

    with pytest.raises(MemoryError) as raised:
        build_ranks(2)

    message = str(raised.value)
    assert "the buffer budget is 768.0 MiB (buffer_budget_bytes)" in message
    smaller = float(
        re.search(r"and ([0-9.]+) MiB would not be refused", message).group(1)
    )
    assert available / 2 / MIB - 1.5 <= smaller <= available / 2 / MIB
    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + 10 * MIB,
    )
    with pytest.raises(MemoryError) as raised:
        build_ranks(2, 24 * MIB)
    assert "the buffer budget is 24.0 MiB" in str(raised.value)
    assert "would not be refused" not in str(raised.value)


@requires_gpu
def test_the_build_logs_the_budget_and_the_pinned_pool_once(caplog):
    from fulqrum.test.test_full_strs_lines_gpu import (  # noqa: PLC0415
        single_rank_hamiltonian,
    )

    op, keys = make_case("half_filled")
    with caplog.at_level(logging.INFO, logger="fulqrum.gpu.full_strs.hamiltonian"):
        single_rank_hamiltonian(op, keys)

    lines = [
        r.getMessage()
        for r in caplog.records
        if "pinned staging pool" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "Buffer budget 768.0 MiB" in lines[0]
    assert "device-direct exchange, no pinned staging" in lines[0]
    assert "reference from the budget 0.0 MiB, cap 8192.0 MiB" in lines[0]


@requires_gpu
def test_the_suggestion_survives_when_only_one_rank_fits(monkeypatch):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    real = memory_estimate.estimate_layout_bytes

    def figures(
        placement,
        num_orbitals,
        classes,
        scratch_bytes,
        rank=0,
        size=1,
        transpose_bytes=None,
        *_,
        **__,
    ):
        fixed = 6 * scratch_bytes + 12 * transpose_bytes
        return {
            "fixed": fixed if rank == 1 else 0,
            "scaled": 0,
            "tables": 0,
            "scratch": scratch_bytes,
            "transposes": transpose_bytes,
            "strings": 0,
        }

    assert real is not None
    monkeypatch.setattr(memory_estimate, "estimate_layout_bytes", figures)
    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + 1000 * MIB,
    )

    with pytest.raises(MemoryError) as raised:
        build_ranks(2)

    assert "would not be refused by this lower bound" in str(raised.value)
    assert "finder indexes are checked later" in str(raised.value)


@requires_gpu
def test_a_budget_with_auto_on_a_product_list_logs_one_warning_and_runs_the_tile_engine(
    caplog,
):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415
    from fulqrum.test.test_full_strs_tile_dispatch_gpu import (  # noqa: PLC0415
        product_case,
    )

    op, keys = product_case(20, 5)
    with caplog.at_level(logging.WARNING, logger="fulqrum.gpu.full_strs.hamiltonian"):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(op, keys, buffer_budget_bytes=96 * MIB)

    assert ham.engine == "tile"
    warnings = [
        r.getMessage()
        for r in caplog.records
        if "buffer_budget_bytes" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "general engine only" in warnings[0]


@requires_gpu
def test_the_log_line_gives_the_scratch_target_and_the_realized_scratch(caplog):
    from fulqrum.test.test_full_strs_lines_gpu import (  # noqa: PLC0415
        single_rank_hamiltonian,
    )

    op, keys = make_case("half_filled")
    with caplog.at_level(logging.INFO, logger="fulqrum.gpu.full_strs.hamiltonian"):
        single_rank_hamiltonian(op, keys)

    line = next(
        r.getMessage()
        for r in caplog.records
        if "pinned staging pool" in r.getMessage()
    )
    found = re.search(r"finder scratch target 128\.0 MiB, realized ([0-9.]+) MiB", line)
    assert found and 0 < float(found.group(1))
