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


"""The doubles and the mixed table keep one plane when both spins agree bit for bit, on
every rank."""

import ctypes

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.gpu.full_strs import operator_tables
from fulqrum.test.cpu_oracle import cpu_matvec, relative_difference
from fulqrum.test.full_strs_cases import hermitian_operator, make_case
from fulqrum.test.gpu_support import requires_gpu


def restricted():
    return make_case("half_filled")


def unrestricted():
    _, keys = make_case("half_filled")

    return hermitian_operator(10, 3), keys


def no_mixed_terms():
    return make_case("half_filled", mixed=False)


CASES = {
    "restricted": (restricted, (1, 1)),
    "unrestricted": (unrestricted, (2, 2)),
    "no_mixed_terms": (no_mixed_terms, (2, 1)),
}


def run(op, keys, ranks, hook=None, expect_error=False):
    """Return ``(keys, y, accounting)`` joined over the ranks, or the error text of
    every rank."""
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    parts = np.array_split(keys, ranks)
    values = np.random.default_rng(3).normal(size=len(keys))
    table = {tuple(row): value for row, value in zip(keys, values)}

    def body(comm):
        cupy.cuda.Device(0).use()
        try:
            ham = FullStrsGPUHamiltonian(
                op,
                parts[comm.Get_rank()],
                comm=comm,
                engine="general",
                _options={"lines_plane_counts_hook": hook},
            )
        except (RuntimeError, ValueError) as error:
            return str(error)

        own = np.array(ham.keys)
        y = ham.matvec(np.array([table[tuple(row)] for row in own]))

        return own, np.array(y), ham.accounting

    results = run_ranks(LocalComm.create(ranks, timeout=120.0), body)
    if expect_error:
        return results

    own = np.concatenate([r[0] for r in results])

    return own, np.concatenate([r[1] for r in results]), [r[2] for r in results], table


def oracle_difference(op, own, y, table):
    return relative_difference(
        y, cpu_matvec(op, own, np.array([table[tuple(row)] for row in own]))
    )


@requires_gpu
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case", sorted(CASES))
def test_each_case_takes_its_plane_counts_and_matches_the_cpu_oracle(case, ranks):
    op, keys = CASES[case][0]()
    own, y, accounting, table = run(op, keys, ranks)

    assert [(a["doubles_planes"], a["mixed_planes"]) for a in accounting] == [
        CASES[case][1]
    ] * ranks
    assert oracle_difference(op, own, y, table) <= 1e-12


@requires_gpu
@pytest.mark.parametrize("case", ["restricted", "no_mixed_terms"])
def test_one_plane_gives_the_y_of_two_planes_and_saves_the_bytes_of_the_planes(case):
    op, keys = CASES[case][0]()
    one = run(op, keys, 1)
    two = run(op, keys, 1, hook=lambda rank, counts: (2, 2))
    pairs = 10 * 9 // 2
    figures = one[2][0]
    removed = (2 - figures["doubles_planes"]) + (2 - figures["mixed_planes"])

    assert (two[2][0]["doubles_planes"], two[2][0]["mixed_planes"]) == (2, 2)
    assert np.abs(one[1] - two[1]).max() <= 1e-14 * np.abs(two[1]).max()
    assert removed > 0
    drop = (
        two[2][0]["device_bytes"]["tables_and_diagonal"]
        - figures["device_bytes"]["tables_and_diagonal"]
    )
    assert drop == 8 * pairs * pairs * removed


@requires_gpu
def test_one_rank_with_different_planes_makes_every_rank_take_two_planes():
    op, keys = restricted()
    own, y, accounting, table = run(
        op, keys, 2, hook=lambda rank, counts: (2, 2) if rank == 1 else counts
    )

    assert [(a["doubles_planes"], a["mixed_planes"]) for a in accounting] == [
        (2, 2),
        (2, 2),
    ]
    assert oracle_difference(op, own, y, table) <= 1e-12


@requires_gpu
def test_a_detector_error_on_one_rank_gives_the_same_error_on_every_rank():
    def hook(rank, counts):
        if rank == 1:
            raise ValueError("detector failed here")

        return counts

    op, keys = restricted()
    first, second = run(op, keys, 2, hook=hook, expect_error=True)

    assert first == second
    assert "plane counts failed" in first and "detector failed here" in first


def perturb(monkeypatch, name, plane):
    """Change one element of one plane of a table by one unit in the last place, for
    every read of the tables."""
    real = operator_tables.BitmapHost.table_views
    cache = {}

    def table_views(self):
        if id(self) not in cache:
            tables = dict(real(self))
            values = np.array(tables[name])
            view = (
                values.reshape(2, -1)
                if name == "double_value"
                else values.reshape(-1, 2).T
            )
            view[plane, 17] = np.nextafter(view[plane, 17], np.inf)
            tables[name] = values
            cache[id(self)] = tables

        return cache[id(self)]

    monkeypatch.setattr(operator_tables.BitmapHost, "table_views", table_views)


@requires_gpu
@pytest.mark.parametrize(
    "name,expected", [("double_value", (2, 1)), ("mixed_value", (1, 2))]
)
@pytest.mark.parametrize("ranks", [1, 2])
def test_one_unit_in_the_last_place_keeps_two_planes_and_y_matches_the_oracle(
    name, expected, ranks, monkeypatch
):
    perturb(monkeypatch, name, 1)
    op, keys = restricted()
    own, y, accounting, table = run(op, keys, ranks)

    assert [(a["doubles_planes"], a["mixed_planes"]) for a in accounting] == [
        expected
    ] * ranks
    assert oracle_difference(op, own, y, table) <= 1e-12


@requires_gpu
def test_the_estimate_at_the_first_two_checks_gets_the_agreed_counts(monkeypatch):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    seen = []
    real = memory_estimate.estimate_layout_bytes

    def spy(*args, **kwargs):
        seen.append(
            args[7:]
            if len(args) > 7
            else (kwargs.get("doubles_planes"), kwargs.get("mixed_planes"))
        )

        return real(*args, **kwargs)

    monkeypatch.setattr(memory_estimate, "estimate_layout_bytes", spy)
    op, keys = restricted()
    run(op, keys, 1)

    assert seen and set(seen) == {(1, 1)}
    seen.clear()
    run(op, keys, 1, hook=lambda rank, counts: (2, 1))

    assert seen and set(seen) == {(2, 1)}


@requires_gpu
def test_the_library_reads_the_beta_doubles_at_the_offset_field():
    import fulqrum.gpu.full_strs as package  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    library = ctypes.CDLL(str(Path(package.__file__).parent / "libfull_strs_cuda.so"))
    library.fs_pair_tables_abi.restype = ctypes.c_size_t
    library.fs_param_struct_size.restype = ctypes.c_size_t
    library.fs_param_struct_size.argtypes = [ctypes.c_int]

    assert library.fs_pair_tables_abi() == 24
    assert library.fs_param_struct_size(5) == 104
