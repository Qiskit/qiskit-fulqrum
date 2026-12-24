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

"""Exercise the real setup policy and collective agreement without GPU hardware."""

import ast
import importlib.util
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def policy():
    source = ROOT / "fulqrum/gpu/eigensolver/primme_distributed.py"
    tree = ast.parse(source.read_text())
    names = {
        "SolverCallbacks",
        "_host_speculation_mode",
        "_agree_eigensolver_setup",
        "_host_leg_collective",
        "_log_host_memory_estimate",
    }
    nodes = [node for node in tree.body if getattr(node, "name", "") in names]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ModuleType("_fq_spec_default_policy")
    sys.modules[module.__name__] = module
    module.dataclass = dataclass
    module.logging = logging
    module.os = os
    module.config = load_module("_fq_spec_default_config", "fulqrum/gpu/config.py")
    module.logger = logging.getLogger(module.__name__)
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[future, *nodes], type_ignores=[])
            ),
            str(source),
            "exec",
        ),
        module.__dict__,
    )
    return module


def options(**changes):
    values = {
        "k": 1,
        "ncv": 4,
        "method": "PRIMME_GD_Olsen_plusK",
        "maxBlockSize": None,
        "which": "SA",
    }
    values.update(changes)
    return SimpleNamespace(**values)


def operator(rows, ranks=4, local_rows=1, backend="nccl"):
    return SimpleNamespace(
        shape=(rows, rows),
        n_local=local_rows,
        supports_device_matvec=True,
        _backend_name=backend,
        _comm=SimpleNamespace(Get_size=lambda: ranks),
    )


def decide(policy, rows, threads, **changes):
    return policy._host_speculation_mode(
        operator(rows),
        options(**changes),
        policy.SolverCallbacks(object(), None),
        SimpleNamespace(openmp_max_threads=lambda: threads),
    )


def run_collective(size, function):
    barrier = threading.Barrier(size, timeout=5)
    reports = [None] * size

    class Comm:
        def __init__(self, rank):
            self.rank = rank

        def Get_rank(self):
            return self.rank

        def Get_size(self):
            return size

        def allgather(self, value):
            reports[self.rank] = value
            barrier.wait()
            result = reports.copy()
            barrier.wait()
            return result

    with ThreadPoolExecutor(max_workers=size) as executor:
        return list(executor.map(function, [Comm(rank) for rank in range(size)]))


@pytest.mark.parametrize("flag", [None, "", " \t "])
@pytest.mark.parametrize(
    "threads,threshold",
    [
        (7, 0),
        (8, 262144),
        (16, 262144),
        (31, 262144),
        (32, 2097152),
        (36, 2097152),
        (37, 0),
    ],
)
def test_inclusive_global_mean_boundaries(
    policy, monkeypatch, flag, threads, threshold
):
    """Default speculation disables at or below the per-thread mean-row threshold and enables above it."""
    monkeypatch.delenv("FQ_PRIMME_SPEC_MATVEC", raising=False)
    if flag is not None:
        monkeypatch.setenv("FQ_PRIMME_SPEC_MATVEC", flag)

    boundary = (threshold or 262144) * 4
    enabled, reason, override = decide(policy, boundary, threads)

    assert enabled == (threshold == 0)
    assert bool(reason) == bool(threshold)
    assert override is None
    assert decide(policy, boundary + 1, threads)[0]


@pytest.mark.parametrize(
    "flag,enabled", [("1", True), ("0", False), (" on ", True), ("false", False)]
)
@pytest.mark.parametrize("rows", [1, 262144 * 4, 2097152 * 4, 2097152 * 4 + 1])
def test_explicit_overrides(policy, monkeypatch, flag, enabled, rows):
    """Explicit FQ_PRIMME_SPEC_MATVEC values override the row-threshold heuristic."""
    monkeypatch.setenv("FQ_PRIMME_SPEC_MATVEC", flag)
    assert decide(policy, rows, 36) == (enabled, "", enabled)


@pytest.mark.parametrize(
    "changes",
    [
        {"k": 2},
        {"ncv": None},
        {"ncv": 12},
        {"method": "PRIMME_GD_plusK"},
        {"maxBlockSize": 2},
        {"which": "LA"},
    ],
)
def test_unrelated_options_keep_the_default(policy, monkeypatch, changes):
    """Solver options outside the bounded-default profile leave speculation enabled."""
    monkeypatch.delenv("FQ_PRIMME_SPEC_MATVEC", raising=False)
    assert decide(policy, 1, 36, **changes) == (True, "", None)


@pytest.mark.parametrize("block", [None, 1])
def test_default_and_one_vector_blocks(policy, monkeypatch, block):
    """Both unset and single-vector maxBlockSize trigger the bounded-default suppression."""
    monkeypatch.delenv("FQ_PRIMME_SPEC_MATVEC", raising=False)
    assert not decide(policy, 1, 36, maxBlockSize=block)[0]


@pytest.mark.parametrize("case", ["mpi", "cpu", "no-jacobi", "gpu-jacobi"])
def test_other_backends_and_preconditioners_do_not_query_threads(
    policy, monkeypatch, case
):
    """Non-NCCL backends, CPU matvec, and non-host-Jacobi paths skip OpenMP thread queries."""
    monkeypatch.delenv("FQ_PRIMME_SPEC_MATVEC", raising=False)
    H = operator(1, backend="mpi" if case == "mpi" else "nccl")
    H.supports_device_matvec = case != "cpu"
    callbacks = policy.SolverCallbacks(None if case == "no-jacobi" else object(), None)
    if case == "gpu-jacobi":
        callbacks.gpu_precond = object()

    backend = SimpleNamespace(
        openmp_max_threads=lambda: pytest.fail("unrelated thread query")
    )
    assert policy._host_speculation_mode(H, options(), callbacks, backend) == (
        case != "cpu",
        "",
        None,
    )


@pytest.mark.parametrize(
    "threads,mean_rows,enabled",
    [
        ([8, 36], 262144, False),
        ([8, 36], 262145, False),
        ([32, 36], 2097152, False),
        ([32, 36], 2097153, True),
        ([8, 16], 262145, True),
        ([7, 37], 1, True),
    ],
)
def test_unequal_rows_and_thread_counts_agree(
    policy, monkeypatch, threads, mean_rows, enabled
):
    """Ranks with heterogeneous thread counts and local rows agree on one collective speculation mode."""
    monkeypatch.delenv("FQ_PRIMME_SPEC_MATVEC", raising=False)

    def run(comm):
        rank = comm.Get_rank()
        H = operator(
            mean_rows * 2, ranks=2, local_rows=1 if rank == 0 else mean_rows * 2 - 1
        )
        H._comm = comm
        callbacks = policy.SolverCallbacks(object(), None)
        (
            callbacks.spec_matvec,
            callbacks.spec_matvec_reason,
            callbacks.spec_matvec_override,
        ) = policy._host_speculation_mode(
            H,
            options(),
            callbacks,
            SimpleNamespace(openmp_max_threads=lambda: threads[rank]),
        )
        policy._agree_eigensolver_setup(comm, False, callbacks)
        return callbacks.spec_matvec, callbacks.spec_matvec_reason

    results = run_collective(2, run)

    assert [result[0] for result in results] == [enabled, enabled]
    assert results[0][1] == results[1][1]


def test_conflicting_explicit_settings_raise_collectively(policy):
    """Disagreeing explicit FQ_PRIMME_SPEC_MATVEC overrides raise RuntimeError on every rank."""

    def run(comm):
        callbacks = policy.SolverCallbacks(object(), None)
        callbacks.spec_matvec = callbacks.spec_matvec_override = bool(comm.Get_rank())
        with pytest.raises(
            RuntimeError, match="FQ_PRIMME_SPEC_MATVEC differs across ranks"
        ):
            policy._agree_eigensolver_setup(comm, False, callbacks)

    run_collective(2, run)


def test_gpu_leg_does_not_apply_host_agreement(policy):
    """GPU-leg eigensolver setup ignores host speculation agreement."""
    callbacks = policy.SolverCallbacks(None, None)
    comm = SimpleNamespace(allgather=lambda value: [(True, False, "", None)] * 2)

    policy._agree_eigensolver_setup(comm, True, callbacks)

    assert not callbacks.spec_matvec


def test_suppression_preserves_overlap_and_logs_reason(policy, monkeypatch, caplog):
    """Suppressing speculation keeps matvec overlap active and logs the suppression reason."""
    monkeypatch.setattr(
        policy, "_host_overlap_mode", lambda H: (True, "nccl"), raising=False
    )
    callbacks = policy.SolverCallbacks(object(), None)
    callbacks.gpu_matvec = object()
    callbacks.spec_matvec_reason = "bounded default: mean rows <=2097152"
    H = operator(1, ranks=1)
    H._comm.Get_rank = lambda: 0

    with caplog.at_level(logging.INFO, logger=policy.logger.name):
        policy._host_leg_collective(H, callbacks, options())

    assert callbacks.overlap_matvec is callbacks.gpu_matvec
    assert not callbacks.spec_matvec
    assert "bounded default" in caplog.text and "matvec_overlap=on" in caplog.text


@pytest.mark.parametrize(
    "spec, overlap, gpu_precond, changes, expected_spec, total",
    [
        (True, True, False, {}, 2, 11),
        (False, True, False, {}, 0, 9),
        (True, False, False, {}, 0, 9),
        (True, True, True, {}, 0, 9),
        (True, True, False, {"k": 2}, 0, 10),
        (True, True, False, {"maxBlockSize": 2}, 0, 9),
        (True, True, False, {"ncv": 65}, 0, 131),
    ],
)
def test_host_memory_estimate(
    policy,
    monkeypatch,
    caplog,
    spec,
    overlap,
    gpu_precond,
    changes,
    expected_spec,
    total,
):
    """Host memory estimate logs accurate FP64 GiB breakdowns and obeys rank-tier log filtering."""
    monkeypatch.setattr(
        policy, "_host_overlap_mode", lambda H: (overlap, "test"), raising=False
    )
    callbacks = policy.SolverCallbacks(None if gpu_precond else object(), None)
    callbacks.gpu_matvec = object()
    callbacks.gpu_precond = object() if gpu_precond else None
    callbacks.spec_matvec = spec
    H = operator(7 * 2**27, local_rows=2**27)
    H._comm.Get_rank = lambda: 2
    H._comm.Dup = object

    with caplog.at_level(logging.INFO, logger=policy.logger.name):
        policy._host_leg_collective(H, callbacks, options(**changes))

    (record,) = caplog.records
    assert record.levelno == logging.INFO and record.gpu_rank == 2
    assert "host memory estimate (rank 2, FP64)" in record.message
    assert f"V+W={2 * changes.get('ncv', 4):.3f} GiB" in record.message
    assert f"working eigenvectors={changes.get('k', 1):.3f} GiB" in record.message
    assert f"spec T+Y={expected_spec:.3f} GiB" in record.message
    assert f"total additional={total:.3f} GiB" in record.message
    assert callbacks.spec_matvec == (spec and overlap)

    gpu_logging = load_module("_fq_memory_logging", "fulqrum/gpu/logging.py")
    assert not gpu_logging._TierFilter("summary", 0, {0}).filter(record)
    assert gpu_logging._TierFilter("summary", 0, None).filter(record)


def test_host_memory_uses_agreed_speculation(policy, monkeypatch, caplog):
    """Host memory estimate reflects the collectively agreed speculation flag rather than local state."""
    monkeypatch.setattr(
        policy, "_host_overlap_mode", lambda H: (True, "nccl"), raising=False
    )
    H = operator(3 * 2**26, ranks=2, local_rows=2**26)
    H._comm.Get_rank = lambda: 0
    H._comm.Dup = object
    H._comm.allgather = lambda value: [value, (False, False, "bounded default", None)]
    callbacks = policy.SolverCallbacks(
        object(), None, gpu_matvec=object(), spec_matvec=True
    )

    policy._agree_eigensolver_setup(H._comm, False, callbacks)
    with caplog.at_level(logging.INFO, logger=policy.logger.name):
        policy._host_leg_collective(H, callbacks, options())

    (record,) = [item for item in caplog.records if "memory estimate" in item.message]
    assert record.gpu_rank == 0
    assert "spec T+Y=0.000 GiB" in record.message
    assert "total additional=4.500 GiB" in record.message


@pytest.mark.parametrize("ncv", [None, 0, -1])
def test_host_memory_unknown_width(policy, caplog, ncv):
    """Unknown or non-positive ncv suppresses the host memory estimate log entry."""
    with caplog.at_level(logging.INFO, logger=policy.logger.name):
        policy._log_host_memory_estimate(
            operator(100), policy.SolverCallbacks(None, None), options(ncv=ncv)
        )

    assert not caplog.records
