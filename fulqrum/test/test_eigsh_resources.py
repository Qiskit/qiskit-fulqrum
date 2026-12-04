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


import logging
import threading
import time
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm
from fulqrum.gpu.eigensolver import primme_distributed as pd


class _Duplicate:
    def __init__(self):
        self.freed = 0

    def Free(self):  # noqa: N802
        self.freed += 1


class _Comm:
    def __init__(self, size=2):
        self.duplicates = []
        self.size = size
        self.aborts = []

    def Get_rank(self):  # noqa: N802
        return 0

    def Get_size(self):  # noqa: N802
        return self.size

    def Abort(self, errorcode=1):  # noqa: N802
        self.aborts.append(errorcode)

    def allgather(self, value):
        return [value, value]

    def Dup(self):  # noqa: N802
        duplicate = _Duplicate()
        self.duplicates.append(duplicate)
        return duplicate


def _operator(comm):
    return SimpleNamespace(
        shape=(6, 6),
        n_local=3,
        _comm=comm,
        _matvec=lambda vector: vector,
        supports_device_matvec=True,
    )


def _solver_error(code):
    error = RuntimeError(f"PRIMME failed with error code {code}")
    error.primme_code = code
    return error


def _run_overlap_solve(monkeypatch, comm, error):
    def eigsh(H, *args, **kwargs):
        # One rank needs no overlap communicator.
        expected = 1 if comm.Get_size() > 1 else 0
        assert len(comm.duplicates) == expected
        assert all(duplicate.freed == 0 for duplicate in comm.duplicates)
        if error is not None:
            raise error
        return np.zeros(1)

    backend = SimpleNamespace(eigsh=eigsh, gpu_backend_available=lambda: False)
    monkeypatch.setattr(pd, "_load_backend", lambda: backend)
    monkeypatch.setattr(pd, "_make_host_direct_matvec", lambda H, n: object())
    monkeypatch.setattr(pd, "_host_overlap_mode", lambda H: (True, "stubbed"))
    monkeypatch.setattr(pd, "_GuardedOverlap", lambda inner, comm: inner)
    monkeypatch.setattr(pd, "_abort_on_rank_error", lambda fn, comm, what: fn)
    H = _operator(comm)
    if error is None:
        pd.distributed_primme_eigsh(H, k=1, gpu=False)
    else:
        with pytest.raises(RuntimeError, match="PRIMME failed"):
            pd.distributed_primme_eigsh(H, k=1, gpu=False)


@pytest.mark.parametrize(
    "size, error",
    [
        (2, None),
        (2, _solver_error(-3)),
        (1, _solver_error(-1)),
        (2, RuntimeError("PRIMME failed: setup failed on every rank")),
    ],
    ids=["returns", "not_converged", "single_rank_error", "error_on_every_rank"],
)
def test_the_overlap_communicator_is_freed_once(monkeypatch, size, error):
    comm = _Comm(size)
    _run_overlap_solve(monkeypatch, comm, error)
    assert comm.aborts == []
    assert [duplicate.freed for duplicate in comm.duplicates] == (
        [1] if size > 1 else []
    )


def test_a_one_rank_primme_error_aborts_without_freeing(monkeypatch, capsys):
    # The other ranks still wait in a PRIMME reduction: abort, and do not call
    # the collective Comm.Free.
    comm = _Comm(2)
    _run_overlap_solve(monkeypatch, comm, _solver_error(-1))
    assert comm.aborts == [1]
    assert [duplicate.freed for duplicate in comm.duplicates] == [0]
    err = capsys.readouterr().err
    assert "PRIMME solve failed on rank 0" in err and "Aborting the MPI job" in err


@pytest.mark.parametrize("setting, expected", [("on", True), ("0", False)])
def test_host_gpu_preconditioner_follows_the_config(monkeypatch, setting, expected):
    seen = {}

    def precond(diagonal, n_local, tile):
        seen["tile"] = tile
        return "gpu precond"

    pool = SimpleNamespace(free_all_blocks=lambda: None)
    fake_cupy = SimpleNamespace(get_default_memory_pool=lambda: pool)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setattr(pd, "_make_host_gpu_precond", precond)
    monkeypatch.setenv("FQ_PRIMME_GPU_PRECOND", setting)
    monkeypatch.setenv("FQ_PRIMME_GPU_PRECOND_TILE", "4096")
    H = SimpleNamespace(_comm=LocalComm.create(1)[0])
    callbacks = pd._host_leg_local(H, 3, np.ones(3), None)
    assert (callbacks.gpu_precond == "gpu precond") is expected
    assert seen == ({"tile": 4096} if expected else {})


def test_invalid_preconditioner_setting_is_rejected(monkeypatch):
    monkeypatch.setenv("FQ_PRIMME_GPU_PRECOND", "maybe")
    H = SimpleNamespace(_comm=LocalComm.create(1)[0])
    with pytest.raises(ValueError, match="FQ_PRIMME_GPU_PRECOND"):
        pd._host_leg_local(H, 3, np.ones(3), None)


def test_gpu_preconditioner_reports_that_it_disables_spec(monkeypatch):
    pool = SimpleNamespace(free_all_blocks=lambda: None)
    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool)
    )
    monkeypatch.setattr(pd, "_make_host_gpu_precond", lambda d, n, t: "gpu precond")
    monkeypatch.setattr(pd, "_make_host_direct_matvec", lambda H, n: object())
    monkeypatch.setattr(pd, "_host_overlap_mode", lambda H: (True, "stubbed"))
    monkeypatch.setenv("FQ_PRIMME_GPU_PRECOND", "1")
    monkeypatch.setenv("FQ_PRIMME_SPEC_MATVEC", "1")
    H = _operator(LocalComm.create(1)[0])
    callbacks = pd._host_leg_local(H, 3, np.ones(3), None)
    records = []
    handler = logging.Handler(level=logging.INFO)
    handler.emit = records.append
    level = pd.logger.level
    pd.logger.addHandler(handler)
    pd.logger.setLevel(logging.INFO)
    try:
        pd._host_leg_collective(H, callbacks)
    finally:
        pd.logger.removeHandler(handler)
        pd.logger.setLevel(level)
    messages = [record.getMessage() for record in records]
    assert any("disables speculative matvecs" in m for m in messages), messages
    assert any("spec_matvec=off (GPU preconditioner)" in m for m in messages)
    assert callbacks.spec_matvec is True


class _SlowMatvec:
    def __init__(self, seconds):
        self.seconds = seconds
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=time.sleep, args=(self.seconds,))
        self.thread.start()

    def close(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()


class _AbortRecorder:
    def __init__(self, size):
        self.size = size
        self.aborts = []

    def Get_rank(self):  # noqa: N802
        return 0

    def Get_size(self):  # noqa: N802
        return self.size

    def Abort(self, errorcode=1):  # noqa: N802
        self.aborts.append(errorcode)


def _guarded(inner, comm):
    inner.input_done = inner.wait = inner.stats = inner.dot = lambda *a: None
    return pd._GuardedOverlap(inner, comm)


def test_a_stuck_overlap_thread_aborts_a_distributed_job(monkeypatch, capsys):
    monkeypatch.setenv("FQ_PRIMME_CLOSE_TIMEOUT_S", "0.2")
    inner, comm = _SlowMatvec(2.0), _AbortRecorder(2)
    guarded = _guarded(inner, comm)
    inner.start()
    started = time.perf_counter()
    guarded.close()
    assert time.perf_counter() - started < 1.5
    assert comm.aborts == [1]
    assert "did not finish on rank 0 within 0.2 s" in capsys.readouterr().err
    inner.thread.join()


def test_a_finished_overlap_thread_closes_without_aborting(monkeypatch):
    monkeypatch.setenv("FQ_PRIMME_CLOSE_TIMEOUT_S", "5")
    inner, comm = _SlowMatvec(0.05), _AbortRecorder(2)
    guarded = _guarded(inner, comm)
    inner.start()
    guarded.close()
    assert comm.aborts == []


def test_a_single_rank_close_waits_for_the_thread(monkeypatch):
    monkeypatch.setenv("FQ_PRIMME_CLOSE_TIMEOUT_S", "0.01")
    inner, comm = _SlowMatvec(0.3), _AbortRecorder(1)
    guarded = _guarded(inner, comm)
    inner.start()
    guarded.close()
    assert comm.aborts == [] and not inner.thread.is_alive()


def test_host_direct_close_reports_a_running_thread():
    direct = object.__new__(pd._HostDirectMatvec)
    direct._thread = threading.Thread(target=time.sleep, args=(0.5,))
    direct._thread.start()
    assert direct.close(timeout=0.01) is False and direct._thread is not None
    assert direct.close() is True and direct._thread is None


def test_pooled_basis_flag_warns_on_the_host_leg(monkeypatch, caplog):
    H = SimpleNamespace(_comm=_Comm())
    monkeypatch.delenv("FQ_PRIMME_POOLED_BASIS", raising=False)
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        pd._warn_pooled_basis_on_host_leg(H)
    assert caplog.records == []

    monkeypatch.setenv("FQ_PRIMME_POOLED_BASIS", "1")
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        pd._warn_pooled_basis_on_host_leg(H)
    assert len(caplog.records) == 1
    text = caplog.records[0].getMessage()
    assert "FQ_PRIMME_POOLED_BASIS" in text and "host leg" in text


def test_pooled_basis_flag_warning_is_only_logged_on_rank_zero(monkeypatch, caplog):
    comm = _Comm()
    comm.Get_rank = lambda: 3
    monkeypatch.setenv("FQ_PRIMME_POOLED_BASIS", "1")
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        pd._warn_pooled_basis_on_host_leg(SimpleNamespace(_comm=comm))
    assert caplog.records == []


_GIB = 2**30


class _Runtime:
    class CUDARuntimeError(Exception):
        pass

    free = 100 * _GIB
    attributes: dict = None  # set by _fake_cupy

    @classmethod
    def memGetInfo(cls):  # noqa: N802
        return cls.free, 184 * _GIB

    @classmethod
    def deviceGetAttribute(cls, attribute, device):  # noqa: N802
        value = cls.attributes.get(attribute, 0)
        if isinstance(value, Exception):
            raise value
        return value


def _fake_cupy(monkeypatch, free_gib=100, attributes=None):
    _Runtime.free = int(free_gib * _GIB)
    _Runtime.attributes = dict(attributes or {})
    cupy = SimpleNamespace(
        cuda=SimpleNamespace(runtime=_Runtime, Device=lambda: SimpleNamespace(id=0)),
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    return cupy


@pytest.mark.parametrize(
    "value, ok",
    [(1, True), (0, False), (_Runtime.CUDARuntimeError("no attribute"), False)],
)
def test_pooled_basis_needs_a_coherent_host_link(monkeypatch, value, ok):
    _fake_cupy(
        monkeypatch, attributes={pd._CUDA_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES: value}
    )
    if ok:
        pd._check_coherent_host_link()
    else:
        with pytest.raises(RuntimeError, match="NVLink-C2C"):
            pd._check_coherent_host_link()


def test_pooled_basis_needs_ncv(monkeypatch):
    _fake_cupy(monkeypatch)
    monkeypatch.setenv("FQ_PRIMME_POOLED_BASIS", "1")
    options = SimpleNamespace(ncv=None, k=1)
    with pytest.raises(ValueError, match="needs ncv"):
        pd._gpu_leg_callbacks(SimpleNamespace(), 8, options, None, None)


@pytest.mark.parametrize(
    "method, ok", [("PRIMME_GD_Olsen_plusK", True), ("PRIMME_JDQMR", False)]
)
def test_pooled_basis_rejects_methods_with_more_local_vectors(monkeypatch, method, ok):
    _fake_cupy(
        monkeypatch, attributes={pd._CUDA_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES: 0}
    )
    monkeypatch.setenv("FQ_PRIMME_POOLED_BASIS", "1")
    options = SimpleNamespace(ncv=4, k=1, method=method)
    # A supported method passes the method check and fails the NVLink-C2C check.
    match = "NVLink-C2C" if ok else "does not support method='PRIMME_JDQMR'"
    with pytest.raises((RuntimeError, ValueError), match=match):
        pd._gpu_leg_callbacks(SimpleNamespace(), 8, options, None, None)


class _PoolBackend:
    """Stands in for the native pooled-basis bindings."""

    def __init__(self, ok=True, why="", taken=2, host_gib=60, free_gib=1000):
        self.ok, self.why, self.taken = ok, why, taken
        self.calls, self.released = [], 0
        self.parts = []
        self.host_gib, self.free_gib = host_gib, free_gib

    def pooled_basis_plan(self, nbytes, count, budget):
        return True, "", int(self.host_gib * _GIB), 0, int(self.free_gib * _GIB)

    def pooled_basis_reserve(self, nbytes, count, budget):
        self.calls.append((nbytes, count, budget))
        if self.ok:
            device = min(nbytes, budget)
            self.parts = [(device, nbytes - device), (0, nbytes)]
        return self.ok, self.why

    def pooled_basis_state(self):
        return len(self.parts), self.taken, list(self.parts)

    def pooled_basis_release(self):
        self.released += 1
        self.parts = []


def _reserve(monkeypatch, backend, comm=None, free_gib=100, off=False):
    _fake_cupy(monkeypatch, free_gib=free_gib)
    monkeypatch.setattr(pd, "_load_backend", lambda: backend)
    monkeypatch.setattr(pd, "_cpus_off_gpu_node", lambda node: off)
    H = SimpleNamespace(n_local=10**9, _comm=comm or _Comm())
    pd._reserve_pooled_basis(H, SimpleNamespace(ncv=4))


def test_pooled_basis_budget_is_free_memory_minus_the_reserve(monkeypatch):
    monkeypatch.delenv("FQ_PRIMME_HBM_BUDGET_GB", raising=False)
    monkeypatch.delenv("FQ_PRIMME_HBM_RESERVE_GB", raising=False)
    backend = _PoolBackend()
    _reserve(monkeypatch, backend, free_gib=100)
    assert backend.calls == [(32 * 10**9, 2, 96 * _GIB)]
    monkeypatch.setenv("FQ_PRIMME_HBM_RESERVE_GB", "10")
    backend = _PoolBackend()
    _reserve(monkeypatch, backend, free_gib=100)
    assert backend.calls[0][2] == 90 * _GIB
    monkeypatch.setenv("FQ_PRIMME_HBM_BUDGET_GB", "7.5")
    backend = _PoolBackend()
    _reserve(monkeypatch, backend, free_gib=100)
    assert backend.calls[0][2] == int(7.5 * _GIB)


def test_pooled_basis_logs_the_layout_and_off_socket_ranks(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=pd.logger.name):
        _reserve(monkeypatch, _PoolBackend(), off=True)
    assert "PRIMME pooled basis: 2 arrays of 29.8 GiB per rank" in caplog.text
    assert "2 rank(s) may run on CPUs outside the host NUMA node" in caplog.text


class _OneRankFails(_Comm):
    """Two ranks; the other one plans fine but then fails to place its arrays."""

    def allgather(self, value):
        if isinstance(value[0], str):  # the plans: (host, ok, reason, ...)
            return [value, ("node-b",) + tuple(value[1:])]
        return [
            value,
            (False, "cuMemCreate of the device part failed", "node-b", 0, 0, False),
        ]


def test_a_failure_on_one_rank_raises_on_every_rank_and_releases(monkeypatch):
    backend = _PoolBackend()
    with pytest.raises(
        RuntimeError, match="could not place the pooled PRIMME basis"
    ) as info:
        _reserve(monkeypatch, backend, comm=_OneRankFails())
    assert "rank 1 (node-b): cuMemCreate of the device part failed" in str(info.value)
    assert backend.released == 1


def test_a_local_failure_raises_with_its_reason(monkeypatch):
    backend = _PoolBackend(ok=False, why="the host part of the basis needs 50.0 GiB")
    with pytest.raises(RuntimeError, match="needs 50.0 GiB"):
        _reserve(monkeypatch, backend)
    assert backend.released == 0


@pytest.mark.parametrize("taken, warns", [(2, False), (1, True)])
def test_release_warns_when_primme_did_not_take_the_arrays(caplog, taken, warns):
    backend = _PoolBackend(taken=taken)
    backend.parts = [(1, 1), (0, 2)]
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        pd._release_pooled_basis(backend)
    assert backend.released == 1
    assert ("PRIMME took 1 of the 2 pooled basis arrays" in caplog.text) is warns


def test_ranks_on_one_numa_node_short_of_free_memory_get_a_warning(monkeypatch, caplog):
    # the fake communicator has two ranks on the same host and NUMA node:
    # 60 GiB each, 100 GiB free -> a warning; the reservation still runs
    backend = _PoolBackend(host_gib=60, free_gib=100)
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        _reserve(monkeypatch, backend)
    assert (
        "NUMA node 0: 2 rank(s) need 120.0 GiB of host memory, 100.0 GiB free"
        in caplog.text
    )
    assert len(backend.calls) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=pd.logger.name):
        _reserve(monkeypatch, _PoolBackend(host_gib=60, free_gib=120))
    assert "GiB free" not in caplog.text


def test_a_rank_that_cannot_plan_stops_every_rank(monkeypatch):
    class _NoPlan(_PoolBackend):
        def pooled_basis_plan(self, nbytes, count, budget):
            return (
                False,
                "the CUDA driver does not provide the virtual memory API",
                0,
                -1,
                -1,
            )

    backend = _NoPlan()
    with pytest.raises(RuntimeError, match="virtual memory API"):
        _reserve(monkeypatch, backend)
    assert backend.calls == []


def test_plan_problems_group_by_host_and_numa_node():
    gib = _GIB
    plans = [
        ("a", True, "", 60 * gib, 0, 100 * gib),
        ("a", True, "", 60 * gib, 0, 90 * gib),  # same node: the smaller reading counts
        ("a", True, "", 60 * gib, 1, 100 * gib),
        ("b", True, "", 60 * gib, 0, 100 * gib),
        ("c", False, "no VMM", 0, -1, -1),
        ("d", True, "", 60 * gib, -1, -1),  # unknown node: not checked
    ]
    failed, short = pd._pooled_basis_plan_problems(plans)
    assert failed == ["rank 4 (c): no VMM"]
    assert short == [
        "a NUMA node 0: 2 rank(s) need 120.0 GiB of host memory, 90.0 GiB free"
    ]
