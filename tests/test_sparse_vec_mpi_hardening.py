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

"""Unit tests for MPI thread-safety guards and buffer-protocol sparse gather."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from fulqrum.gpu.distributed import sparse_vec as sparse_mod
from fulqrum.gpu.distributed.dist_matvec_tile_resident import TileGPUResidentHamiltonian
from fulqrum.gpu.eigensolver import primme_distributed as pd


class _FakeOOMError(MemoryError):
    pass


class _FakeStream:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeDeviceCtx:
    def __init__(self, device_id=0):
        self.id = device_id

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeDeviceArray:
    def __init__(self, arr: np.ndarray):
        self._arr = arr
        self.size = arr.size
        self.dtype = arr.dtype

    def set(self, src):
        self._arr[...] = src

    def get(self, out=None):
        if out is not None:
            out[...] = self._arr
            return out
        return self._arr.copy()


def _make_fake_cupy(empty_hook=None):
    cupy = ModuleType("cupy")
    cuda = SimpleNamespace(
        Device=_FakeDeviceCtx,
        runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        memory=SimpleNamespace(OutOfMemoryError=_FakeOOMError),
    )
    cupy.cuda = cuda
    cupy.float64 = np.float64
    cupy.uint64 = np.uint64

    def _empty(shape, dtype=np.float64):
        if empty_hook is not None:
            empty_hook(shape, dtype)
        return _FakeDeviceArray(np.empty(shape, dtype=dtype))

    def _zeros(shape, dtype=np.float64):
        return _FakeDeviceArray(np.zeros(shape, dtype=dtype))

    cupy.empty = _empty
    cupy.zeros = _zeros
    return cupy


def _make_fake_mpi_module(thread_level: int):
    mpi_ns = SimpleNamespace(
        THREAD_SINGLE=0,
        THREAD_FUNNELED=1,
        THREAD_SERIALIZED=2,
        THREAD_MULTIPLE=3,
        MIN=min,
        SUM=sum,
        MAX=max,
        Query_thread=lambda: thread_level,
    )
    mod = ModuleType("mpi4py")
    mod.MPI = mpi_ns
    return mod, mpi_ns


class _SingleProcessFakeComm:
    def __init__(self, size: int = 2, rank: int = 0):
        self._size = size
        self._rank = rank

    def Get_size(self) -> int:
        return self._size

    def Get_rank(self) -> int:
        return self._rank

    def allreduce(self, value, op=None):
        return value


class _BufferGroup:
    def __init__(self, size: int):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=10.0)
        self.slots = [None] * size


class _BufferFakeComm:
    """In-process multi-rank communicator supporting buffer-protocol Allgather/Allgatherv."""

    def __init__(self, group: _BufferGroup, rank: int):
        self._group = group
        self._rank = rank
        self.allgather_buf_calls = 0
        self.allgatherv_calls = 0
        self.allgather_obj_calls = 0

    @classmethod
    def create(cls, size: int) -> list[_BufferFakeComm]:
        group = _BufferGroup(size)
        return [cls(group, rank) for rank in range(size)]

    def Get_size(self) -> int:
        return self._group.size

    def Get_rank(self) -> int:
        return self._rank

    def allgather(self, value):
        self.allgather_obj_calls += 1
        self._group.slots[self._rank] = value
        self._group.barrier.wait()
        out = list(self._group.slots)
        self._group.barrier.wait()
        return out

    def Allgather(self, sendbuf, recvbuf):  # noqa: N802
        self.allgather_buf_calls += 1
        self._group.slots[self._rank] = np.array(sendbuf, copy=True)
        self._group.barrier.wait()
        for r in range(self._group.size):
            recvbuf[r] = self._group.slots[r]
        self._group.barrier.wait()

    def Allgatherv(self, sendbuf, recvspec):  # noqa: N802
        self.allgatherv_calls += 1
        recvbuf, (counts, displs) = recvspec
        self._group.slots[self._rank] = np.array(sendbuf, copy=True).reshape(-1)
        self._group.barrier.wait()
        for r in range(self._group.size):
            cnt = int(counts[r])
            disp = int(displs[r])
            if cnt > 0:
                recvbuf[disp : disp + cnt] = self._group.slots[r][:cnt]
        self._group.barrier.wait()


def _make_packet(pairs: list[tuple[int, float]]) -> np.ndarray:
    arr = np.empty((len(pairs), 2), dtype=np.uint64)
    for i, (idx, val) in enumerate(pairs):
        arr[i, 0] = np.uint64(idx)
        arr[i, 1] = np.float64(val).view(np.uint64)
    return arr


# ---------------------------------------------------------------------------
# 1. _host_overlap_mode tests
# ---------------------------------------------------------------------------


def test_host_overlap_mode_nccl_funneled_probe_and_auto(monkeypatch):
    """Under MPI_THREAD_FUNNELED, overlap disables for probe mode but stays on for auto/off."""
    fake_mpi4py, _ = _make_fake_mpi_module(thread_level=1)  # MPI_THREAD_FUNNELED
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)
    monkeypatch.setenv("FQ_PRIMME_OVERLAP_MATVEC", "1")
    monkeypatch.setenv("FQ_DEBUG_MATVEC", "0")

    comm = _SingleProcessFakeComm(size=4, rank=0)

    H_probe = SimpleNamespace(
        _comm=comm,
        _backend_name="nccl",
        _recorder_settings=None,
        _sparse_mode="probe",
    )
    ok_probe, reason_probe = pd._host_overlap_mode(H_probe)
    assert ok_probe is False
    assert "FQ_MATVEC_WITH_SP_VEC=probe" in reason_probe
    assert "MPI_THREAD_MULTIPLE" in reason_probe

    H_auto = SimpleNamespace(
        _comm=comm,
        _backend_name="nccl",
        _recorder_settings=None,
        _sparse_mode="auto",
    )
    ok_auto, reason_auto = pd._host_overlap_mode(H_auto)
    assert ok_auto is True
    assert "worker MPI disabled" in reason_auto

    H_off = SimpleNamespace(
        _comm=comm,
        _backend_name="nccl",
        _recorder_settings=None,
        _sparse_mode="off",
    )
    ok_off, reason_off = pd._host_overlap_mode(H_off)
    assert ok_off is True
    assert "worker MPI disabled" in reason_off


# ---------------------------------------------------------------------------
# 2. _HostDirectMatvec worker thread allow_sparse_probe propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("allow_mpi", [False, True])
def test_host_direct_matvec_worker_passes_allow_sparse_probe(monkeypatch, allow_mpi):
    """Worker-thread matvec propagates allow_mpi to allow_sparse_probe while main thread keeps True."""
    fake_cupy = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setattr(pd, "_load_backend", lambda: SimpleNamespace())

    calls = []

    class _FakeH:
        def _matvec(self, d_x, *, out=None, allow_sparse_probe=True):
            calls.append(
                (
                    threading.current_thread() is threading.main_thread(),
                    allow_sparse_probe,
                )
            )
            out.set(d_x.get() * 2.0)

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.zeros_like(x)

    direct = pd._HostDirectMatvec(_FakeH(), n_local=x.size, allow_mpi=allow_mpi)

    # Synchronous main-thread call keeps allow_sparse_probe=True
    direct(x.ctypes.data, x.size, y.ctypes.data, y.size, 1)
    assert calls[-1] == (True, True)
    np.testing.assert_allclose(y, x * 2.0)

    # Overlapped worker-thread call passes allow_sparse_probe=allow_mpi
    y.fill(0.0)
    direct.start(x.ctypes.data, y.ctypes.data, spec=False)
    direct.wait(accept=True)
    assert calls[-1] == (False, allow_mpi)
    np.testing.assert_allclose(y, x * 2.0)


# ---------------------------------------------------------------------------
# 3. Fail-fast runtime guard for MPI collectives on worker thread
# ---------------------------------------------------------------------------


def test_mpi_thread_guard_raises_on_worker_without_thread_multiple():
    """MPI collectives on a worker thread fail fast unless MPI_THREAD_MULTIPLE is active."""
    _, mpi_funneled = _make_fake_mpi_module(thread_level=1)  # THREAD_FUNNELED
    _, mpi_multiple = _make_fake_mpi_module(thread_level=3)  # THREAD_MULTIPLE

    op = object.__new__(TileGPUResidentHamiltonian)
    op._comm = _SingleProcessFakeComm(size=2, rank=0)
    op._MPI = mpi_funneled
    op._d_build_error = None

    # Main thread is allowed
    op._assert_mpi_thread_safe()

    # Worker thread without MPI_THREAD_MULTIPLE must fail fast
    worker_exc = []

    def _run_worker():
        try:
            op._finish_cache_build(building_caches=True)
        except BaseException as exc:  # noqa: BLE001
            worker_exc.append(exc)

    t = threading.Thread(target=_run_worker)
    t.start()
    t.join()

    assert len(worker_exc) == 1
    assert isinstance(worker_exc[0], RuntimeError)
    assert "MPI_THREAD_MULTIPLE" in str(worker_exc[0])

    # Worker thread WITH MPI_THREAD_MULTIPLE passes the guard
    op._MPI = mpi_multiple
    passed = []

    def _run_worker_multiple():
        op._assert_mpi_thread_safe()
        passed.append(True)

    t2 = threading.Thread(target=_run_worker_multiple)
    t2.start()
    t2.join()

    assert passed == [True]


# ---------------------------------------------------------------------------
# 4. Buffer-protocol gather_sparse tests
# ---------------------------------------------------------------------------


def _run_gather_sparse_ranks(monkeypatch, per_rank_probes, limit, oom_ranks=()):
    oom_set = set(oom_ranks)
    tls = threading.local()

    def _empty_hook(shape, dtype):
        if getattr(tls, "rank", None) in oom_set:
            raise _FakeOOMError("simulated scratch OOM")

    fake_cupy = _make_fake_cupy(empty_hook=_empty_hook)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    fake_kl = ModuleType("fulqrum.gpu.distributed.kernel_launch")

    def _sparse_probe(vector, lim):
        action = per_rank_probes[tls.rank]
        if isinstance(action, BaseException):
            raise action
        return action

    fake_kl.sparse_probe = _sparse_probe
    monkeypatch.setitem(sys.modules, "fulqrum.gpu.distributed.kernel_launch", fake_kl)

    comms = _BufferFakeComm.create(len(per_rank_probes))

    def _rank_fn(rank: int):
        tls.rank = rank
        op = SimpleNamespace(
            _comm=comms[rank],
            _sparse_eligible=True,
            _sparse_amplitude_limit=1e300,
            _compute_stream=_FakeStream(),
            _n_a_local=4,
            _n_b_local=4,
        )
        timing = {}
        result = sparse_mod.gather_sparse(op, None, limit, timing)
        return result, timing, comms[rank]

    with ThreadPoolExecutor(max_workers=len(per_rank_probes)) as pool:
        futures = [pool.submit(_rank_fn, r) for r in range(len(per_rank_probes))]
        return [f.result() for f in futures]


def test_gather_sparse_buffer_miss_uses_one_allgather(monkeypatch):
    """Sparse miss (total nnz > limit) returns None after a single buffer Allgather."""
    # Total nonzeros = 5 + 4 + 0 + 0 = 9 > limit=8 -> miss
    probes = [
        _make_packet([(i, float(i + 1)) for i in range(5)]),
        _make_packet([(i, float(i + 1)) for i in range(4)]),
        _make_packet([]),
        None,
    ]

    results = _run_gather_sparse_ranks(monkeypatch, probes, limit=8)

    for res, _timing, comm in results:
        assert res is None
        assert comm.allgather_buf_calls == 1
        assert comm.allgatherv_calls == 0
        assert comm.allgather_obj_calls == 0


def test_gather_sparse_buffer_hit_uses_one_allgather_and_one_allgatherv(monkeypatch):
    """Sparse hit sorts per-rank columns using one buffer Allgather and one Allgatherv."""
    probes = [
        _make_packet([(10, 1.5), (3, -2.25)]),
        _make_packet([]),  # empty rank
        _make_packet([(7, 0.5)]),
        _make_packet([]),  # empty rank
    ]
    expected = [
        [(3, -2.25), (10, 1.5)],
        [],
        [(7, 0.5)],
        [],
    ]

    results = _run_gather_sparse_ranks(monkeypatch, probes, limit=8)

    for res, timing, comm in results:
        assert res is not None
        assert res.columns == expected
        assert res.scratch is not None
        assert timing["sparse_nnz"] == 3
        assert comm.allgather_buf_calls == 1
        assert comm.allgatherv_calls == 1
        assert comm.allgather_obj_calls == 0


def test_gather_sparse_buffer_error_raises_across_all_ranks(monkeypatch):
    """A probe exception on one rank is exchanged and raised collectively on every rank."""
    probes = [
        _make_packet([(1, 1.0)]),
        ValueError("bad probe on rank 1"),
        _make_packet([]),
        _make_packet([(2, 2.0)]),
    ]
    tls = threading.local()
    fake_cupy = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    fake_kl = ModuleType("fulqrum.gpu.distributed.kernel_launch")

    def _sparse_probe(vector, lim):
        action = probes[tls.rank]
        if isinstance(action, BaseException):
            raise action
        return action

    fake_kl.sparse_probe = _sparse_probe
    monkeypatch.setitem(sys.modules, "fulqrum.gpu.distributed.kernel_launch", fake_kl)

    comms = _BufferFakeComm.create(len(probes))

    def _rank_fn(rank: int):
        tls.rank = rank
        op = SimpleNamespace(
            _comm=comms[rank],
            _sparse_eligible=True,
            _sparse_amplitude_limit=1e300,
            _compute_stream=_FakeStream(),
            _n_a_local=4,
            _n_b_local=4,
        )
        with pytest.raises(ValueError, match="rank 1: bad probe on rank 1"):
            sparse_mod.gather_sparse(op, None, 8, {})
        return comms[rank]

    with ThreadPoolExecutor(max_workers=len(probes)) as pool:
        rank_comms = [f.result() for f in [pool.submit(_rank_fn, r) for r in range(4)]]

    for comm in rank_comms:
        assert comm.allgather_buf_calls == 1
        assert comm.allgatherv_calls == 0
        assert comm.allgather_obj_calls == 1


def test_gather_sparse_buffer_scratch_oom_falls_back_cleanly(monkeypatch):
    """A scratch OOM on any rank makes all ranks fall back to None without Allgatherv."""
    probes = [
        _make_packet([(1, 1.0)]),
        _make_packet([(2, 2.0)]),
        _make_packet([]),
        _make_packet([(3, 3.0)]),
    ]

    # Rank 2 hits scratch OOM while total=3 <= limit=8
    results = _run_gather_sparse_ranks(monkeypatch, probes, limit=8, oom_ranks=(2,))

    for res, _timing, comm in results:
        assert res is None
        assert comm.allgather_buf_calls == 1
        assert comm.allgatherv_calls == 0
        assert comm.allgather_obj_calls == 0
