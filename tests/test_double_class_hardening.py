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

"""Targeted hardening tests for P2 double-class transient workspace and OOM fallback."""

from __future__ import annotations

import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


class _FakeOutOfMemoryError(MemoryError):
    def __init__(self, size: int, total: int):
        super().__init__(
            f"Out of memory allocating {size:,} bytes (allocated so far: {total:,} bytes)."
        )
        self.size = size
        self.total = total


class _FakeStream:
    def __init__(self):
        self.ptr = 1234
        self.synced = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def synchronize(self):
        self.synced += 1


class _FakeDeviceArray:
    def __init__(self, data: np.ndarray):
        self._data = np.asarray(data)
        self.shape = self._data.shape
        self.size = self._data.size
        self.dtype = self._data.dtype
        self.nbytes = self._data.nbytes
        self.data = SimpleNamespace(ptr=4096)

    def __getitem__(self, item):
        val = self._data[item]
        if isinstance(val, np.ndarray):
            return _FakeDeviceArray(val)
        return val

    def get(self):
        return self._data


class _FakeFlags:
    c_contiguous = True


class _FakeLargeArray:
    """Lightweight array stub whose len() exceeds NATIVE_MAX_COUNT without allocating."""

    def __init__(self, length: int, dtype, shape=None):
        self._length = length
        self.dtype = np.dtype(dtype)
        self.shape = shape if shape is not None else (length,)
        self.flags = _FakeFlags()

    def __len__(self):
        return self._length


def _make_fake_cupy(free_bytes: int, total_bytes: int, pool_free_bytes: int = 0):
    default_pool = SimpleNamespace(
        free_bytes=lambda: pool_free_bytes,
        free_all_blocks=Mock(),
    )
    empty_mock = Mock(
        side_effect=lambda shape, dtype=np.float64: _FakeDeviceArray(
            np.zeros(shape, dtype=dtype)
        )
    )
    zeros_mock = Mock(
        side_effect=lambda shape, dtype=np.int32: _FakeDeviceArray(
            np.zeros(shape, dtype=dtype)
        )
    )
    cuda = SimpleNamespace(
        runtime=SimpleNamespace(memGetInfo=lambda: (free_bytes, total_bytes)),
        memory=SimpleNamespace(OutOfMemoryError=_FakeOutOfMemoryError),
        MemoryPool=Mock(),
        using_allocator=nullcontext,
    )
    fake_cupy = SimpleNamespace(
        cuda=cuda,
        get_default_memory_pool=lambda: default_pool,
        empty=empty_mock,
        zeros=zeros_mock,
        float64=np.float64,
        int32=np.int32,
        int64=np.int64,
        uint64=np.uint64,
    )
    return fake_cupy, default_pool


def test_double_class_tables_native_limit_and_allow_cupy_fallback(monkeypatch):
    """double_class_tables respects NATIVE_MAX_COUNT and returns None instead of entering CuPy fallback when disabled."""
    from fulqrum.gpu.distributed import doubles_classes

    assert doubles_classes.NATIVE_MAX_COUNT == 2**31 - 1 - 256

    fake_xp = SimpleNamespace(
        int64=np.int64,
        asarray=Mock(side_effect=AssertionError("should not enter CuPy fallback")),
    )
    offsets = _FakeLargeArray(doubles_classes.NATIVE_MAX_COUNT + 1, np.int64)
    columns = _FakeLargeArray(10, np.int32)
    values = _FakeLargeArray(10, np.float64)
    out_strings = _FakeLargeArray(doubles_classes.NATIVE_MAX_COUNT, np.uint64)
    src_strings = _FakeLargeArray(10, np.uint64)

    result = doubles_classes.double_class_tables(
        offsets,
        columns,
        values,
        out_strings,
        src_strings,
        min_size=4,
        xp=fake_xp,
        unique_edges=True,
        allow_cupy_fallback=False,
    )
    assert result is None
    fake_xp.asarray.assert_not_called()

    # Non-int32 columns also fail native eligibility and return None when fallback disabled.
    small_offsets = np.array([0, 2], dtype=np.int64)
    bad_columns = np.array([0, 1], dtype=np.int64)
    small_values = np.array([1.0, 2.0], dtype=np.float64)
    small_strings = np.array([1, 2], dtype=np.uint64)
    assert (
        doubles_classes.double_class_tables(
            small_offsets,
            bad_columns,
            small_values,
            small_strings[:1],
            small_strings,
            min_size=2,
            xp=fake_xp,
            allow_cupy_fallback=False,
        )
        is None
    )
    fake_xp.asarray.assert_not_called()

    # With allow_cupy_fallback=True (default), the Python/CuPy fallback path is entered.
    with pytest.raises(AssertionError, match="should not enter CuPy fallback"):
        doubles_classes.double_class_tables(
            small_offsets,
            bad_columns,
            small_values,
            small_strings[:1],
            small_strings,
            min_size=2,
            xp=fake_xp,
            allow_cupy_fallback=True,
        )
    fake_xp.asarray.assert_called_once()


def test_beta_double_class_oom_overflow_and_ineligible_fallback(monkeypatch, caplog):
    """_beta_double_class falls back cleanly to CSR and logs a warning on OOM, OverflowError, or native ineligibility."""
    from fulqrum.gpu.distributed import dist_matvec_tile_resident as mod
    from fulqrum.gpu.distributed import doubles_classes

    fake_cupy, _ = _make_fake_cupy(
        free_bytes=128 * 2**20, total_bytes=80 * 2**30, pool_free_bytes=64 * 2**20
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    logger = logging.getLogger("test.beta_double_class_hardening")
    stream = _FakeStream()
    stub = SimpleNamespace(
        _bbbb_class_enabled=True,
        _bbbb_class_state={},
        _bbbb_class_min=4,
        _bbbb_class_alpha_group=1,
        _bbbb_class_bytes=0,
        _rank=3,
        _n_b_local=2,
        _b0=0,
        _d_beta_uniq=_FakeDeviceArray(np.array([1, 2], dtype=np.uint64)),
        _rank_tiles={
            1: (0, 2, 0, 2, 0, 0),
            2: (0, 2, 0, 2, 0, 0),
            4: (0, 2, 0, 2, 0, 0),
        },
        _planning_stream=lambda: stream,
        _logger=logger,
    )
    view = {
        "d_beta4_ptr": _FakeDeviceArray(np.array([0, 1, 2], dtype=np.int64)),
        "d_beta4_j": _FakeDeviceArray(np.array([0, 1], dtype=np.int32)),
    }
    caches = {"bbbb": _FakeDeviceArray(np.array([1.0, 2.0], dtype=np.float64))}

    # Case 1: OutOfMemoryError -> clean CSR fallback + warning
    oom_mock = Mock(side_effect=_FakeOutOfMemoryError(512 * 2**20, 80 * 2**30))
    monkeypatch.setattr(doubles_classes, "double_class_tables", oom_mock)

    with caplog.at_level(logging.WARNING, logger=logger.name):
        got = mod.TileGPUResidentHamiltonian._beta_double_class(
            stub, 1, view, caches, True
        )

    assert got is None
    assert stub._bbbb_class_state[1] is None
    assert oom_mock.call_args.kwargs["allow_cupy_fallback"] is False
    assert any(
        "rank=3" in r.getMessage()
        and "src=1" in r.getMessage()
        and "CSR" in r.getMessage()
        and "192.0 MiB" in r.getMessage()
        for r in caplog.records
    )

    # Case 2: OverflowError -> clean CSR fallback + warning
    caplog.clear()
    ovf_mock = Mock(side_effect=OverflowError("class tables exceed limit"))
    monkeypatch.setattr(doubles_classes, "double_class_tables", ovf_mock)

    with caplog.at_level(logging.WARNING, logger=logger.name):
        got = mod.TileGPUResidentHamiltonian._beta_double_class(
            stub, 2, view, caches, True
        )

    assert got is None
    assert stub._bbbb_class_state[2] is None
    assert any(
        "src=2" in r.getMessage() and "CSR" in r.getMessage() for r in caplog.records
    )

    # Case 3: Native eligibility exceeded (returns None) -> clean CSR fallback + warning
    caplog.clear()
    none_mock = Mock(return_value=None)
    monkeypatch.setattr(doubles_classes, "double_class_tables", none_mock)

    with caplog.at_level(logging.WARNING, logger=logger.name):
        got = mod.TileGPUResidentHamiltonian._beta_double_class(
            stub, 4, view, caches, True
        )

    assert got is None
    assert stub._bbbb_class_state[4] is None
    assert any(
        "src=4" in r.getMessage() and "CSR" in r.getMessage() for r in caplog.records
    )


def test_alpha_double_class_values_precheck_and_oom_fallback(monkeypatch, caplog):
    """_alpha_double_class rejects oversized unpacks before allocation and falls back to SELL on OOM."""
    from fulqrum.gpu.distributed import dist_matvec_tile_resident as mod
    from fulqrum.gpu.distributed import doubles_classes

    # Stub kernel_launch.unpack_sell and tile_tables.SELL_SLICE_ROWS without CUDA runtime
    unpack_mock = Mock()
    monkeypatch.setitem(
        sys.modules,
        "fulqrum.gpu.distributed.kernel_launch",
        SimpleNamespace(unpack_sell=unpack_mock),
    )
    monkeypatch.setitem(
        sys.modules,
        "fulqrum.gpu.distributed.tile_tables",
        SimpleNamespace(SELL_SLICE_ROWS=32),
    )

    logger = logging.getLogger("test.alpha_double_class_hardening")
    stream = _FakeStream()
    stub = SimpleNamespace(
        _aaaa_class_enabled=True,
        _aaaa_class_state={},
        _bbbb_class_state={},
        _aaaa_class_min=4,
        _bbbb_class_min=4,
        _bbbb_class_alpha_group=1,
        _aaaa_class_slab=64,
        _aaaa_class_scratch=None,
        _aaaa_leftover_xt=False,
        _aaaa_slab_identity=None,
        _rank=5,
        _n_a_local=2,
        _n_b_local=2,
        _a0=0,
        _n_a_peer_max=2,
        _alpha_bra=np.array([1, 2], dtype=np.uint64),
        _beta_bra=np.array([1, 2], dtype=np.uint64),
        _alpha_uniq=np.array([1, 2], dtype=np.uint64),
        _beta_uniq=np.array([1, 2], dtype=np.uint64),
        _d_alpha_uniq=_FakeDeviceArray(np.array([1, 2], dtype=np.uint64)),
        _rank_tiles={1: (0, 2, 0, 2, 0, 0), 2: (0, 2, 0, 2, 0, 0)},
        _planning_stream=lambda: stream,
        _logger=logger,
    )

    # Case 1: values pre-check triggers BEFORE cupy.empty(nnz) is called
    nnz_huge = 10_000_000  # 80 MB required
    fake_cupy, _ = _make_fake_cupy(
        free_bytes=16 * 2**20, total_bytes=80 * 2**30, pool_free_bytes=0
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    view_huge = {
        "d_alpha4_ptr": _FakeDeviceArray(np.array([0, 1, nnz_huge], dtype=np.int64)),
        "d_alpha4_j": _FakeDeviceArray(np.array([0, 1], dtype=np.int32)),
        "d_alpha4_sell_off": _FakeDeviceArray(np.array([0, 2], dtype=np.int64)),
        "d_alpha4_sell_len": _FakeDeviceArray(np.array([1, 1], dtype=np.int32)),
        "d_alpha4_sell_j": _FakeDeviceArray(np.array([0, 1], dtype=np.int32)),
    }
    caches = {"aaaa": _FakeDeviceArray(np.array([1.0, 2.0], dtype=np.float64))}

    with caplog.at_level(logging.WARNING, logger=logger.name):
        got = mod.TileGPUResidentHamiltonian._alpha_double_class(
            stub, 1, view_huge, caches, True
        )

    assert got is None
    assert stub._aaaa_class_state[1] is None
    fake_cupy.empty.assert_not_called()
    unpack_mock.assert_not_called()
    assert any(
        "rank=5" in r.getMessage()
        and "src=1" in r.getMessage()
        and "SELL" in r.getMessage()
        for r in caplog.records
    )

    # Case 2: values fits, double_class_tables raises OutOfMemoryError -> clean SELL fallback
    caplog.clear()
    fake_cupy_ok, _ = _make_fake_cupy(
        free_bytes=256 * 2**20, total_bytes=80 * 2**30, pool_free_bytes=0
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy_ok)
    oom_mock = Mock(side_effect=_FakeOutOfMemoryError(512 * 2**20, 80 * 2**30))
    monkeypatch.setattr(doubles_classes, "double_class_tables", oom_mock)
    view_small = dict(
        view_huge,
        d_alpha4_ptr=_FakeDeviceArray(np.array([0, 1, 2], dtype=np.int64)),
    )

    with caplog.at_level(logging.WARNING, logger=logger.name):
        got = mod.TileGPUResidentHamiltonian._alpha_double_class(
            stub, 2, view_small, caches, True
        )

    assert got is None
    assert stub._aaaa_class_state[2] is None
    unpack_mock.assert_called_once()
    assert oom_mock.call_args.kwargs["allow_cupy_fallback"] is False
    assert any(
        "rank=5" in r.getMessage()
        and "src=2" in r.getMessage()
        and "SELL" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.gpu
def test_gpu_build_double_classes_oom_and_scratch_pool_release(monkeypatch):
    """Native build_double_classes raises OutOfMemoryError when HBM is exhausted and frees its scratch pool after building."""
    cupy = pytest.importorskip("cupy")
    try:
        from fulqrum.gpu.distributed import kernel_launch
    except Exception as exc:
        pytest.skip(f"native kernel_launch unavailable: {exc}")

    offsets = cupy.asarray([0, 2, 4], dtype=cupy.int64)
    columns = cupy.asarray([0, 1, 0, 1], dtype=cupy.int32)
    values = cupy.asarray([1.0, 2.0, 3.0, 4.0], dtype=cupy.float64)
    bra = cupy.asarray([1, 2], dtype=cupy.uint64)
    src = cupy.asarray([1, 2], dtype=cupy.uint64)

    # 1. Pre-check raises OutOfMemoryError when HBM is reported exhausted.
    with monkeypatch.context() as mp:
        mp.setattr(cupy.cuda.runtime, "memGetInfo", lambda: (0, 1024))
        mp.setattr(
            cupy,
            "get_default_memory_pool",
            lambda: SimpleNamespace(free_bytes=lambda: 0, free_all_blocks=lambda: None),
        )
        with pytest.raises(cupy.cuda.memory.OutOfMemoryError):
            kernel_launch.build_double_classes(
                offsets, columns, values, bra, src, 2, 1e-14, True
            )

    # 2. Normal build allocates transient workspace in a dedicated MemoryPool and frees it.
    pools_created = []
    real_pool_cls = cupy.cuda.MemoryPool

    class _TrackedPool(real_pool_cls):
        def __init__(self):
            super().__init__()
            self.freed_calls = 0
            pools_created.append(self)

        def free_all_blocks(self, *args, **kwargs):
            self.freed_calls += 1
            return super().free_all_blocks(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(cupy.cuda, "MemoryPool", _TrackedPool)
        tables = kernel_launch.build_double_classes(
            offsets, columns, values, bra, src, 2, 1e-14, True
        )

    assert len(pools_created) == 1
    assert pools_created[0].freed_calls >= 1
    assert pools_created[0].used_bytes() == 0
    assert pools_created[0].total_bytes() == 0
    assert tables.stats["tiles"] >= 0
