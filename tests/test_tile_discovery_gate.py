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

"""Exercise the installed-path CSR dispatch logic without native or CUDA imports."""

import importlib.util
import logging
import sys
from contextlib import nullcontext
from math import prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def dispatch(monkeypatch):
    source = Path(__file__).resolve().parents[1] / "fulqrum/gpu/distributed"
    spec = importlib.util.spec_from_file_location(
        "_gate.distributed.tile_discovery", source / "tile_discovery.py"
    )
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(
            sys.modules, "numpy", SimpleNamespace(ndim=lambda arr: arr.ndim)
        )
        for name in ("common.hash_utils", "common.wide", "distributed.hash_utils"):
            imports.setitem(sys.modules, f"_gate.{name}", Mock())
        spec.loader.exec_module(module)

    pool = Mock()
    cuda = SimpleNamespace(
        MemoryPool=lambda: pool,
        using_allocator=nullcontext,
        memory=SimpleNamespace(OutOfMemoryError=MemoryError),
    )
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    module._gpu_csr_pair = Mock(return_value="gpu")
    module._build_tile_flip_csr_hybrid = Mock(side_effect=[2, 4, 2, 4])
    return module, pool


@pytest.mark.parametrize(
    "bra, src, expected",
    [
        ((1024, 2), (1023, 2), (2, 4)),
        ((1024, 2), (1024, 2), "gpu"),
        ((512, 2), (2048, 2), "gpu"),
        ((8192,), (8191,), (2, 4)),
        ((8192,), (8192,), "gpu"),
        ((1024,), (1024, 2), (2, 4)),
        ((1024, 2), (1024,), (2, 4)),
        ((1024, 1), (1024, 1), (2, 4)),
    ],
)
def test_csr_pair_threshold(dispatch, bra, src, expected):
    """GPU CSR dispatch triggers only when shape compatibility and size thresholds are met."""
    module, _ = dispatch
    left = memoryview(bytes(8 * prod(bra))).cast("Q", bra)
    right = memoryview(bytes(8 * prod(src))).cast("Q", src)

    assert module._build_tile_flip_csr_pair(left, right, [], [], gpu=True) == expected
    assert module._gpu_csr_pair.called == (expected == "gpu")


def test_doubles_only_masks_stay_on_cpu(dispatch):
    """Non-empty doubles-only masks bypass the GPU CSR path and stay on CPU."""
    module, _ = dispatch
    module._NATIVE_TILE_BUILD = True
    keys = memoryview(bytes(8192 * 8)).cast("Q")
    masks = [(15, (0, 1, 2, 3))]

    assert module._build_tile_flip_csr_pair(keys, keys, [], masks, gpu=True) == (2, 4)
    module._gpu_csr_pair.assert_not_called()


def test_csr_pair_disabled_and_oom_fallback(dispatch):
    """Disabling GPU skips GPU CSR, and GPU OOM releases pool blocks and falls back to CPU."""
    module, pool = dispatch
    build = module._build_tile_flip_csr_pair
    gpu = module._gpu_csr_pair
    keys = memoryview(bytes(1024 * 16)).cast("Q", (1024, 2))

    assert build(keys, keys, [], [], gpu=False) == (2, 4)
    gpu.assert_not_called()

    gpu.side_effect = MemoryError
    assert build(keys, keys, [], [], gpu=True) == (2, 4)
    gpu.assert_called_once()
    pool.free_all_blocks.assert_called_once()


def test_csr_pair_oom_fallback_logging_and_counter(dispatch, caplog):
    """Repeated GPU OOM fallbacks increment the counter, warn once, and log subsequent hits at DEBUG."""
    module, pool = dispatch
    module._reset_gpu_oom_fallback_state()
    module._build_tile_flip_csr_hybrid = Mock(side_effect=[2, 4] * 3)
    build = module._build_tile_flip_csr_pair
    gpu = module._gpu_csr_pair
    gpu.side_effect = MemoryError("cuda out of memory")
    keys = memoryview(bytes(1024 * 16)).cast("Q", (1024, 2))

    assert module.gpu_oom_fallback_count() == 0

    with caplog.at_level(logging.DEBUG, logger=module.logger.name):
        for expected_count in (1, 2, 3):
            assert build(keys, keys, [], [], gpu=True) == (2, 4)
            assert module.gpu_oom_fallback_count() == expected_count

    assert gpu.call_count == 3
    assert pool.free_all_blocks.call_count == 3

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    debugs = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(warnings) == 1
    assert len(debugs) == 2

    for record in warnings + debugs:
        message = record.getMessage()
        assert "bra=1024" in message
        assert "src=1024" in message
        assert "two_words=True" in message
        assert "cuda out of memory" in message
        assert "CPU" in message
