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

"""Pooled basis and device-side diagonals of the distributed PRIMME solver."""

import mmap
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

try:
    import cupy
except ImportError:
    cupy = None

from fulqrum.gpu.distributed import _collective as col


def _gpu_backend_available() -> bool:
    try:
        from fulqrum.gpu.eigensolver.primme_distributed import _load_backend

        return bool(_load_backend().gpu_backend_available())
    except ImportError:
        return False


needs_gpu = pytest.mark.skipif(cupy is None, reason="cupy required")
needs_gpu_primme = pytest.mark.skipif(
    cupy is None or not _gpu_backend_available(),
    reason="cupy and the cuBLAS PRIMME backend required",
)


def _hwn_strings(width: int, weight: int) -> list[str]:
    out = []
    for ones in combinations(range(width), weight):
        bits = ["0"] * width
        for i in ones:
            bits[width - 1 - i] = "1"
        out.append("".join(bits))
    return sorted(out)


def _lih_operator(monkeypatch, recompute: str):
    pytest.importorskip("mpi4py")
    from mpi4py import MPI

    import fulqrum as fq
    from fulqrum.gpu.distributed.dist_matvec_tile_resident import (
        TileGPUResidentHamiltonian,
    )

    monkeypatch.setenv("FQ_DIAG_RECOMPUTE", recompute)
    OP = fq.FermionicOperator.from_json(
        Path(__file__).parent / "data/lih.json"
    ).extended_jw_transformation()
    OP.set_type(2)
    half = OP.width // 2
    alpha = _hwn_strings(half, 2)
    hsub = fq.SubspaceHamiltonian(OP, fq.Subspace([alpha, list(alpha)]))
    col.reset_for_testing()
    return TileGPUResidentHamiltonian(
        hsub, alpha, list(alpha), comm=MPI.COMM_SELF, comm_backend="host_mpi"
    )


@needs_gpu
@pytest.mark.parametrize("recompute", ["0", "1"], ids=["stored", "recomputed"])
def test_device_and_factored_diagonals_match_diag_local(monkeypatch, recompute):
    """Device and factored diagonals match host diag_local and apply shifted-inverse preconditioning accurately."""
    H = _lih_operator(monkeypatch, recompute)
    host = np.asarray(H.diag_local, dtype=np.float64)

    device = H.diag_local_device
    assert isinstance(device, cupy.ndarray) and device.shape == host.shape

    if recompute == "0":
        # the stored diagonal itself
        np.testing.assert_array_equal(cupy.asnumpy(device), host)
    else:
        # the GPU diagonal kernel and the CPU path round differently
        np.testing.assert_allclose(cupy.asnumpy(device), host, rtol=0, atol=1e-12)

    factored = H.diag_local_factored

    if recompute == "0":
        assert factored is None
        return

    assert factored.size == host.size
    np.testing.assert_allclose(
        cupy.asnumpy(factored.materialize()), host, rtol=0, atol=1e-12
    )

    rng = np.random.default_rng(3)
    off, m, shift = 7, host.size - 11, float(host.min()) + 0.125
    x = rng.uniform(-1.0, 1.0, m)
    d_y = cupy.asarray(x)

    factored.apply_shifted_inverse(d_y, d_y, shift, offset=off)

    t = host[off : off + m] - shift
    expected = x / np.copysign(np.maximum(np.abs(t), 1e-10), t)
    np.testing.assert_allclose(cupy.asnumpy(d_y), expected, rtol=1e-13, atol=0)


@needs_gpu_primme
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("recompute", ["0", "1"])
def test_lowest_diagonal_start_matches_explicit_guess(monkeypatch, recompute, host):
    """lowest_diagonal_start() selects the argmin basis vector without caching host diagonal on GPU and matches an explicit guess."""
    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh

    operator = _lih_operator(monkeypatch, recompute)
    diagonal, start = operator.lowest_diagonal_start(host=host)

    if host:
        expected = operator.diag_local
        np.testing.assert_array_equal(diagonal, expected)
    else:
        assert getattr(operator, "_diag_local_host_cache", None) is None
        expected = operator.diag_local_device.get()

    assert start.index == int(expected.argmin())
    assert start.size == operator.n_local

    guess = np.zeros(operator.n_local)
    guess[start.index] = 1
    options = dict(k=1, tol=1e-9, gpu=not host, precond_diag_local=diagonal)

    reference, _ = distributed_primme_eigsh(operator, v0_local=guess, **options)
    actual, _ = distributed_primme_eigsh(operator, v0_local=start, **options)

    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-10)


@needs_gpu_primme
@pytest.mark.parametrize("gpu", [False, True], ids=["host_leg", "gpu_leg"])
@pytest.mark.parametrize("kind", ["device", "factored"])
def test_device_diagonal_preconditioners_match_the_host_diagonal(
    monkeypatch, gpu, kind
):
    """Device-array and factored-diagonal preconditioners converge to the same ground energy as the host diagonal."""
    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh

    H = _lih_operator(monkeypatch, "1")
    host = np.asarray(H.diag_local, dtype=np.float64)
    v0 = np.zeros(H.n_local)
    v0[int(host.argmin())] = 1.0
    precond = H.diag_local_device if kind == "device" else H.diag_local_factored
    assert precond is not None

    energies = []

    for diag in (host, precond):
        evals, evecs = distributed_primme_eigsh(
            H, k=1, tol=1e-9, conv="abs", precond_diag_local=diag, v0_local=v0, gpu=gpu
        )
        assert isinstance(evecs, np.ndarray) and evecs.shape == (H.n_local, 1)
        energies.append(float(evals[0]))

    assert energies[1] == pytest.approx(energies[0], abs=1e-10)


@needs_gpu
def test_device_diagonal_with_the_wrong_length_is_rejected(monkeypatch):
    """_local_inputs rejects a device preconditioner diagonal whose length does not match n_local."""
    from fulqrum.gpu.eigensolver.primme_distributed import _local_inputs

    H = _lih_operator(monkeypatch, "1")

    with pytest.raises(ValueError, match="precond_diag_local"):
        _local_inputs(H, cupy.zeros(H.n_local + 1), None)


@needs_gpu
def test_chunked_host_to_device_copy(monkeypatch):
    """_copy_to_device_columns transfers Fortran-ordered columns in chunks without touching untouched columns."""
    import fulqrum.gpu.eigensolver.primme_distributed as pd

    monkeypatch.setattr(pd, "_HOST_COPY_ROWS", 1000)
    rng = np.random.default_rng(11)
    host = np.asfortranarray(rng.normal(size=(10_007, 3)))
    device = cupy.zeros((10_007, 3), dtype=cupy.float64, order="F")

    pd._copy_to_device_columns(host, device, 2)

    out = cupy.asnumpy(device)
    np.testing.assert_array_equal(out[:, :2], host[:, :2])
    assert not out[:, 2].any()


class _DiagonalOperator:
    """H = diag(d) on one rank, with device matvecs."""

    supports_device_matvec = True

    def __init__(self, d):
        from mpi4py import MPI

        self._comm = MPI.COMM_SELF
        self.n_local = int(d.size)
        self.shape = (self.n_local, self.n_local)
        self._d = cupy.asarray(d)

    def _matvec(self, x, out=None):
        if out is None:
            return self._d * x
        cupy.multiply(self._d, x, out=out)
        return out


def _coherent_link() -> bool:
    from fulqrum.gpu.eigensolver import primme_distributed as pd

    attribute = pd._CUDA_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES
    return cupy.cuda.runtime.deviceGetAttribute(attribute, cupy.cuda.Device().id) == 1


# 20 million rows x 8 columns: 1.19 GiB per basis array. With 1.1 GiB of
# budget the first array gets a device part of 1 GiB (device parts of split
# arrays are whole GiB), so its boundary lies inside column 6 and PRIMME's
# restart copies have to split there; the second array is host memory.
@needs_gpu_primme
@pytest.mark.parametrize(
    "budget_gib, layout",
    [("64", "device"), ("1.1", "split"), ("0", "host")],
    ids=["device_only", "split", "host_only"],
)
def test_pooled_basis_solve_matches_the_device_basis(monkeypatch, budget_gib, layout):
    """Pooled basis solves (device-only, split HBM/host, host-only) match standard device solves and release the pool."""
    pytest.importorskip("mpi4py")
    from fulqrum.gpu.eigensolver import primme_distributed as pd

    if not _coherent_link():
        pytest.skip("the pooled basis needs an NVLink-C2C GPU")

    rng = np.random.default_rng(5)
    d = 1.0 + rng.uniform(0.0, 1.0, 20_000_000)
    d[12_345] = 0.25
    H = _DiagonalOperator(d)
    options = {"k": 1, "tol": 1e-9, "conv": "abs", "ncv": 8, "gpu": True}

    monkeypatch.delenv("FQ_PRIMME_POOLED_BASIS", raising=False)
    reference, _ = pd.distributed_primme_eigsh(H, **options)

    seen = []
    release = pd._release_pooled_basis

    def record(backend):
        seen.append(backend.pooled_basis_state())
        release(backend)

    monkeypatch.setattr(pd, "_release_pooled_basis", record)
    monkeypatch.setenv("FQ_PRIMME_POOLED_BASIS", "1")
    monkeypatch.setenv("FQ_PRIMME_HBM_BUDGET_GB", budget_gib)
    evals, evecs = pd.distributed_primme_eigsh(H, **options)

    assert evals[0] == pytest.approx(0.25, abs=1e-9)
    assert evals[0] == pytest.approx(reference[0], abs=1e-9)
    assert abs(evecs[12_345, 0]) == pytest.approx(1.0, abs=1e-6)

    # k = 1: PRIMME's eigenvectors lived in host memory, returned without a copy
    owner = evecs
    while isinstance(owner, np.ndarray):
        owner = owner.base
    assert isinstance(owner, memoryview) and isinstance(owner.obj, mmap.mmap)

    reserved, taken, parts = seen[0]
    assert (reserved, taken) == (2, 2)
    (dev0, host0), (dev1, host1) = parts

    if layout == "device":
        assert host0 == host1 == 0 and dev0 > 0 and dev1 > 0
    elif layout == "split":
        assert dev0 == 1 << 30 and host0 > 0 and dev1 == 0
    else:
        assert dev0 == dev1 == 0

    assert pd._load_backend().pooled_basis_state()[0] == 0  # released after the solve
