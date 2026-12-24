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

"""GPU kernels of the full-string path against the host reference."""

import importlib  # noqa: F401

import numpy as np
import pytest

from fulqrum.test.gpu_support import full_strs_gpu_available, requires_gpu  # noqa: F401

pytestmark = pytest.mark.gpu


@requires_gpu
def test_diagonal_launch_is_exact():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import kernel_launch  # noqa: PLC0415

    rng = np.random.default_rng(1)
    rows = 1_000_003
    x = rng.normal(size=rows)
    diagonal = rng.normal(size=rows)
    d_x = cupy.asarray(x)
    d_diagonal = cupy.asarray(diagonal)
    d_y = cupy.full(rows, np.nan)
    cupy.cuda.runtime.deviceSynchronize()
    kernel_launch.launch_diagonal(d_x.data.ptr, d_y.data.ptr, d_diagonal.data.ptr, rows)
    cupy.cuda.runtime.deviceSynchronize()
    assert np.array_equal(cupy.asnumpy(d_y), diagonal * x)


@requires_gpu
def test_empty_diagonal_launch_is_a_no_op():
    from fulqrum.gpu.full_strs import kernel_launch  # noqa: PLC0415

    kernel_launch.launch_diagonal(0, 0, 0, 0)


@requires_gpu
@pytest.mark.parametrize("diagonal", ["diag_local", "diag_local_device"])
def test_hamiltonian_contract_and_eigensolve(diagonal):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415
    from fulqrum.test.full_strs_cases import random_operator  # noqa: PLC0415
    from fulqrum.test.full_strs_cases import clustered_keys, cpu_hamiltonian  # noqa: PLC0415

    rng = np.random.default_rng(61)
    op = random_operator(10, 62)
    keys = clustered_keys(rng, 10, 5, 4, 3000, 60)
    H = FullStrsGPUHamiltonian(op, keys, engine="general")
    assert H.shape == (H.n_local, H.n_local)
    assert H.supports_device_matvec and H._is_primary
    order = np.lexsort((H.keys[:, 0], H.keys[:, 1]))
    cpu = cpu_hamiltonian(op, H.keys[order], 10)
    x = rng.normal(size=H.n_local)
    expected = np.empty(H.n_local)
    expected[order] = cpu.matvec(x[order])
    assert np.max(np.abs(H.matvec(x) - expected)) / np.max(np.abs(expected)) <= 1e-12
    d_y = H.matvec(cupy.asarray(x))
    assert isinstance(d_y, cupy.ndarray)
    np.testing.assert_allclose(
        H.diag_local[order], np.asarray(cpu.diagonal_vector()).real, rtol=0, atol=1e-12
    )
    evals, _, stats = distributed_primme_eigsh(
        H,
        1,
        tol=1e-8,
        method="PRIMME_GD_plusK",
        ncv=4,
        minRestartSize=2,
        maxPrevRetain=1,
        precond_diag_local=getattr(H, diagonal),
        gpu=False,
        return_stats=True,
    )
    dense = cpu.to_csr_linearoperator()
    matrix = dense.matrix if hasattr(dense, "matrix") else dense
    from scipy.sparse.linalg import eigsh  # noqa: PLC0415

    reference = eigsh(matrix, k=1, which="SA", tol=1e-12)[0][0]
    assert abs(evals[0] - reference) <= 1e-8
    assert stats["numMatvecs"] > 0
