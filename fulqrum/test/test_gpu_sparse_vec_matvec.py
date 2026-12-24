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

"""GPU sparse-input matvec probing, threshold transitions, and fallback tests."""

import numpy as np
import pytest

from fulqrum.test.conftest import gpu_available, make_lih_hsub

pytestmark = pytest.mark.skipif(not gpu_available(), reason="CUDA device required")


def test_probe_preserves_bits_and_never_truncates():
    """sparse_probe preserves exact FP64 bits (including subnormals), ignores -0.0, and returns None on overflow or non-finite values."""
    import cupy

    from fulqrum.gpu.distributed.kernel_launch import sparse_probe

    data = np.zeros((1 << 22) + 9, dtype=np.float64)
    data[4] = -0.0
    selected = [0, 35, 40001, len(data) - 1]
    data[selected] = [1, -np.nextafter(0.0, 1.0), 1e-280, -3.25]
    device = cupy.asarray(data)

    packet = sparse_probe(device, 4)
    packet = packet[packet[:, 0].argsort()]

    np.testing.assert_array_equal(packet[:, 0], selected)
    np.testing.assert_array_equal(packet[:, 1], data[selected].view(np.uint64))
    assert sparse_probe(device, 3) is None

    for value in (np.nan, np.inf, -np.inf):
        device[1] = value
        assert sparse_probe(device, 256) is None


def _engine(monkeypatch, hsub, ranks, mode):
    from fulqrum.gpu import GPUHamiltonian
    from fulqrum.gpu.distributed import _collective

    monkeypatch.setenv("FQ_MATVEC_WITH_SP_VEC", mode)
    _collective.reset_for_testing()
    return GPUHamiltonian(hsub, gpu_ids=(0,) * ranks)


@pytest.mark.parametrize("classes", ["off", "sell", "transpose"])
@pytest.mark.parametrize("ranks", [1, 4])
def test_sparse_and_dense_agree_with_cpu(monkeypatch, classes, ranks):
    """Sparse-probe matvec agrees with CPU and dense GPU matvec across class modes, rank counts, and tiny-scale inputs."""
    for name in ("AAAA", "BBBB"):
        monkeypatch.setenv(
            f"FQ_{name}_CLASS_USE_FP64_GEMM", "0" if classes == "off" else "1"
        )
        monkeypatch.setenv(f"FQ_{name}_CLASS_MIN_SIZE", "2")

    monkeypatch.setenv(
        "FQ_AAAA_CLASS_TRANSPOSE_RESIDUAL", "1" if classes == "transpose" else "0"
    )

    hsub, _, _ = make_lih_hsub()
    size = hsub.shape[0]
    rng = np.random.default_rng(200)
    vectors = []

    for count in (1, 0, 3, 17, min(size, 64)):
        vector = np.zeros(size)
        vector[rng.choice(size, count, replace=False)] = rng.standard_normal(count)
        vectors.append(vector)

    vectors.append(vectors[2] * 1e-210)
    vectors.append(vectors[3].copy())

    sparse = _engine(monkeypatch, hsub, ranks, "probe")
    outputs = []

    for vector in vectors:
        outputs.append(sparse @ vector)
        for tile in sparse._ranks:
            assert tile.last_timing["sparse_input"]
            assert tile.last_timing["sparse_nnz"] == np.count_nonzero(vector)

    np.testing.assert_array_equal(outputs[3], outputs[-1])

    dense = _engine(monkeypatch, hsub, ranks, "off")

    for vector, actual in zip(vectors, outputs):
        expected = hsub @ vector
        scale = np.max(np.abs(expected))
        for reference in (expected, dense @ vector):
            np.testing.assert_allclose(
                actual, reference, rtol=2e-13, atol=2e-14 * scale
            )


def test_wide_sparse_dense_transition(monkeypatch):
    """Two-word distributed matvec switches between sparse and dense execution at the 256-nnz threshold."""
    from fulqrum.test.test_cartesian_two_words import padded_hamiltonians

    _, hsub = padded_hamiltonians(70, list(range(58, 70)), (4, 3), 40, 7)
    engine = _engine(monkeypatch, hsub, 4, "probe")
    rng = np.random.default_rng(201)

    for count in (1, 32, 257, 2):
        vector = np.zeros(hsub.shape[0])
        vector[rng.choice(vector.size, count, replace=False)] = rng.standard_normal(
            count
        )

        actual = engine @ vector

        assert all(
            tile.last_timing["sparse_input"] == (count <= 256) for tile in engine._ranks
        )
        np.testing.assert_allclose(actual, hsub @ vector, rtol=2e-13, atol=2e-13)


def test_all_basis_columns_and_cancellation(monkeypatch):
    """Sparse-vector matvec reproduces every basis column and bounds error under near-exact cancellation."""
    hsub, _, _ = make_lih_hsub()
    matrix = hsub.spmv.to_csr_array().toarray()
    operator = _engine(monkeypatch, hsub, 1, "probe")
    vector = np.zeros(hsub.shape[0])

    for index in range(len(vector)):
        vector[index] = 1.0
        result = operator @ vector
        assert operator._ranks[0].last_timing["sparse_nnz"] == 1
        np.testing.assert_allclose(result, matrix[:, index], rtol=2e-13, atol=2e-14)
        vector[index] = 0.0

    columns = np.argsort(np.abs(matrix[0]))[-3:]
    vector[columns] = [1.0, 1.0, -sum(matrix[0, columns[:2]]) / matrix[0, columns[2]]]
    wide = matrix.astype(np.longdouble)
    reference = wide @ vector.astype(np.longdouble)
    scale = np.abs(wide) @ np.abs(vector.astype(np.longdouble))

    error = np.abs((operator @ vector).astype(np.longdouble) - reference)

    assert error.max() <= 2e-13 * scale.max()
    assert error[0] <= 2e-13 * scale[0]


def test_nonfinite_input_on_one_rank_falls_back_everywhere(monkeypatch):
    """A NaN on any single rank disables the sparse path collectively across all ranks."""
    hsub, _, _ = make_lih_hsub()
    operator = _engine(monkeypatch, hsub, 4, "probe")
    vector = np.zeros(hsub.shape[0])
    vector[-1] = np.nan

    operator @ vector

    assert not any(tile.last_timing["sparse_input"] for tile in operator._ranks)
