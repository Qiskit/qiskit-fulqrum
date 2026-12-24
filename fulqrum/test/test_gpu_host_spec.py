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

"""Check speculative host basis updates against the standalone flush."""

import ctypes

import numpy as np
import pytest

primme_mpi = pytest.importorskip("fulqrum.gpu.eigensolver._primme_mpi")


def test_pending_product_and_correction():
    """Speculative pass fuses pending basis flush with residual computation and matches standalone flush."""
    if not primme_mpi.gpu_backend_available():
        pytest.skip("requires the speculative host backend")

    library = ctypes.CDLL(primme_mpi.__file__)
    integer, wide = ctypes.c_int, ctypes.c_longlong
    pointer, real = ctypes.POINTER(ctypes.c_double), ctypes.c_double
    library.fq_primme_spec_set_enabled.argtypes = [integer, pointer]
    library.fq_primme_spec_set_enabled.restype = None
    library.fq_primme_spec_buffers.argtypes = [
        wide,
        ctypes.POINTER(pointer),
        ctypes.POINTER(pointer),
    ]
    library.fq_primme_spec_set_pending.argtypes = [integer, pointer, real]
    library.fq_primme_spec_begin.argtypes = [wide, integer, wide, wide, real, real]
    library.fq_primme_spec_pass.argtypes = [
        wide,
        integer,
        pointer,
        wide,
        pointer,
        wide,
        pointer,
        real,
        real,
    ]
    library.fq_primme_spec_flush.argtypes = [pointer, wide, wide]
    library.fq_primme_spec_release.restype = None

    rows, stride, cols = 16385, 16400, 5
    rng = np.random.default_rng(42)
    basis = rng.normal(size=(cols, stride))
    product = rng.normal(size=(cols, stride))
    reference = product.copy()
    coefficients = rng.normal(size=cols - 1)
    ritz = rng.normal(size=cols)
    rho, theta, eps = 0.75, 0.5, 0.125
    target, output = pointer(), pointer()

    library.fq_primme_spec_set_enabled(1, None)
    try:
        assert (
            library.fq_primme_spec_buffers(
                rows, ctypes.byref(target), ctypes.byref(output)
            )
            == 0
        )
        np.ctypeslib.as_array(output, (rows,))[:] = rng.normal(size=rows)

        for matrix in (reference, product):
            assert (
                library.fq_primme_spec_set_pending(
                    cols - 1, coefficients.ctypes.data_as(pointer), rho
                )
                == 0
            )

            if matrix is product:
                assert (
                    library.fq_primme_spec_begin(rows, cols, stride, stride, theta, eps)
                    == 0
                )
                assert (
                    library.fq_primme_spec_pass(
                        rows,
                        cols,
                        basis.ctypes.data_as(pointer),
                        stride,
                        product.ctypes.data_as(pointer),
                        stride,
                        ritz.ctypes.data_as(pointer),
                        theta,
                        eps,
                    )
                    == 0
                )
                assert not library.fq_primme_spec_pending()

            assert (
                library.fq_primme_spec_flush(
                    matrix.ctypes.data_as(pointer), stride, rows
                )
                == 0
            )

        np.testing.assert_allclose(product, reference, rtol=1e-14, atol=1e-14)
        expected = ritz @ reference[:, :rows] - (theta + eps) * (ritz @ basis[:, :rows])
        np.testing.assert_allclose(
            np.ctypeslib.as_array(target, (rows,)), expected, atol=1e-13
        )
    finally:
        library.fq_primme_spec_release()
        library.fq_primme_spec_set_enabled(0, None)
