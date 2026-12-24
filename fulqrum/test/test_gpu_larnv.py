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

"""Check host and cuBLAS PRIMME uniform starts against the LAPACK recurrence."""

import ctypes

import numpy as np
import pytest

primme_mpi = pytest.importorskip("fulqrum.gpu.eigensolver._primme_mpi")


@pytest.fixture(params=["host", "cuda"])
def generate(request):
    pointer = ctypes.c_void_p
    library = ctypes.CDLL(primme_mpi.__file__)

    if request.param == "host":
        function = library.fq_host_larnv
        function.argtypes = [pointer, ctypes.c_int64, pointer]
        function.restype = ctypes.c_int

        def host(digits, count):
            output = np.zeros(count, dtype=np.float64)
            return function(digits.ctypes.data, count, output.ctypes.data), output

        return host

    if not primme_mpi.gpu_backend_available():
        pytest.skip("requires cuBLAS PRIMME")

    cupy = pytest.importorskip("cupy")
    function = library.fq_cuda_larnv
    function.argtypes = [pointer, ctypes.c_int64, pointer, pointer]
    function.restype = ctypes.c_int
    stream = cupy.cuda.Stream(non_blocking=True)

    def cuda(digits, count):
        with stream:
            output = cupy.zeros(count, dtype=cupy.float64)
            status = function(digits.ctypes.data, count, output.data.ptr, stream.ptr)
            return status, output.get()

    return cuda


def test_uniform_sequence_and_continuation(generate):
    """Host and CUDA larnv reproduce the exact LAPACK 48-bit LCG bit pattern and seed state across calls."""
    digits = np.array([4095, 2, 1023, 7], dtype=np.int64)
    state = sum(int(value) << shift for value, shift in zip(digits, (36, 24, 12, 0)))
    multiplier = 33952834046453
    mask = (1 << 48) - 1

    for count in (1, 255, 256, 257, 262147, (1 << 24) + 3):
        status, actual = generate(digits, count)
        assert status == 1

        for start in range(0, count, 1 << 18):
            chunk = actual[start : start + (1 << 18)]
            serial = np.full(chunk.size, multiplier, dtype=np.uint64)
            serial[0] = (state * multiplier) & mask
            np.multiply.accumulate(serial, out=serial)
            serial &= mask
            state = int(serial[-1])
            expected = serial.astype(np.float64) * 2.0**-47 - 1.0
            np.testing.assert_array_equal(
                chunk.view(np.uint64), expected.view(np.uint64)
            )

        assert digits.tolist() == [(state >> shift) & 4095 for shift in (36, 24, 12, 0)]


@pytest.mark.parametrize("seed", [[-1, 0, 0, 1], [0, 4096, 0, 1], [1, 2, 3, 4]])
def test_invalid_seed_requests_host_fallback(generate, seed):
    """Out-of-range or even LAPACK seeds return status 0 without mutating seed digits or output."""
    digits = np.array(seed, dtype=np.int64)

    status, output = generate(digits, 1)

    assert status == 0
    assert digits.tolist() == seed
    assert output.item() == 0.0
