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

"""The device mirror of the large RDM sums: values, stream order and early release."""

import gc

import numpy as np
import pytest

from fulqrum.test.gpu_support import requires_gpu


def _mirrored(values, m):
    cube = values.reshape(m, m, m, m)

    return (cube + cube.transpose(1, 0, 3, 2)).reshape(-1)


@requires_gpu
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
def test_the_blockwise_mirror_equals_the_host_mirror_bit_for_bit(m):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.rdm import _mirrored_copy  # noqa: PLC0415

    values = np.random.default_rng(m).standard_normal(m**4)
    got = _mirrored_copy(cupy, cupy.asarray(values), m)

    assert np.array_equal(got, _mirrored(values, m))
    assert np.array_equal(values, cupy.asnumpy(cupy.asarray(values)))


@requires_gpu
def test_the_fetch_waits_for_work_queued_on_the_stream_and_leaves_the_input_unchanged():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.rdm import _device_fetcher  # noqa: PLC0415

    m = 6
    values = np.random.default_rng(1).standard_normal(m**4)
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        array = cupy.zeros(m**4)
        scratch = cupy.ones(1 << 24)
        for _ in range(200):
            scratch *= 1.0000001
        array[:] = cupy.asarray(values)
    got = _device_fetcher(cupy, stream, array, m)()

    assert np.array_equal(got, _mirrored(values, m))


@requires_gpu
def test_fetching_a_large_array_returns_its_device_memory():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.rdm import _device_fetcher  # noqa: PLC0415

    m = 16
    pool = cupy.get_default_memory_pool()
    stream = cupy.cuda.Stream(non_blocking=True)
    arrays = [cupy.ones(m**4) for _ in range(3)]
    fetchers = [_device_fetcher(cupy, stream, array, m) for array in arrays]
    del arrays
    gc.collect()
    before = pool.used_bytes()
    fetchers[0]()
    gc.collect()

    assert before - pool.used_bytes() >= 8 * m**4


@requires_gpu
def test_dropping_the_sums_after_reading_one_array_returns_the_other_device_arrays():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.rdm import _device_fetcher, _Sums  # noqa: PLC0415

    m = 16
    pool = cupy.get_default_memory_pool()
    stream = cupy.cuda.Stream(non_blocking=True)
    gc.collect()
    start = pool.used_bytes()
    fetchers = {
        name: _device_fetcher(cupy, stream, cupy.ones(m**4), m)
        for name in ("canonical_alpha", "canonical_beta", "mixed")
    }
    sums = _Sums({}, fetchers)
    del fetchers
    assert pool.used_bytes() - start >= 3 * 8 * m**4
    sums["canonical_alpha"]
    del sums
    gc.collect()

    assert pool.used_bytes() == start
