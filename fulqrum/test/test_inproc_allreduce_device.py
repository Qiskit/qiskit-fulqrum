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

"""The device sum of the in-process backend against a host sum."""

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import SUM, LocalComm, run_ranks
from fulqrum.test.gpu_support import requires_gpu


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4, 8])
@pytest.mark.parametrize("size", [1, 1000, 4097])
def test_the_device_sum_equals_the_host_sum_in_pieces(ranks, size, monkeypatch):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed import _collective  # noqa: PLC0415
    from fulqrum.gpu.distributed.backends import inproc  # noqa: PLC0415

    monkeypatch.setattr(inproc, "REDUCE_CHUNK_ELEMENTS", 1024)
    data = [np.random.default_rng(k).normal(size=size) for k in range(ranks)]

    def body(comm):
        cupy.cuda.Device(0).use()
        buf = cupy.asarray(data[comm.Get_rank()])
        _collective.backend_for(comm)[0].allreduce_device(buf, SUM, comm)

        return cupy.asnumpy(buf)

    results = run_ranks(LocalComm.create(ranks, timeout=60.0), body)
    want = np.sum(data, axis=0)
    for got in results:
        assert np.abs(got - want).max() <= 1e-15 * ranks * max(1.0, np.abs(want).max())


@requires_gpu
@pytest.mark.gpu
def test_only_a_sum_is_supported():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed import _collective  # noqa: PLC0415
    from fulqrum.gpu.distributed.local_comm import MAX  # noqa: PLC0415

    def body(comm):
        cupy.cuda.Device(0).use()
        with pytest.raises(NotImplementedError):
            _collective.backend_for(comm)[0].allreduce_device(cupy.zeros(3), MAX, comm)

    run_ranks(LocalComm.create(2, timeout=60.0), body)


@requires_gpu
def test_the_device_sum_refuses_parts_that_sit_on_another_device():
    import types  # noqa: PLC0415

    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed import _collective  # noqa: PLC0415

    elsewhere = types.SimpleNamespace(reshape=lambda *_: types.SimpleNamespace(device=types.SimpleNamespace(id=999)))

    def body(comm):
        comm.allgather = lambda value: [elsewhere]
        with pytest.raises(ValueError, match="current device"):
            _collective.backend_for(comm)[0].allreduce_device(cupy.zeros(3), SUM, comm)

    run_ranks(LocalComm.create(1, timeout=60.0), body)
