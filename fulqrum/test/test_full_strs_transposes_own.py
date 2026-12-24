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


"""The own part of the transposes: values equal to the indexed expressions, and no device temporaries."""

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")

from fulqrum.gpu.distributed.local_comm import LocalComm  # noqa: E402
from fulqrum.gpu.full_strs.lines import TransposePlan  # noqa: E402
from fulqrum.gpu.full_strs.transposes import Transposes  # noqa: E402


def make_plan(seed, num, blocks):
    """One rank, ``blocks`` blocks; block j moves a random subset of A elements onto all rows of the block, in random order."""
    rng = np.random.default_rng(seed)
    pack, unpack, counts = [], [], []
    for _ in range(blocks):
        count = int(rng.integers(1, num))
        pack.append(rng.choice(num, count, replace=False).astype(np.int32))
        unpack.append(rng.permutation(count).astype(np.int32))
        counts.append([count])
    counts = np.array(counts, dtype=np.int64)

    return TransposePlan(np.concatenate(pack), np.concatenate(unpack), counts, counts.copy())


def make_transposes(plan, num):
    comm = LocalComm.create(1)[0]
    stream = cupy.cuda.Stream(non_blocking=True)

    return Transposes(comm, plan, num, num, stream), stream


@pytest.mark.parametrize("seed", range(4))
def test_the_own_part_equals_the_indexed_expressions(seed):
    num, blocks = 400, 3
    plan = make_plan(seed, num, blocks)
    transposes, stream = make_transposes(plan, num)
    rng = np.random.default_rng(50 + seed)
    x = rng.standard_normal(num)
    y_beta_line = rng.standard_normal(num)
    y0 = rng.standard_normal(num)
    firsts = np.concatenate(([0], np.cumsum(plan.send_counts[:, 0])))
    for block in range(blocks):
        pack = plan.pack[firsts[block] : firsts[block + 1]]
        unpack = plan.unpack[firsts[block] : firsts[block + 1]]
        x_beta_line, x_alpha_line = cupy.zeros(num), cupy.asarray(x)
        cupy.cuda.Device().synchronize()
        transposes.to_beta_line(x_alpha_line, x_beta_line, block)
        stream.synchronize()
        expected = np.zeros(num)
        expected[unpack] = x[pack]
        assert np.array_equal(cupy.asnumpy(x_beta_line), expected)
        y = cupy.asarray(y0)
        transposes.to_alpha_line(
            cupy.asarray(y_beta_line), y, cupy.cuda.Stream.null, block
        )
        cupy.cuda.Device().synchronize()
        expected = y0.copy()
        np.add.at(expected, pack, y_beta_line[unpack])
        assert np.array_equal(cupy.asnumpy(y), expected)


def test_the_own_part_allocates_no_device_memory_of_its_own():
    num = 20000
    plan = make_plan(1, num, 2)
    transposes, stream = make_transposes(plan, num)
    x, x_beta_line, y, y_beta_line = (cupy.ones(num) for _ in range(4))
    cupy.cuda.Device().synchronize()
    pool = cupy.get_default_memory_pool()
    transposes.to_beta_line(x, x_beta_line, 0)
    transposes.to_alpha_line(y_beta_line, y, cupy.cuda.Stream.null, 0)
    cupy.cuda.Device().synchronize()
    pool.free_all_blocks()
    before = pool.total_bytes()
    used = pool.used_bytes()
    for block in range(2):
        transposes.to_beta_line(x, x_beta_line, block)
        transposes.to_alpha_line(y_beta_line, y, cupy.cuda.Stream.null, block)
    cupy.cuda.Device().synchronize()
    assert pool.used_bytes() == used
    assert pool.total_bytes() <= before


def test_a_block_that_names_an_element_twice_or_misses_a_row_is_refused():
    num = 50
    plan = make_plan(2, num, 1)
    plan.pack[1] = plan.pack[0]
    with pytest.raises(ValueError, match="twice"):
        make_transposes(plan, num)
    plan = make_plan(2, num, 1)
    plan.unpack[1] = plan.unpack[0]
    with pytest.raises(ValueError, match="each of its rows once"):
        make_transposes(plan, num)
    plan = make_plan(2, num, 1)
    plan.unpack[0] = len(plan.unpack)
    with pytest.raises(ValueError, match="each of its rows once"):
        make_transposes(plan, num)
    plan = make_plan(2, num, 1)
    plan.pack[0] = num
    with pytest.raises(ValueError, match="outside"):
        make_transposes(plan, num)


def test_the_one_rank_transposes_keep_one_index_of_four_bytes_per_element():
    num = 300
    plan = make_plan(3, num, 3)
    transposes, _ = make_transposes(plan, num)
    assert transposes.device_bytes() - transposes._own_workspace.nbytes == 4 * len(plan.pack)


def test_a_block_whose_receive_count_differs_from_its_send_count_is_refused():
    num = 50
    plan = make_plan(4, num, 2)
    plan.recv_counts[1, 0] -= 1
    with pytest.raises(ValueError, match="differ"):
        make_transposes(plan, num)
