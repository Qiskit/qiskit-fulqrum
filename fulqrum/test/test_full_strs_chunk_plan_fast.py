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

"""The one-chunk plan of parents without remote lines against the parent-by-parent
plan."""

import numpy as np
import pytest

from fulqrum.gpu.full_strs import chunk_plan
from fulqrum.gpu.full_strs.parent_owners import union_parents

FIELDS = (
    "owned_parents",
    "parent_first",
    "line_first",
    "lines",
    "line_owner",
    "line_dets",
    "own_first",
    "own_lines",
    "chunk_bytes",
)


def same_plan(first, second):
    for name in FIELDS:
        a, b = getattr(first, name), getattr(second, name)
        assert a.dtype == b.dtype, name
        assert np.array_equal(a, b), name
    assert first.largest_parent == second.largest_parent
    assert (first.chunk_seconds is None) == (second.chunk_seconds is None)


def random_keys(seed, num_strings=200, norb=12, electrons=6):
    rng = np.random.default_rng(seed)
    pool = np.array([sum(1 << int(b) for b in rng.choice(norb, electrons, replace=False)) for _ in range(num_strings * 2)])
    strings = np.unique(pool).astype(np.uint64)[:, None]
    counts = rng.integers(1, 50, len(strings))

    return union_parents(strings, counts, norb), counts, len(strings)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("remote", [False, True])
def test_the_fast_plan_equals_the_loop_plan(seed, ranks, remote):
    parents, counts, num_strings = random_keys(seed)
    rng = np.random.default_rng(100 + seed)
    parent_owner = rng.integers(0, ranks, parents.num_parents)
    line_owner = rng.integers(0, ranks, num_strings) if remote else np.zeros(num_strings, dtype=np.int64)
    if not remote:
        parent_owner = np.zeros(parents.num_parents, dtype=np.int64)
    taken = 0
    for rank in range(ranks):
        args = (parents, parent_owner, rank, line_owner, counts, 1 << 20)
        fast = chunk_plan.plan_chunks(*args, count_own=False)
        loop = chunk_plan._plan_chunks_loop(*args, count_own=False)
        same_plan(fast, loop)
        owned = np.flatnonzero(parent_owner == rank)
        if owned.size and chunk_plan._single_chunk_plan(parents, owned, line_owner, rank) is not None:
            taken += 1
    if not remote:
        assert taken == 1


def test_a_plan_with_a_cost_or_counted_own_lines_still_uses_the_loop():
    parents, counts, num_strings = random_keys(1)
    parent_owner = np.zeros(parents.num_parents, dtype=np.int64)
    line_owner = np.zeros(num_strings, dtype=np.int64)
    cost = np.ones(parents.num_parents)
    for options in ({"count_own": True}, {"count_own": False, "parent_cost": cost, "cap": 5.0}):
        args = (parents, parent_owner, 0, line_owner, counts, 1 << 10)
        same_plan(chunk_plan.plan_chunks(*args, **options), chunk_plan._plan_chunks_loop(*args, **options))
    split = chunk_plan.plan_chunks(*args, count_own=False, parent_cost=cost, cap=5.0)
    assert len(split.chunk_bytes) > 1
