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

"""Tests of the union parents and the parent owners (host only)."""

import os
from itertools import combinations

import numpy as np
import pytest

from fulqrum.gpu.distributed.exchange_plan import exchange_log_errors
from fulqrum.gpu.full_strs.lines import line_owners
from fulqrum.gpu.full_strs.parent_owners import (
    most_dets_owners,
    pulled_dets,
    union_parents,
    work_greedy_owners,
)

ORACLE = os.environ.get("FQ_TEST_REAL_ORACLE", "")
NUM_ORBITALS = 12
ELECTRONS = 4


def strings_and_counts(seed):
    rng = np.random.default_rng(seed)
    strings = np.array(
        [sum(1 << o for o in c) for c in combinations(range(NUM_ORBITALS), ELECTRONS)], dtype=np.uint64
    )
    keep = rng.random(strings.size) < 0.7
    strings = strings[keep]
    counts = rng.integers(1, 50, size=strings.size).astype(np.int64)

    return strings.reshape(-1, 1), counts


def reference_keys(strings):
    found = {}
    for index, word in enumerate(strings[:, 0].tolist()):
        for orbital in range(NUM_ORBITALS):
            if not word >> orbital & 1:
                found.setdefault(word | 1 << orbital, []).append(index)

    return {parent: members for parent, members in found.items() if len(members) >= 2}


def test_union_parents_are_the_parents_shared_by_two_strings():
    strings, counts = strings_and_counts(1)
    parents = union_parents(strings, counts, NUM_ORBITALS)
    want = reference_keys(strings)
    assert parents.num_parents == len(want)
    got = {
        int(parents.words[k, 0]): parents.members[
            parents.first[k] : parents.first[k + 1]
        ].tolist()
        for k in range(parents.num_parents)
    }
    assert got == {parent: sorted(members) for parent, members in want.items()}


def test_parents_are_in_tree_order_of_their_bits():
    strings, counts = strings_and_counts(2)
    parents = union_parents(strings, counts, NUM_ORBITALS)
    bits = [[int(w) >> o & 1 for o in range(NUM_ORBITALS)] for w in strings[:, 0]]
    occupied = (np.array(bits) * counts[:, None]).sum(0)
    ranked = np.argsort(np.abs(2 * occupied - counts.sum()), kind="stable")
    ordered = [tuple(int(w) >> o & 1 for o in ranked) for w in parents.words[:, 0]]
    assert ordered == sorted(ordered)


def test_most_dets_owner_has_the_most_determinants_and_ties_go_to_the_lowest_rank():
    strings, counts = strings_and_counts(3)
    size = 5
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    got = most_dets_owners(parents, owners, counts, size)
    for k in range(parents.num_parents):
        dets = np.zeros(size, dtype=np.int64)
        for s in parents.members[parents.first[k] : parents.first[k + 1]]:
            dets[owners[s]] += counts[s]
        assert got[k] == int(np.argmax(dets))


def test_work_greedy_balances_the_work_and_picks_only_candidates():
    strings, counts = strings_and_counts(4)
    size = 4
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    weights = np.random.default_rng(5).integers(1, 1000, size=parents.num_parents)
    base = np.array([0, 100, 5000, 20])
    got = work_greedy_owners(parents, owners, weights, base, size)
    assert np.array_equal(got, work_greedy_owners(parents, owners, weights, base, size))
    for k in range(parents.num_parents):
        assert (
            got[k] in owners[parents.members[parents.first[k] : parents.first[k + 1]]]
        )
    load = base + np.bincount(got, weights=weights, minlength=size)
    most = base + np.bincount(most_dets_owners(parents, owners, counts, size), weights=weights, minlength=size)
    assert load.max() / load.mean() <= most.max() / most.mean() + 1e-9


@pytest.mark.parametrize("size", [4, 6])
def test_the_pulled_determinant_cap_keeps_each_rank_under_the_cap(size):
    strings, counts = strings_and_counts(8)
    owners = np.random.default_rng(9).integers(0, size, size=len(strings)).astype(np.int32)
    parents = union_parents(strings, counts, NUM_ORBITALS)
    weights = np.random.default_rng(5).integers(1, 1000, size=parents.num_parents)
    base = np.zeros(size)
    plain = work_greedy_owners(parents, owners, weights, base, size)
    assert np.array_equal(plain, work_greedy_owners(parents, owners, weights, base, size, counts, 1e9))
    pulled = pulled_dets(parents, plain, owners, counts, size)
    capped = work_greedy_owners(parents, owners, weights, base, size, counts, 1.05)
    assert np.array_equal(capped, work_greedy_owners(parents, owners, weights, base, size, counts, 1.05))
    after = pulled_dets(parents, capped, owners, counts, size)
    assert after.max() / after.mean() <= pulled.max() / pulled.mean() + 1e-9
    assert after.sum() <= 1.2 * pulled.sum()
    assert capped.min() >= 0 and capped.max() < size


def test_strings_without_shared_parents_give_no_parents():
    strings = np.array([[0b000011], [0b001100], [0b110000]], dtype=np.uint64)
    counts = np.array([4, 5, 6], dtype=np.int64)
    parents = union_parents(strings, counts, 6)
    assert parents.num_parents == 0
    assert parents.members.size == 0
    owners = np.array([0, 1, 0], dtype=np.int32)
    got = work_greedy_owners(parents, owners, np.zeros(0), np.zeros(2), 2, counts, 1.2)
    assert got.size == 0


def test_the_exchange_log_check_finds_disagreeing_ranks():
    good = [
        [([(1, 5)], [(1, 7)]), ([], [])],
        [([(0, 7)], [(0, 5)]), ([], [])],
    ]
    assert exchange_log_errors(good) == []
    short = [good[0], good[1][:1]]
    assert "different numbers" in exchange_log_errors(short)[0]
    wrong = [good[0], [([(0, 7)], [(0, 4)]), ([], [])]]
    errors = exchange_log_errors(wrong)
    assert len(errors) == 1 and "call 0" in errors[0] and "rank 0 sends rank 1" in errors[0]
    stray = [good[0], [([(0, 7)], []), ([], [])]]
    assert len(exchange_log_errors(stray)) == 1


def test_a_wide_string_list_gives_the_same_parents_as_one_word():
    strings, counts = strings_and_counts(6)
    wide = np.zeros((len(strings), 2), dtype=np.uint64)
    wide[:, 1] = strings[:, 0]
    shifted = union_parents(wide, counts, NUM_ORBITALS + 64)
    one = union_parents(strings, counts, NUM_ORBITALS)
    assert shifted.num_parents == one.num_parents
    assert np.array_equal(shifted.words[:, 1], one.words[:, 0])
    assert np.array_equal(shifted.members, one.members)


@pytest.mark.skipif(not os.path.exists(ORACLE + "/strings.bin"), reason="set FQ_TEST_REAL_ORACLE to the directory of the real 1B owner maps")
def test_real_1b_parents_and_most_dets_counts_match_the_probe():
    strings = np.fromfile(ORACLE + "/strings.bin", dtype=np.uint64).reshape(-1, 1)
    counts = np.fromfile(ORACLE + "/cnt.bin", dtype=np.int64)
    parents = union_parents(strings, counts, 36)
    assert parents.num_parents == 631562
    assert parents.members.size == 3687198
    owners = np.fromfile(ORACLE + "/owners.bin", dtype=np.int32).reshape(-1, strings.shape[0])
    configs = [line.split() for line in open(ORACLE + "/configs.txt")]
    row = configs.index(["tree", "64"])
    got = most_dets_owners(parents, owners[row], counts, 64)
    assert np.bincount(got, minlength=64).max() == 55533


def chunk_case(seed, size, budget, hard_limit=None):
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415

    strings, counts = strings_and_counts(seed)
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = most_dets_owners(parents, owners, counts, size)
    plans = [
        plan_chunks(parents, parent_owner, r, owners, counts, budget, hard_limit, record_bytes=12) for r in range(size)
    ]

    return parents, parent_owner, owners, counts, plans


@pytest.mark.parametrize("budget", [12 * 40, 12 * 300, 12 * 100_000])
def test_chunks_partition_the_owned_parents_and_hold_exactly_the_remote_lines(budget):
    parents, parent_owner, owners, counts, plans = chunk_case(
        7, 4, budget, hard_limit=10**9
    )
    for rank, plan in enumerate(plans):
        assert np.array_equal(plan.owned_parents, np.flatnonzero(parent_owner == rank))
        assert (
            plan.parent_first[0] == 0
            and plan.parent_first[-1] == plan.owned_parents.size
        )
        assert np.all(np.diff(plan.parent_first) >= 0)
        assert plan.parent_first.size == plan.num_chunks + 1
        for chunk in range(plan.num_chunks):
            in_chunk = plan.owned_parents[plan.parent_first[chunk] : plan.parent_first[chunk + 1]]
            want = set()
            for parent in in_chunk:
                members = parents.members[
                    parents.first[parent] : parents.first[parent + 1]
                ]
                want |= {int(s) for s in members if owners[s] != rank}
            lines, line_owner, dets = plan.chunk_lines(chunk)
            assert set(lines.tolist()) == want and len(set(lines.tolist())) == lines.size
            assert np.array_equal(line_owner, owners[lines]) and np.array_equal(dets, counts[lines])
            own_lines = plan.chunk_own_lines(chunk)
            assert plan.chunk_bytes[chunk] == 12 * (int(dets.sum()) + int(counts[own_lines].sum()))
            ordered = sorted(zip(line_owner.tolist(), lines.tolist()))
            assert ordered == list(zip(line_owner.tolist(), lines.tolist()))
            if in_chunk.size > 1:
                assert plan.chunk_bytes[chunk] <= budget


def test_a_small_budget_gives_more_chunks_and_the_same_lines_per_parent():
    *_, big = chunk_case(8, 3, 12 * 100_000)
    *_, small = chunk_case(8, 3, 12 * 40, hard_limit=10**9)
    assert all(p.num_chunks == 1 for p in big)
    assert any(p.num_chunks > 1 for p in small)


def test_a_parent_above_the_hard_limit_is_refused_naming_the_parent():
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415

    strings, counts = strings_and_counts(9)
    owners, _ = line_owners(strings, counts, 4, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = most_dets_owners(parents, owners, counts, 4)
    with pytest.raises(ValueError, match=r"parent \d+ needs \d+ bytes"):
        for rank in range(4):
            plan_chunks(parents, parent_owner, rank, owners, counts, 12, hard_limit=24)


def test_a_rank_without_parents_gets_one_empty_chunk():
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415

    strings, counts = strings_and_counts(10)
    owners, _ = line_owners(strings, counts, 2, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    plan = plan_chunks(parents, np.zeros(parents.num_parents, dtype=np.int32), 1, owners, counts, 1000)
    assert (
        plan.num_chunks == 1 and plan.lines.size == 0 and plan.owned_parents.size == 0
    )


def schedule_case(seed, size, budget, send_budget):
    from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks  # noqa: PLC0415
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415
    from fulqrum.gpu.full_strs.rounds import build_schedule  # noqa: PLC0415

    strings, counts = strings_and_counts(seed)
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = most_dets_owners(parents, owners, counts, size)
    start = np.zeros(len(counts), dtype=np.int64)
    for rank in range(size):
        mine = np.flatnonzero(owners == rank)
        start[mine] = np.cumsum(counts[mine]) - counts[mine]

    def body(comm):
        plan = plan_chunks(parents, parent_owner, comm.Get_rank(), owners, counts, budget, hard_limit=10**9)
        return plan, build_schedule(comm, plan, start, counts, send_budget, record_bytes=8)

    results = run_ranks(LocalComm.create(size, timeout=60.0), body)

    return owners, counts, start, results


@pytest.mark.parametrize("send_budget", [None, 8 * 60, 8 * 7])
@pytest.mark.parametrize("size", [2, 4])
def test_the_rounds_deliver_every_line_of_every_chunk_in_order(size, send_budget):
    owners, counts, start, results = schedule_case(11, size, 12 * 200, send_budget)
    value = lambda s, i: float(s * 1000 + i)  # noqa: E731
    x_alpha_line = []
    for rank in range(size):
        mine = np.flatnonzero(owners == rank)
        x_alpha_line.append(
            np.array([value(s, i) for s in mine for i in range(counts[s])])
        )
    plans = [r[0] for r in results]
    schedules = [r[1] for r in results]
    assert len({s.num_rounds for s in schedules}) == 1
    for rank in range(size):
        plan, schedule = plans[rank], schedules[rank]
        buffers = [np.full(int(schedule.remote_dets[c]), np.nan) for c in range(plan.num_chunks)]
        for t, mine in enumerate(schedule.rounds):
            for peer, count, offset in zip(mine.recv_peers, mine.recv_counts, mine.recv_offsets):
                theirs = schedules[peer].rounds[t]
                at = list(theirs.send_peers).index(rank)
                got = np.concatenate(
                    [x_alpha_line[peer][s : s + n] for s, n in zip(theirs.send_starts[at], theirs.send_lengths[at])]
                )
                assert got.size == count == theirs.send_counts[at]
                buffers[mine.chunk][offset : offset + count] = got
        for c in range(plan.num_chunks):
            lines, _, dets = plan.chunk_lines(c)
            want = np.array([value(s, i) for s in lines for i in range(counts[s])])
            assert np.array_equal(buffers[c], want)
    sent = sum(int(r.send_counts.sum()) for s in schedules for r in s.rounds)
    received = sum(int(r.recv_counts.sum()) for s in schedules for r in s.rounds)
    assert sent == received
    if send_budget == 8 * 7:
        assert int(schedules[0].pieces.max()) > 1


def test_an_index_without_bitmaps_has_the_same_parent_table_and_refuses_determinants():
    from fulqrum.gpu.full_strs.host_words import host_module  # noqa: PLC0415

    strings, counts = strings_and_counts(4)
    extent = np.full(len(strings), 70, dtype=np.int64)
    alpha = (strings.reshape(len(strings), -1), counts, extent)
    beta = (strings[:1].reshape(1, -1), np.ones(1, dtype=np.int64), np.ones(1, dtype=np.int64))
    host = host_module(1)
    full = host.BitmapIndex(alpha, beta, NUM_ORBITALS, "union", None)
    light = host.BitmapIndex(alpha, beta, NUM_ORBITALS, "union", None, bitmaps=False)
    assert light.bitmap_views()["alpha_words"].size == 0 < full.bitmap_views()["alpha_words"].size
    for name, view in full.parent_views(0).items():
        assert np.array_equal(view, light.parent_views(0)[name])
    with pytest.raises(Exception, match="without bitmaps"):
        light.add_dets(np.array([0], dtype=np.uint64))


def equal_plans(seed, size, budget, cost_seed=3):
    from fulqrum.gpu.full_strs.chunk_plan import (  # noqa: PLC0415
        plan_chunks,
        smallest_equal_chunks,
    )

    strings, counts = strings_and_counts(seed)
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = most_dets_owners(parents, owners, counts, size)
    cost = np.random.default_rng(cost_seed).uniform(0.1, 3.0, parents.num_parents)
    args = [(parents, parent_owner, r, owners, counts, budget) for r in range(size)]
    smallest = [smallest_equal_chunks(*a, cost, record_bytes=12) for a in args]
    count = max(smallest)
    plans = [plan_chunks(*a, hard_limit=10**9, record_bytes=12, parent_cost=cost, num_chunks=count) for a in args]

    return parents, parent_owner, owners, counts, cost, smallest, count, plans


@pytest.mark.parametrize("budget", [12 * 300, 12 * 1000, 12 * 100_000])
@pytest.mark.parametrize("size", [2, 4])
def test_equal_chunks_cut_each_rank_into_the_same_number_of_chunks_of_equal_seconds(budget, size):
    parents, parent_owner, owners, counts, cost, smallest, count, plans = equal_plans(7, size, budget)
    for rank, plan in enumerate(plans):
        assert np.array_equal(plan.owned_parents, np.flatnonzero(parent_owner == rank))
        assert plan.chunk_seconds.sum() == pytest.approx(cost[plan.owned_parents].sum())
        assert plan.num_chunks <= count
        biggest_parent = cost[plan.owned_parents].max(initial=0.0)
        if plan.num_chunks > 1:
            mean = plan.chunk_seconds.sum() / count
            assert plan.chunk_seconds.max() <= mean + biggest_parent + 1e-9
        if smallest[rank] <= count:
            assert plan.chunk_bytes.max() <= max(budget, plan.largest_parent[1])


def test_the_smallest_equal_chunk_count_is_the_least_that_fits_the_budget():
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415

    budget = 12 * 600
    parents, parent_owner, owners, counts, cost, smallest, count, plans = equal_plans(5, 2, budget)
    for rank in range(2):
        if smallest[rank] > 1:
            fewer = plan_chunks(
                parents, parent_owner, rank, owners, counts, budget, 10**9, record_bytes=12, parent_cost=cost,
                num_chunks=smallest[rank] - 1,
            )
            assert fewer.chunk_bytes.max() > budget or fewer.num_chunks > smallest[rank] - 1


def test_a_seconds_cap_spreads_parents_without_remote_bytes_and_a_rank_without_parents_is_planned():
    from fulqrum.gpu.full_strs.chunk_plan import (  # noqa: PLC0415
        plan_chunks,
        smallest_equal_chunks,
    )

    strings, counts = strings_and_counts(7)
    owners, _ = line_owners(strings, counts, 2, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = np.zeros(parents.num_parents, dtype=np.int32)
    cost = np.full(parents.num_parents, 1.0)
    one = plan_chunks(
        parents,
        parent_owner,
        0,
        np.zeros_like(owners),
        counts,
        10**12,
        10**13,
        record_bytes=12,
        count_own=False,
        parent_cost=cost,
        cap=10.0,
    )
    assert one.num_chunks >= parents.num_parents // 10
    assert one.chunk_seconds.max() <= 10.0 + 1e-9
    empty = plan_chunks(parents, parent_owner, 1, owners, counts, 12 * 100, parent_cost=cost, num_chunks=5, cap=2.0)
    assert empty.owned_parents.size == 0 and empty.num_chunks == 1 and empty.chunk_seconds.tolist() == [0.0]
    assert smallest_equal_chunks(parents, parent_owner, 1, owners, counts, 12 * 100, cost) == 1
    assert smallest_equal_chunks(parents, parent_owner, 1, owners, counts, 12 * 100, np.zeros(parents.num_parents)) == 1
