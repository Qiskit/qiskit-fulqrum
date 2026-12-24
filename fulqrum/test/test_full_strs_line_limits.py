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

"""The limits of the whole-line placement: every rank gets a string of each spin, and the error names a rank count."""

import re

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.gpu.full_strs.lines import (
    _problem_message,
    equal_cut,
    line_owners,
    line_violations,
    max_ranks,
    nonempty_starts,
    rank_imbalance,
    place,
)
from fulqrum.test.test_full_strs_lines import NUM_ORBITALS, make_keys

# Two heavy strings side by side: the mid-weight rule puts both on ranks 0 and 2, and no hub (5 <= 1.5 * 11 / 3).
HEAVY_NEIGHBOURS = np.array([1, 5, 5], dtype=np.int64)


def test_the_equal_cut_leaves_a_rank_without_strings_next_to_two_heavy_strings():
    starts = equal_cut(HEAVY_NEIGHBOURS, 3)
    assert starts.tolist() == [0, 2, 2, 3]
    assert np.diff(starts).min() == 0


def test_every_rank_gets_a_string_when_there_are_as_many_strings_as_ranks():
    owners, found = line_owners(np.arange(3, dtype=np.uint64), HEAVY_NEIGHBOURS, 3, 4, order="given")
    assert found == []
    assert sorted(owners.tolist()) == [0, 1, 2]


def accepted(counts_alpha, counts_beta, size):
    """True if the line rules pass at ``size`` ranks for both spins, with the given order of the strings."""
    for counts in (counts_alpha, counts_beta):
        _, found = line_owners(np.arange(len(counts), dtype=np.uint64), counts, size, 40, order="given")
        if found:
            return False

    return True


@pytest.mark.parametrize("seed", range(40))
def test_the_largest_rank_count_equals_a_search_over_every_count(seed):
    rng = np.random.default_rng(seed)
    counts_alpha = rng.integers(1, int(rng.integers(2, 40)), int(rng.integers(1, 30))).astype(np.int64)
    counts_beta = rng.integers(1, int(rng.integers(2, 40)), int(rng.integers(1, 30))).astype(np.int64)
    works = [size for size in range(1, 40) if accepted(counts_alpha, counts_beta, size)]
    assert works == list(range(1, max_ranks(counts_alpha, counts_beta) + 1))


def test_a_string_at_exactly_one_and_a_half_times_the_mean_is_allowed():
    counts = np.array([3, 1, 1, 1, 1, 1], dtype=np.int64)
    assert 2 * 3 * 4 == 3 * int(counts.sum())
    assert line_violations(counts, 4) == []
    assert line_violations(counts, 5)[0][:3] == ("hub", 0, 3)
    assert max_ranks(counts, counts) == 4


@pytest.mark.parametrize("seed", range(40))
def test_the_clamp_leaves_every_cut_that_has_no_empty_rank_unchanged(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 12))
    weights = rng.integers(1, 30, int(rng.integers(size, 80))).astype(np.int64)
    starts = equal_cut(weights, size)
    clamped = nonempty_starts(starts)
    assert clamped[0] == 0 and clamped[-1] == len(weights)
    assert np.diff(clamped).min() >= 1
    if np.diff(starts).min() >= 1:
        assert np.array_equal(clamped, starts)


def test_the_clamp_moves_the_cut_of_two_heavy_neighbours_by_one_string():
    assert nonempty_starts(equal_cut(HEAVY_NEIGHBOURS, 3)).tolist() == [0, 1, 2, 3]


def placement_message(keys, size):
    results = run_ranks(
        LocalComm.create(size, timeout=300.0),
        lambda comm: _place_or_message(comm, keys, size),
    )

    return results


def _place_or_message(comm, keys, size):
    parts = np.array_split(keys[np.random.default_rng(5).permutation(len(keys))], size)
    try:
        place(comm, parts[comm.Get_rank()], NUM_ORBITALS)
    except ValueError as error:
        return f"{type(error).__name__}: {error}"

    return None


def test_the_refusal_names_the_largest_working_rank_count_on_every_rank():
    keys = make_keys(2_000, 8)
    refused = placement_message(keys, 512)
    assert len(set(refused)) == 1 and refused[0] is not None
    match = re.search(r"up to 512 that works for this list is (\d+); run with at most (\d+) ranks", refused[0])
    assert match and match.group(1) == match.group(2)
    best = int(match.group(1))
    assert best < 512
    assert placement_message(keys, best) == [None] * best
    assert placement_message(keys, best + 1)[0] is not None


def test_the_refusal_lists_every_violated_rule_of_both_spins():
    problems = [(0, "hub", 2, 9, 4.0), (1, "few_strings", -1, 3, 8), (1, "hub", 0, 7, 4.0)]
    strings = [np.arange(5, dtype=np.uint64)[:, None], np.arange(3, dtype=np.uint64)[:, None]]
    counts = (np.array([1, 1, 9, 1, 1], dtype=np.int64), np.array([7, 1, 1], dtype=np.int64))
    message = _problem_message(problems, strings, 8, counts)
    assert "alpha string [2] has 9 determinants" in message
    assert "3 beta strings are too few for 8 ranks" in message
    assert "beta string [0] has 7 determinants" in message
    assert "that works for this list is" in message


def test_no_rank_count_is_suggested_below_the_row_limit():
    counts = (np.array([1 << 40, 1 << 40], dtype=np.int64),) * 2
    strings = [np.arange(2, dtype=np.uint64)[:, None]] * 2
    message = _problem_message([(0, "few_strings", -1, 2, 4)], strings, 4, counts)
    assert message.endswith("no rank count up to 4 works for this list")


def test_the_imbalance_is_the_busiest_rank_over_the_mean():
    owners = np.array([0, 0, 1, 2], dtype=np.int32)
    assert rank_imbalance(np.array([4, 2, 3, 3]), owners, 3) == pytest.approx(6 / 4)


def test_a_list_with_a_few_strings_at_many_ranks_gives_a_short_message():
    counts = (np.array([4, 4, 4], dtype=np.int64),) * 2
    strings = [np.arange(3, dtype=np.uint64)[:, None]] * 2
    problems = []
    for spin in (0, 1):
        _, found = line_owners(strings[spin][:, 0], counts[spin], 64, 8, order="given")
        problems.extend((spin, *reason) for reason in found)
    assert sum(item[1] == "empty_rank" for item in problems) > 100
    message = _problem_message(problems, strings, 64, counts)
    assert len(message) < 700 and "owns no" not in message
    assert "3 alpha strings are too few for 64 ranks" in message
