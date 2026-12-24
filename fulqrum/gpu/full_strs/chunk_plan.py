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

"""Chunk plan of the parents of one rank.

A rank multiplies the mixed pairs of the parents it owns. Each parent needs the x values of the lines (alpha strings)
of the parent that other ranks own. The parents go in parent order into chunks; the remote lines of one chunk are read
together and held in one buffer. All functions are pure functions of integer arrays.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

RECORD_BYTES = 12
HARD_LIMIT_FACTOR = 4


@dataclass(frozen=True)
class ChunkPlan:
    """The chunks of the parents that one rank owns.

    Attributes:
        owned_parents: The ids of the owned parents, in parent order.
        parent_first: The first owned parent (as a position in ``owned_parents``) of each chunk, with one more entry at
            the end.
        line_first: The first remote line of each chunk in ``lines``, with one more entry at the end.
        lines: The remote lines (alpha string ids) of every chunk, each chunk sorted by owner, then by id.
        line_owner: The rank that owns each remote line.
        line_dets: The determinants of each remote line.
        own_first: The first own line of each chunk in ``own_lines``, with one more entry at the end.
        own_lines: The lines of the chunk's parents that this rank owns, each chunk sorted by id.
        chunk_bytes: The record bytes of each chunk buffer: its remote lines plus the copy of its own lines.
        largest_parent: The parent with the largest remote record bytes, and those
            bytes.
        chunk_seconds: The predicted seconds of each chunk when the plan was cut by
            ``parent_cost``, else ``None``.
    """

    owned_parents: np.ndarray
    parent_first: np.ndarray
    line_first: np.ndarray
    lines: np.ndarray
    line_owner: np.ndarray
    line_dets: np.ndarray
    own_first: np.ndarray
    own_lines: np.ndarray
    chunk_bytes: np.ndarray
    largest_parent: tuple
    chunk_seconds: Optional[np.ndarray] = None

    @property
    def num_chunks(self):
        return self.chunk_bytes.size

    def chunk_own_lines(self, chunk):
        """Return the own lines of one chunk."""
        return self.own_lines[self.own_first[chunk] : self.own_first[chunk + 1]]

    def chunk_lines(self, chunk):
        """Return the ``(lines, owners, dets)`` of one chunk."""
        part = slice(self.line_first[chunk], self.line_first[chunk + 1])

        return self.lines[part], self.line_owner[part], self.line_dets[part]


def parent_chunks(cost, num_chunks):
    """Return the chunk of each parent when the parents, in order, are cut into ``num_chunks`` pieces of equal cost.

    A parent goes to the piece that holds the middle of its cost, so the chunk ids do not decrease and a parent never
    splits.
    """
    cost = np.asarray(cost, dtype=np.float64)
    total = float(cost.sum())
    if num_chunks <= 1 or total <= 0.0:
        return np.zeros(cost.size, dtype=np.int64)
    middle = np.cumsum(cost) - 0.5 * cost

    return np.minimum((middle * (num_chunks / total)).astype(np.int64), num_chunks - 1)


def smallest_equal_chunks(
    parents,
    parent_owner,
    rank,
    line_owner,
    counts,
    budget,
    parent_cost,
    record_bytes=RECORD_BYTES,
    count_own=True,
):
    """Return the smallest number of chunks of equal cost for which no chunk of ``rank`` exceeds ``budget`` bytes.

    A parent that alone exceeds the budget cannot be helped by more chunks; the search stops at one chunk for each
    parent.
    """
    line_owner = np.asarray(line_owner)
    counts = np.asarray(counts, dtype=np.int64)
    owned = np.flatnonzero(np.asarray(parent_owner) == rank)
    if owned.size == 0:
        return 1
    sizes = parents.first[owned + 1] - parents.first[owned]
    position = np.repeat(np.arange(owned.size), sizes)
    starts = np.repeat(parents.first[owned], sizes)
    within = np.arange(position.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    members = parents.members[starts + within]
    keep = np.ones(members.size, dtype=bool) if count_own else line_owner[members] != rank
    position, members = position[keep], members[keep]
    cost = np.asarray(parent_cost, dtype=np.float64)[owned]
    num_lines = int(line_owner.size)

    def largest(num_chunks):
        chunk = parent_chunks(cost, num_chunks)[position]
        unique = np.unique(chunk * num_lines + members)
        per_chunk = np.bincount(unique // num_lines, weights=counts[unique % num_lines] * record_bytes, minlength=num_chunks)

        return per_chunk.max()

    low = 1
    if largest(1) <= budget:
        return 1
    high = 2
    while high < owned.size and largest(high) > budget:
        low, high = high, min(2 * high, owned.size)
    if high >= owned.size and largest(owned.size) > budget:
        return int(owned.size)
    while high - low > 1:
        middle = (low + high) // 2
        if largest(middle) > budget:
            low = middle
        else:
            high = middle

    return int(high)


def _owned_members(parents, owned):
    """Return the member strings of the ``owned`` parents, parent after parent."""
    starts = parents.first[owned]
    lengths = parents.first[owned + 1] - starts
    at = np.repeat(starts - np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths)

    return parents.members[at + np.arange(int(lengths.sum()), dtype=np.int64)]


def _single_chunk_plan(parents, owned, line_owner, rank):
    """Return the plan of parents without remote lines, which is always one chunk, or None if a line is remote."""
    seen = np.zeros(len(line_owner), dtype=bool)
    seen[_owned_members(parents, owned)] = True
    own = np.flatnonzero(seen)
    if not np.all(line_owner[own] == rank):
        return None
    empty = np.zeros(0, dtype=np.int64)

    return ChunkPlan(
        owned_parents=owned.astype(np.int64),
        parent_first=np.array([0, len(owned)], dtype=np.int64),
        line_first=np.array([0, 0], dtype=np.int64),
        lines=empty,
        line_owner=np.zeros(0, dtype=np.int32),
        line_dets=empty,
        own_first=np.array([0, len(own)], dtype=np.int64),
        own_lines=own.astype(np.int64),
        chunk_bytes=np.zeros(1, dtype=np.int64),
        largest_parent=(-1, 0),
        chunk_seconds=None,
    )


def _plan_chunks_loop(
    parents,
    parent_owner,
    rank,
    line_owner,
    counts,
    budget,
    hard_limit=None,
    record_bytes=RECORD_BYTES,
    count_own=True,
    parent_cost=None,
    num_chunks=None,
    cap=None,
):
    """Return the ``ChunkPlan`` of the parents of ``rank``.

    A parent never splits: a chunk closes before the parent whose new lines would exceed ``budget`` bytes of buffer,
    and a parent that alone exceeds ``budget`` gets a chunk of its own. The lines are the remote lines and, with
    ``count_own``, the own lines that the buffer copies.

    Args:
        parents: The ``UnionParents``.
        parent_owner: The owning rank of each parent.
        rank: The rank to plan for.
        line_owner: The owning rank of each alpha string.
        counts: The determinants of each alpha string.
        budget: The record bytes of a chunk buffer.
        count_own: If True, the buffer holds a copy of the own lines of the chunk, and they count against the budget.
        hard_limit: The most record bytes of one chunk; default ``HARD_LIMIT_FACTOR * budget``.
        record_bytes: The bytes of the x record of one determinant.
        parent_cost: The predicted seconds of each parent; with ``num_chunks`` the chunks hold equal seconds instead of
            equal bytes.
        num_chunks: The number of chunks of equal cost; a chunk that would exceed ``budget`` still closes early.
        cap: The most predicted seconds of a chunk (with ``parent_cost``): a chunk closes before the parent that would
            exceed it, and a parent above the cap gets a chunk of its own. Parents without remote bytes still spread by
            seconds.

    Raises:
        ValueError: A parent needs more than ``hard_limit`` bytes of chunk buffer.
    """
    hard_limit = HARD_LIMIT_FACTOR * budget if hard_limit is None else hard_limit
    line_owner = np.asarray(line_owner)
    counts = np.asarray(counts, dtype=np.int64)
    owned = np.flatnonzero(np.asarray(parent_owner) == rank)
    equal = parent_cost is not None and num_chunks is not None
    costs = (
        None
        if parent_cost is None
        else np.asarray(parent_cost, dtype=np.float64)[owned]
    )
    current_seconds = 0.0
    assigned = parent_chunks(np.asarray(parent_cost, dtype=np.float64)[owned], num_chunks) if equal else None
    parent_first, line_first = [0], [0]
    chunk_lines, chunk_own, chunk_bytes = [], [], []
    current, current_own, current_bytes = {}, {}, 0
    largest = (-1, 0)
    for position, parent in enumerate(owned):
        members = parents.members[parents.first[parent] : parents.first[parent + 1]]
        remote = members[line_owner[members] != rank]
        mine = members[line_owner[members] == rank]
        parent_bytes = (int(counts[remote].sum()) + (int(counts[mine].sum()) if count_own else 0)) * record_bytes
        if parent_bytes > largest[1]:
            largest = (int(parent), parent_bytes)
        if parent_bytes > hard_limit:
            raise ValueError(
                f"parent {int(parent)} needs {parent_bytes} bytes of x, more than the limit of {hard_limit} bytes; "
                "use a larger chunk budget or fewer ranks"
            )
        new = [int(s) for s in remote if int(s) not in current]
        new_own = [int(s) for s in mine if int(s) not in current_own]
        new_bytes = sum(int(counts[s]) for s in (new + new_own if count_own else new)) * record_bytes
        split = equal and position > 0 and assigned[position] != assigned[position - 1]
        over = cap is not None and costs is not None and current_seconds + costs[position] > cap
        if (current or current_own) and (split or over or current_bytes + new_bytes > budget):
            chunk_lines.append(current)
            chunk_own.append(current_own)
            chunk_bytes.append(current_bytes)
            parent_first.append(position)
            current, current_own, current_bytes, current_seconds = {}, {}, 0, 0.0
            new = [int(s) for s in remote]
            new_own = [int(s) for s in mine]
            new_bytes = parent_bytes
        for s in new:
            current[s] = True
        for s in new_own:
            current_own[s] = True
        current_bytes += new_bytes
        if costs is not None:
            current_seconds += float(costs[position])
    if parent_first[-1] < len(owned) or not chunk_bytes:
        chunk_lines.append(current)
        chunk_own.append(current_own)
        chunk_bytes.append(current_bytes)
    parent_first.append(len(owned))
    flat, owners, dets = [], [], []
    own_flat, own_first = [], [0]
    for lines in chunk_own:
        own_flat.extend(sorted(lines))
        own_first.append(len(own_flat))
    for lines in chunk_lines:
        ordered = sorted(lines, key=lambda s: (int(line_owner[s]), s))
        flat.extend(ordered)
        owners.extend(int(line_owner[s]) for s in ordered)
        dets.extend(int(counts[s]) for s in ordered)
        line_first.append(len(flat))

    chunk_seconds = None
    if costs is not None:
        total = np.concatenate(([0.0], np.cumsum(np.asarray(parent_cost, dtype=np.float64)[owned])))
        chunk_seconds = (
            total[np.array(parent_first[1:])] - total[np.array(parent_first[:-1])]
        )

    return ChunkPlan(
        owned_parents=owned.astype(np.int64),
        parent_first=np.array(parent_first, dtype=np.int64),
        line_first=np.array(line_first, dtype=np.int64),
        lines=np.array(flat, dtype=np.int64),
        line_owner=np.array(owners, dtype=np.int32),
        line_dets=np.array(dets, dtype=np.int64),
        own_first=np.array(own_first, dtype=np.int64),
        own_lines=np.array(own_flat, dtype=np.int64),
        chunk_bytes=np.array(chunk_bytes, dtype=np.int64),
        largest_parent=largest,
        chunk_seconds=chunk_seconds,
    )


def plan_chunks(
    parents,
    parent_owner,
    rank,
    line_owner,
    counts,
    budget,
    hard_limit=None,
    record_bytes=RECORD_BYTES,
    count_own=True,
    parent_cost=None,
    num_chunks=None,
    cap=None,
):
    """Return the ``ChunkPlan`` of the parents of ``rank``; the arguments are those of ``_plan_chunks_loop``.

    Parents without remote lines, with the own lines outside the budget (``count_own`` False) and no cost, always make
    one chunk. That plan is built from the arrays at once; every other plan is cut parent by parent.
    """
    owned = np.flatnonzero(np.asarray(parent_owner) == rank)
    hard = HARD_LIMIT_FACTOR * budget if hard_limit is None else hard_limit
    if (
        owned.size
        and not count_own
        and parent_cost is None
        and num_chunks is None
        and cap is None
        and budget >= 0
        and hard >= 0
    ):
        plan = _single_chunk_plan(parents, owned, np.asarray(line_owner), rank)
        if plan is not None:
            return plan

    return _plan_chunks_loop(
        parents,
        parent_owner,
        rank,
        line_owner,
        counts,
        budget,
        hard_limit,
        record_bytes,
        count_own,
        parent_cost,
        num_chunks,
        cap,
    )
