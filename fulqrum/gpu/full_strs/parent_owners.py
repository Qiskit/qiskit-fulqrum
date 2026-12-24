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

"""Union parents of the alpha strings and the rank that owns each parent.

A union parent is an alpha string with one empty orbital filled. Strings that share a parent differ by one single
move, and each pair of such strings has exactly one parent. The rank that owns a parent combines the mixed pairs of
all strings of the parent. All functions are pure functions of integer arrays, so every rank gets the same answer.
"""

from dataclasses import dataclass

import numpy as np

from .lines import _bit_columns


@dataclass(frozen=True)
class UnionParents:
    """The union parents that at least two strings share.

    Attributes:
        words: The parent bits as an ``(n, W)`` uint64 array, in parent order.
        first: The start of the strings of each parent in ``members``, with one more entry at the end.
        members: The string ids of each parent, ascending.
    """

    words: np.ndarray
    first: np.ndarray
    members: np.ndarray

    @property
    def num_parents(self):
        return self.words.shape[0]

    @property
    def parent_of_member(self):
        """Return the parent of every entry of ``members``."""
        return np.repeat(np.arange(self.num_parents), np.diff(self.first))


def union_parents(strings, counts, num_orbitals):
    """Return the ``UnionParents`` of alpha ``strings``, with the parents in tree order of their bits.

    Args:
        strings: The strings as an ``(n, W)`` array of uint64 words.
        counts: The determinants of each string; they rank the orbitals as ``tree_order`` does.
        num_orbitals: The number of orbitals.
    """
    strings = np.asarray(strings, dtype=np.uint64).reshape(len(strings), -1)
    counts = np.asarray(counts, dtype=np.int64)
    bits = _bit_columns(strings, num_orbitals)
    occupied = (bits * counts[:, None]).sum(axis=0)
    ranked = np.argsort(np.abs(2 * occupied - int(counts.sum())), kind="stable")
    string_ids, orbitals = np.nonzero(bits == 0)
    words = strings[string_ids].copy()
    one = np.uint64(1)
    for word in range(strings.shape[1]):
        inside = (orbitals // 64) == word
        words[inside, word] |= one << (orbitals[inside] % 64).astype(np.uint64)
    order = np.lexsort(tuple(words[:, w] for w in range(strings.shape[1])))
    words, string_ids = words[order], string_ids[order]
    new = np.ones(len(words), dtype=bool)
    new[1:] = np.any(words[1:] != words[:-1], axis=1)
    start = np.flatnonzero(new)
    size = np.diff(np.append(start, len(words)))
    shared = size >= 2
    keep = np.repeat(shared, size)
    words, string_ids = words[keep], string_ids[keep]
    sizes = size[shared]
    first = np.concatenate(([0], np.cumsum(sizes)))
    parent_words = words[first[:-1]]
    parent_bits = _bit_columns(parent_words, num_orbitals)
    tree = np.lexsort(parent_bits[:, ranked[::-1]].T)
    rank_of_parent = np.empty(len(tree), dtype=np.int64)
    rank_of_parent[tree] = np.arange(len(tree))
    member_parent = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((string_ids, rank_of_parent[member_parent]))
    new_sizes = sizes[tree]

    return UnionParents(
        words=parent_words[tree],
        first=np.concatenate(([0], np.cumsum(new_sizes))),
        members=string_ids[order].astype(np.int64),
    )


def parent_rank_weights(parents, owners, counts, size):
    """Return the determinants of each parent's strings on each rank as sorted ``(parent, rank, dets)`` arrays."""
    parent = parents.parent_of_member
    rank = np.asarray(owners, dtype=np.int64)[parents.members]
    dets = np.asarray(counts, dtype=np.int64)[parents.members]
    if dets.size == 0:
        empty = np.zeros(0, dtype=np.int64)

        return empty, empty, empty
    flat = parent * size + rank
    order = np.argsort(flat, kind="stable")
    flat, dets = flat[order], dets[order]
    start = np.flatnonzero(np.concatenate(([True], flat[1:] != flat[:-1])))
    total = np.add.reduceat(dets, start)
    pair = flat[start]

    return pair // size, pair % size, total


def most_dets_owners(parents, owners, counts, size):
    """Return the owner of each parent: the rank with most determinants of its strings, ties to the lowest rank."""
    if parents.num_parents == 0:
        return np.zeros(0, dtype=np.int32)
    parent, rank, dets = parent_rank_weights(parents, owners, counts, size)
    order = np.lexsort((rank, -dets, parent))
    parent, rank = parent[order], rank[order]
    first = np.concatenate(([True], parent[1:] != parent[:-1]))
    result = np.full(parents.num_parents, -1, dtype=np.int32)
    result[parent[first]] = rank[first]

    return result


def work_greedy_owners(
    parents, owners, weights, base, size, counts=None, x_in_cap=None
):
    """Return the owner of each parent, balancing the total work of the ranks.

    Parents go by decreasing weight (ties by parent id); each goes to the rank that owns a string of the parent and has
    the least work so far, ties to the lowest rank. With ``x_in_cap`` the choice also bounds the strings that
    each rank pulls from other ranks; see ``capped_owners``.

    Args:
        parents: The ``UnionParents``.
        owners: The owning rank of each string.
        weights: The integer work of each parent.
        base: The work each rank has before the parents, e.g. its same-spin work.
        size: The number of ranks.
        counts: The determinants of each string; needed with ``x_in_cap``.
        x_in_cap: None for the plain rule, else the factor of the mean pulled determinants that a rank may reach.
    """
    weights = np.asarray(weights)
    load = np.array(base, dtype=np.float64).copy()
    ranks = np.asarray(owners, dtype=np.int64)[parents.members]
    result = np.empty(parents.num_parents, dtype=np.int32)
    order = np.lexsort((np.arange(parents.num_parents), -weights))
    for k in order:
        candidates = np.unique(ranks[parents.first[k] : parents.first[k + 1]])
        best = candidates[np.argmin(load[candidates])]
        result[k] = best
        load[best] += weights[k]
    if x_in_cap is None or size == 1:
        return result

    return capped_owners(parents, owners, weights, base, size, counts, float(x_in_cap), order, result)


def pulled_dets(parents, parent_owner, owners, counts, size):
    """Return, for each rank, the determinants of the distinct strings of its parents that other ranks own."""
    rank = np.asarray(parent_owner, dtype=np.int64)[parents.parent_of_member]
    pair = np.unique(rank * len(counts) + parents.members)
    pair_rank, string = pair // len(counts), pair % len(counts)
    remote = np.asarray(owners, dtype=np.int64)[string] != pair_rank

    return np.bincount(pair_rank[remote], weights=np.asarray(counts)[string[remote]], minlength=size)


def capped_owners(parents, owners, weights, base, size, counts, factor, order, plain):
    """Return parent owners that keep the strings pulled by each rank under ``factor`` times their plain mean.

    Parents go in the order of the plain rule. Each goes to the least loaded rank that owns a string of the parent and
    stays under the cap; else to the least loaded rank of all that does; else to the owner that pulls the fewest
    determinants. The cap is ``factor`` times the mean pulled determinants of the ``plain`` owners.
    """
    counts = np.asarray(counts, dtype=np.float64)
    owners = np.asarray(owners, dtype=np.int64)
    cap = factor * pulled_dets(parents, plain, owners, counts, size).mean()
    load = np.array(base, dtype=np.float64).copy()
    pulled = np.zeros(size, dtype=np.float64)
    seen = np.zeros((size, len(counts)), dtype=bool)
    ranks_of = owners[parents.members]
    result = np.empty(parents.num_parents, dtype=np.int32)
    everyone = np.arange(size)
    for k in order:
        first, last = parents.first[k], parents.first[k + 1]
        strings = parents.members[first:last]
        dets = counts[strings]
        owner_of = ranks_of[first:last]
        candidates = np.unique(owner_of)
        by_load = candidates[np.lexsort((candidates, load[candidates]))]

        def added(rank):
            return dets[(owner_of != rank) & ~seen[rank, strings]].sum()

        pick = -1
        for rank in by_load:
            if pulled[rank] + added(rank) <= cap:
                pick = rank
                break
        if pick < 0:
            for rank in everyone[np.lexsort((everyone, load))]:
                if pulled[rank] + added(rank) <= cap:
                    pick = rank
                    break
        if pick < 0:
            pick = by_load[0]
            for rank in by_load:
                if pulled[rank] + added(rank) < pulled[pick] + added(pick):
                    pick = rank
        new = (owner_of != pick) & ~seen[pick, strings]
        seen[pick, strings[new]] = True
        pulled[pick] += dets[new].sum()
        load[pick] += weights[k]
        result[k] = pick

    return result
