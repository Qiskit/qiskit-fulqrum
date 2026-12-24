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


"""Whole-line placement: each rank owns all determinants of some alpha strings and some beta strings.

The alpha-line layout holds the determinants of the alpha strings that a rank owns, and the beta-line layout those of
its beta strings. The functions below are pure functions of arrays, so a host replay can call them for one rank without
a communicator. ``place`` moves the keys with a communicator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.wide import sort_unique_1d
from ..distributed.local_comm import mpi_namespace
from ..distributed.rank_agreement import raise_on_every_rank, run_on_every_rank
from .distribute import _pieces, check_keys, exchange_rows
from .host_build import smallest_build_bytes
from .host_words import host_module
from .tile_dispatch import union_strings

# A line may hold at most this multiple of the mean determinant count of a rank.
HUB_NUMERATOR, HUB_DENOMINATOR = 3, 2
HUB_FACTOR = HUB_NUMERATOR / HUB_DENOMINATOR
MAX_ROWS = (1 << 31) - 1
ID_BITS = np.uint64(32)
PIECE_DETS = 1 << 26
ID_MASK = np.uint64(0xFFFFFFFF)


def equal_cut(weights, size):
    """Return ``size + 1`` cut points that give each rank about the same weight.

    Args:
        weights: The weight of each string, in the order of the cut.
        size: The number of ranks.

    Returns:
        Non-decreasing indices ``starts``: rank ``p`` gets the strings ``starts[p]:starts[p + 1]``. A string goes
        to the rank that holds the middle of its weight.
    """
    weights = np.asarray(weights, dtype=np.int64)
    total = int(weights.sum())
    twice_middle = 2 * np.cumsum(weights) - weights
    thresholds = 2 * total * np.arange(size + 1, dtype=np.int64)
    starts = np.searchsorted(twice_middle * size, thresholds, side="left")
    starts[0], starts[-1] = 0, weights.size
    return starts


def nonempty_starts(starts):
    """Return ``starts`` moved so that every rank gets at least one string; unchanged if it already does.

    Needs at least as many strings as ranks.
    """
    starts = np.array(starts, dtype=np.int64)
    size = starts.size - 1
    for rank in range(1, size):
        starts[rank] = max(starts[rank], starts[rank - 1] + 1)
    for rank in range(size - 1, 0, -1):
        starts[rank] = min(starts[rank], starts[rank + 1] - 1)

    return starts


def _bit_columns(strings, num_orbitals):
    """Return the occupations of an ``(n, W)`` array of strings as an ``(n, num_orbitals)`` uint8 array."""
    strings = np.asarray(strings, dtype=np.uint64)
    if strings.ndim != 2:
        strings = strings.reshape(len(strings), 1)
    bits = np.empty((strings.shape[0], num_orbitals), dtype=np.uint8)
    for orbital in range(num_orbitals):
        word, shift = divmod(orbital, 64)
        bits[:, orbital] = (strings[:, word] >> np.uint64(shift)) & np.uint64(1)
    return bits


def tree_order(strings, counts, num_orbitals):
    """Return the string indices in tree order.

    Orbitals are ranked by the integer ``|2 occupied - total|``, ties by orbital index. Strings are sorted
    by their occupations in that order of orbitals, the most undecided orbital first.
    """
    counts = np.asarray(counts, dtype=np.int64)
    bits = _bit_columns(strings, num_orbitals)
    occupied = (bits * counts[:, None]).sum(axis=0)
    ranked = np.argsort(np.abs(2 * occupied - int(counts.sum())), kind="stable")
    return np.lexsort(bits[:, ranked[::-1]].T)


def line_violations(counts, size):
    """Return the reasons why the strings cannot be cut into whole lines for ``size`` ranks.

    Returns:
        A list of ``(kind, string index, value, limit)``. ``kind`` is ``"hub"`` for a string with more
        determinants than ``HUB_FACTOR`` times the mean of a rank, and ``"few_strings"`` if there are fewer
        strings than ranks (the index is then -1 and the value the count).
        One rank holds every line, so the list is empty for ``size == 1``.
    """
    if size == 1:
        return []

    counts = np.asarray(counts, dtype=np.int64)
    found = []
    limit = HUB_FACTOR * int(counts.sum()) / size
    for index in np.flatnonzero(HUB_DENOMINATOR * counts * size > HUB_NUMERATOR * int(counts.sum())):
        found.append(("hub", int(index), int(counts[index]), limit))
    if counts.size < size:
        found.append(("few_strings", -1, int(counts.size), size))

    return found


def max_ranks(counts_alpha, counts_beta):
    """Return the largest rank count at which ``line_violations`` finds nothing, for both spins.

    The hub rule needs ``HUB_DENOMINATOR * count * ranks <= HUB_NUMERATOR * total`` for every string, and every rank needs a
    string of each spin.
    """
    bound = min(len(counts_alpha), len(counts_beta))
    for counts in (counts_alpha, counts_beta):
        counts = np.asarray(counts, dtype=np.int64)
        bound = min(bound, (HUB_NUMERATOR * int(counts.sum())) // (HUB_DENOMINATOR * int(counts.max())))

    return max(bound, 1)


def rank_imbalance(counts, owners, size):
    """Return the determinants of the busiest rank divided by the mean of a rank, for one spin."""
    per_rank = np.bincount(owners, weights=np.asarray(counts, dtype=np.float64), minlength=size)

    return float(per_rank.max() / per_rank.mean())


def line_owners(strings, counts, size, num_orbitals, order="tree", cut=None):
    """Return the owning rank of each string of one spin, and the violations of the line rules.

    Args:
        strings: The strings as an ``(n, W)`` array of uint64 words, or an ``(n,)`` array if ``W = 1``.
        counts: The determinants of each string.
        size: The number of ranks.
        num_orbitals: The number of orbitals of one spin.
        order: ``"tree"`` or ``"given"`` (the order of ``strings``).
        cut: A callable ``cut(weights, size)`` that takes the counts in the sorted order and returns ``size + 1``
            cut points; ``equal_cut`` by default.

    Returns:
        The owners as an int32 array, and the list of ``line_violations``. A rank without determinants is
        reported as ``("empty_rank", rank, 0, 1)``.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if order == "tree":
        ordered = tree_order(strings, counts, num_orbitals)
    elif order == "given":
        ordered = np.arange(counts.size)
    else:
        raise ValueError(f"unknown line order {order!r}")
    starts = np.asarray((cut or equal_cut)(counts[ordered], size), dtype=np.int64)
    if counts.size >= size:
        starts = nonempty_starts(starts)
    owners = np.empty(counts.size, dtype=np.int32)
    owners[ordered] = np.searchsorted(starts, np.arange(counts.size), side="right") - 1
    found = line_violations(counts, size)
    rows = np.bincount(owners, weights=counts, minlength=size)
    for rank in np.flatnonzero(rows == 0):
        found.append(("empty_rank", int(rank), 0, 1))

    return owners, found


@dataclass(frozen=True)
class LocalRows:
    """The rows of one layout of one rank, in the row order of a rank-local ``BitmapIndex``.

    Attributes:
        row: The local row of each determinant, in the order of the arrays that built it.
        dets: The determinants in row order, each as the local alpha id in the high half and the local beta id
            in the low half.
        alpha_strings, beta_strings: The global ids of the strings that the rank holds, by local string id.
        alpha_counts, beta_counts: The determinants of each local string.
    """

    row: np.ndarray
    dets: np.ndarray
    alpha_strings: np.ndarray
    beta_strings: np.ndarray
    alpha_counts: np.ndarray
    beta_counts: np.ndarray


def count_ranks(counts):
    """Return the position of each string in the order of decreasing determinant count, ties by string id."""
    counts = np.asarray(counts, dtype=np.int64)
    ranks = np.empty(counts.size, dtype=np.int64)
    ranks[np.argsort(-counts, kind="stable")] = np.arange(counts.size)

    return ranks


def local_rows(alpha, beta, ranks=None, hold_all=(False, False)):
    """Return the ``LocalRows`` of determinants with global string ids ``alpha`` and ``beta``.

    Local string ids of a spin with an array in ``ranks`` (one ``count_ranks`` array or ``None`` per spin) follow
    that global order, so they are monotone over the held strings on every rank. Other spins go by decreasing
    local determinant count, ties by global id. A spin in ``hold_all`` (it needs ``ranks``) holds every string, so
    its local id is the global rank and strings without determinants have a count of zero. Rows go by local alpha
    id, then local beta id.
    """
    alpha, beta = np.asarray(alpha), np.asarray(beta)
    held, local_ids, counts = [], [], []
    for spin, ids in enumerate((alpha, beta)):
        size = ranks[spin].size if ranks is not None and ranks[spin] is not None else 0
        number = np.bincount(ids, minlength=size).astype(np.int64)
        lookup = np.zeros(number.size, dtype=np.uint32)
        strings = np.arange(number.size) if hold_all[spin] else np.flatnonzero(number)
        number = number[strings]
        order = np.argsort(-number if ranks is None or ranks[spin] is None else ranks[spin][strings], kind="stable")
        lookup[strings[order]] = np.arange(order.size, dtype=np.uint32)
        held.append(strings[order])
        counts.append(number[order])
        local_ids.append(lookup[ids])
    packed = local_ids[0].astype(np.uint64)
    packed <<= ID_BITS
    packed |= local_ids[1]
    del local_ids
    order = np.argsort(packed, kind="stable")
    row = np.empty(order.size, dtype=np.int32)
    row[order] = np.arange(order.size, dtype=np.int32)
    packed = packed[order]
    del order

    return LocalRows(row, packed, held[0], held[1], counts[0], counts[1])


@dataclass(frozen=True)
class TransposePlan:
    """The exchange that moves a vector between the two layouts of one rank, in blocks of the beta-line layout.

    The beta-line layout is cut into blocks of whole beta lines. For block ``j`` the
    alpha-line to beta-line direction sends ``x_alpha_line[pack]`` in chunks of
    ``send_counts[j]`` and writes the received elements to ``x_beta_line[unpack]``,
    where ``x_beta_line`` holds the rows of block ``j``. The beta-line to alpha-line
    direction swaps the roles: it sends ``y_beta_line[unpack]`` in chunks of
    ``recv_counts[j]`` and adds the received elements to ``y_alpha_line[pack]``. The
    counts have one row per block and one column per rank; ``pack`` and ``unpack`` list
    the chunks block by block, then rank by rank.
    """

    pack: np.ndarray
    unpack: np.ndarray
    send_counts: np.ndarray
    recv_counts: np.ndarray

    @property
    def num_blocks(self):
        return self.send_counts.shape[0]

    @property
    def send_displs(self):
        flat = self.send_counts.ravel()

        return (np.cumsum(flat) - flat).reshape(self.send_counts.shape).astype(np.int64)

    @property
    def recv_displs(self):
        flat = self.recv_counts.ravel()

        return (np.cumsum(flat) - flat).reshape(self.recv_counts.shape).astype(np.int64)


def _peer_order(peer, num_peers):
    """Return the indices that stably sort ``peer``, a vector of values below ``num_peers``.

    The determinants arrive sorted by global alpha id, then beta id, so the stable sort keeps that order inside a peer.
    """
    if num_peers < 2**16:
        peer = peer.astype(np.uint16)

    return np.argsort(peer, kind="stable")


def _as_rows(rows):
    """Return local row numbers as int32; raise if a rank holds 2**31 rows or more."""
    if rows.size and int(rows.max()) >= 2**31:
        raise ValueError("a rank holds 2**31 or more rows; use more ranks")

    return rows.astype(np.int32, copy=False)


def block_cut(held_counts, blocks):
    """Return the block of each held beta line, in the order of ``held_counts``: blocks of about equal determinants."""
    cut = equal_cut(held_counts, blocks)

    return np.searchsorted(cut[1:], np.arange(len(held_counts)), side="right").astype(np.int32)


def transpose_plan(
    alpha_in_alpha_line,
    beta_in_alpha_line,
    rows_alpha_line,
    alpha_in_beta_line,
    beta_in_beta_line,
    rows_beta_line,
    owner_alpha,
    owner_beta,
    size,
    block_of_beta=None,
    blocks=1,
):
    """Return the ``TransposePlan`` of a rank from the global string ids of its determinants in both layouts.

    Args:
        alpha_in_alpha_line, beta_in_alpha_line: The determinants of the alpha-line
            layout, which the rank owns by alpha string, sorted by alpha id, then beta
            id. The same holds for the beta-line layout.
        rows_alpha_line: The local row of each of them in the alpha-line layout.
        alpha_in_beta_line, beta_in_beta_line, rows_beta_line: The same for the
            beta-line layout, which the rank owns by beta string. With ``blocks`` above
            1, ``rows_beta_line`` is a list with, for each block, the local rows of the
            determinants of the block in the order that they have in
            ``alpha_in_beta_line``.
        owner_alpha, owner_beta: The owning rank of each string.
        size: The number of ranks.
        block_of_beta: The block of every beta string in the beta-line layout of its owner; ``None`` for one block.
        blocks: The number of blocks of the beta-line layout, the same on every rank.
    """
    if block_of_beta is None:
        block_of_beta = np.zeros(len(owner_beta), dtype=np.int32)
        rows_beta_line = [rows_beta_line]
    beta_in_alpha_line, alpha_in_beta_line, beta_in_beta_line = (
        np.asarray(beta_in_alpha_line),
        np.asarray(alpha_in_beta_line),
        np.asarray(beta_in_beta_line),
    )
    block_of_beta = np.asarray(block_of_beta, dtype=np.int32)
    owner_alpha = np.asarray(owner_alpha, dtype=np.int32)
    send_to = block_of_beta * np.int32(size) + np.asarray(owner_beta, dtype=np.int32)
    send_peer = send_to[beta_in_alpha_line]
    order = _peer_order(send_peer, blocks * size)
    pack = _as_rows(np.asarray(rows_alpha_line)[order])
    send_counts = np.bincount(send_peer, minlength=blocks * size).reshape(blocks, size).astype(np.int64)
    del order, send_peer

    unpack, recv_counts = [], np.zeros((blocks, size), dtype=np.int64)
    block_in_beta_line = block_of_beta[beta_in_beta_line] if blocks > 1 else None
    for block in range(blocks):
        if blocks == 1:
            recv_peer = owner_alpha[alpha_in_beta_line]
        else:
            mine = np.flatnonzero(block_in_beta_line == block)
            recv_peer = owner_alpha[alpha_in_beta_line[mine]]
        if not recv_peer.size:
            continue
        order = _peer_order(recv_peer, size)
        unpack.append(_as_rows(np.asarray(rows_beta_line[block])[order]))
        recv_counts[block] = np.bincount(recv_peer, minlength=size)

    unpack = np.concatenate(unpack) if unpack else np.zeros(0, dtype=np.int32)

    return TransposePlan(pack, unpack, send_counts, recv_counts)


@dataclass(frozen=True)
class Placement:
    """The result of ``place`` on one rank.

    Attributes:
        strings: The alpha and the beta strings of all determinants, as ``(n, W)`` uint64 arrays, in global id order.
        counts: The determinants of each string, for both spins.
        owners: The owning rank of each string, for both spins.
        dets_alpha_line, dets_beta_line: Properties; the global ids ``(alpha, beta)`` of
            the determinants of the rank in the alpha-line layout and the beta-line
            layout, sorted by alpha id then beta id. They are built on each access.
        rows_alpha_line, rows_beta_line: The ``LocalRows`` of the two layouts; ``rows_beta_line`` is that of the whole
            of the beta-line layout.
        blocks_beta_line: The ``LocalRows`` of each block of the beta-line layout,
            ``None`` for a block without determinants. With one block it is
            ``(rows_beta_line,)``.
        plan: The ``TransposePlan``.
        num_rows: The number of determinants of all ranks.
    """

    strings: tuple
    counts: tuple
    owners: tuple
    rows_alpha_line: LocalRows
    rows_beta_line: LocalRows
    blocks_beta_line: tuple
    plan: TransposePlan
    num_rows: int

    @property
    def dets_alpha_line(self):
        return _global_ids(self.rows_alpha_line)

    @property
    def dets_beta_line(self):
        return _global_ids(self.rows_beta_line)


def _global_ids(rows):
    """Return the global ``(alpha, beta)`` string ids of the determinants of ``rows``, in sorted global order."""
    alpha, beta = _unpack(rows.dets[rows.row])

    return rows.alpha_strings[alpha], rows.beta_strings[beta]


def row_keys(strings, rows):
    """Return the keys of the determinants in row order, as ``(n, 2W)`` uint64: alpha words, then beta words."""
    alpha, beta = _unpack(rows.dets)
    held = (strings[0][rows.alpha_strings][alpha], strings[1][rows.beta_strings][beta])

    return np.ascontiguousarray(np.concatenate(held, axis=1))


def row_keys_device(strings, rows, extra=0):
    """Return the keys of ``row_keys`` as a device array, gathered on the GPU from the determinant ids.

    Only the small string tables and the 8-byte ids cross from the host. ``extra`` zero rows follow the keys.
    """
    import cupy  # noqa: PLC0415

    held = (cupy.asarray(strings[0][rows.alpha_strings]), cupy.asarray(strings[1][rows.beta_strings]))
    dets = cupy.asarray(rows.dets)
    words = held[0].shape[1]
    keys = cupy.zeros((dets.size + extra, 2 * words), dtype=cupy.uint64)
    keys[: dets.size, :words] = held[0][(dets >> ID_BITS).astype(cupy.int32)]
    keys[: dets.size, words:] = held[1][(dets & ID_MASK).astype(cupy.int32)]

    return keys


def _pack(alpha, beta):
    return (np.asarray(alpha).astype(np.uint64) << ID_BITS) | np.asarray(beta).astype(np.uint64)


def _unpack(dets):
    return (dets >> ID_BITS).astype(np.int32), (dets & ID_MASK).astype(np.int32)


def _move(comm, dets, ranks):
    """Send each determinant to its rank and return the received ones, sorted and unique."""
    order = _peer_order(ranks, comm.Get_size())
    counts = np.bincount(ranks, minlength=comm.Get_size())
    received = exchange_rows(comm, dets[order][:, None], counts)[0].ravel()

    return sort_unique_1d(received)


def _all_counts(comm, ids, num_strings):
    """Return the determinants of each string over all ranks."""
    counts = np.bincount(ids, minlength=num_strings).astype(np.int64)
    comm.Allreduce(mpi_namespace(comm).IN_PLACE, counts)

    return counts


def _problem_message(problems, strings, size, counts):
    """Return the text of every line-rule violation of both spins and the rank count that works, or None.

    The row bound for "no rank count works" is a necessary condition for that, not a proof that the suggested count fits.
    """
    if not problems:
        return None
    parts = []
    for spin in (0, 1):
        name = "alpha" if spin == 0 else "beta"
        mine = [problem[1:] for problem in problems if problem[0] == spin]
        hubs = [problem for problem in mine if problem[0] == "hub"]
        for _, index, value, limit in hubs[:2]:
            parts.append(
                f"the {name} string {strings[spin][index].tolist()} has {value} determinants, "
                f"more than {limit:.0f} allowed for {size} ranks"
            )
        if len(hubs) > 2:
            parts.append(f"{len(hubs) - 2} more {name} strings are too large")
        short = any(problem[0] == "few_strings" for problem in mine)
        for kind, index, value, limit in mine:
            if kind == "empty_rank" and not short:
                parts.append(f"rank {index} owns no {name} determinant for {size} ranks")
            elif kind == "few_strings":
                parts.append(f"{value} {name} strings are too few for {size} ranks; at least {limit} are needed")
    workable = min(size - 1, max_ranks(counts[0], counts[1]))
    if workable * MAX_ROWS < int(counts[0].sum()):
        return "; ".join(parts) + f"; no rank count up to {size} works for this list"

    return (
        "; ".join(parts)
        + f"; the largest rank count up to {size} that works for this list is {workable}; run with at most {workable} ranks"
    )


def place(comm, keys, num_orbitals, hold_all_betas=False, blocks=1, block_rows=None):
    """Collectively place the determinants in both layouts and plan the transposes between them.

    Args:
        comm: The communicator.
        keys: The ``(n, 2W)`` keys of this rank; any distribution, duplicates allowed.
        num_orbitals: The number of orbitals of one spin.
        hold_all_betas: If True, the alpha-line layout holds every beta string, numbered by its global rank.
        blocks: The number of blocks of the beta-line layout, each of whole beta lines.
        block_rows: If given, the fewest blocks such that no rank has a block of more than this many rows;
            it replaces ``blocks``.

    Returns:
        The ``Placement`` of this rank.

    Raises:
        ValueError: At more than one rank, a string has more than ``HUB_FACTOR`` times the mean determinants of a rank
            or a spin has fewer strings than ranks; or a rank would hold 2^31 rows or more.
    """
    size = comm.Get_size()
    keys = check_keys(comm, keys, num_orbitals)
    host = host_module(keys.shape[1] // 2)
    strings = [union_strings(comm, host.unique_strings(keys, spin)) for spin in (0, 1)]
    ids = [host.string_ids(strings[spin], keys, spin).astype(np.int32, copy=False) for spin in (0, 1)]
    del keys

    # The first pass cuts the alpha lines on counts that duplicates inflate, to remove the duplicates.
    approximate = _all_counts(comm, ids[0], len(strings[0]))
    first_owner = line_owners(strings[0], approximate, size, num_orbitals)[0]
    packed = _pack(ids[0], ids[1])
    del ids
    packed = _move(comm, packed, first_owner[_unpack(packed)[0]])
    alpha_ids, beta_ids = _unpack(packed)
    counts = [
        _all_counts(comm, alpha_ids, len(strings[0])),
        _all_counts(comm, beta_ids, len(strings[1])),
    ]
    del alpha_ids, beta_ids
    num_rows = int(counts[0].sum())

    owners, problems = [], []
    for spin in (0, 1):
        found, reasons = line_owners(strings[spin], counts[spin], size, num_orbitals)
        owners.append(found)
        problems.extend((spin, *reason) for reason in reasons)
    raise_on_every_rank(comm, _problem_message(problems, strings, size, counts), ValueError, "line placement")

    dets_alpha_line = _move(comm, packed, owners[0][_unpack(packed)[0]])
    dets_beta_line = _move(comm, packed, owners[1][_unpack(packed)[1]])
    del packed
    error = None
    most_rows = max(dets_alpha_line.size, dets_beta_line.size)
    if most_rows > MAX_ROWS:
        error = f"the rank holds {most_rows} rows; use more ranks"
    raise_on_every_rank(comm, error, ValueError, "line placement")

    alpha_in_alpha_line, beta_in_alpha_line = _unpack(dets_alpha_line)
    alpha_in_beta_line, beta_in_beta_line = _unpack(dets_beta_line)
    del dets_alpha_line, dets_beta_line
    ranks = [count_ranks(c) for c in counts]
    rows_alpha_line = run_on_every_rank(
        comm,
        "local rows",
        lambda: local_rows(
            alpha_in_alpha_line,
            beta_in_alpha_line,
            (None, ranks[1]),
            (False, hold_all_betas),
        ),
    )
    rows_beta_line = run_on_every_rank(
        comm,
        "local rows",
        lambda: local_rows(alpha_in_beta_line, beta_in_beta_line, (ranks[0], None)),
    )
    if block_rows is not None:
        counts_rows = np.array(
            [-(-alpha_in_beta_line.size // int(block_rows))], dtype=np.int64
        )
        comm.Allreduce(mpi_namespace(comm).IN_PLACE, counts_rows, op=mpi_namespace(comm).MAX)
        blocks = max(int(counts_rows[0]), 1)
    if blocks == 1:
        block_of_beta, blocks_beta_line, plan_rows = (
            None,
            (rows_beta_line,),
            rows_beta_line.row,
        )
    else:
        block_of_beta = np.full(len(strings[1]), -1, dtype=np.int32)
        held = np.unique(beta_in_beta_line)
        block_of_beta[held] = block_cut(counts[1][held], blocks)
        comm.Allreduce(mpi_namespace(comm).IN_PLACE, block_of_beta, op=mpi_namespace(comm).MAX)
        in_block = block_of_beta[beta_in_beta_line]
        blocks_beta_line = tuple(
            run_on_every_rank(
                comm,
                "local rows",
                lambda block=block: local_rows(
                    alpha_in_beta_line[in_block == block], beta_in_beta_line[in_block == block], (ranks[0], None)
                )
                if np.any(in_block == block)
                else None,
            )
            for block in range(blocks)
        )
        plan_rows = [None if rows is None else rows.row for rows in blocks_beta_line]
    plan = transpose_plan(
        alpha_in_alpha_line,
        beta_in_alpha_line,
        rows_alpha_line.row,
        alpha_in_beta_line,
        beta_in_beta_line,
        plan_rows,
        owners[0],
        owners[1],
        size,
        block_of_beta,
        blocks,
    )

    return Placement(
        strings=tuple(strings),
        counts=tuple(counts),
        owners=tuple(owners),
        rows_alpha_line=rows_alpha_line,
        rows_beta_line=rows_beta_line,
        blocks_beta_line=blocks_beta_line,
        plan=plan,
        num_rows=num_rows,
    )


def _check_build_bytes(held, num_orbitals, kinds, classes, build_bytes):
    """Raise ValueError if one parent of a table has more strings than the build budget
    holds."""
    from .clique_class import CliqueClass  # noqa: PLC0415

    selected = None if classes is None else {int(cls) for cls in classes}
    pairs = (
        (CliqueClass.ALPHA_SINGLE, CliqueClass.ALPHA_DOUBLE),
        (CliqueClass.BETA_SINGLE, CliqueClass.BETA_DOUBLE),
    )
    for side, doubles in enumerate(pairs):
        wanted = [
            num
            for num, cls in enumerate(doubles, 1)
            if selected is None or int(cls) in selected
        ]
        if not wanted or held[side].shape[0] == 0:
            continue

        num_electrons = sum(int(word).bit_count() for word in held[side][0])
        smallest = smallest_build_bytes(
            held[side].shape[1], num_electrons, num_orbitals, kinds[side], max(wanted)
        )
        if build_bytes < smallest:
            raise ValueError(
                f"host_build_bytes {build_bytes} is below the smallest workable "
                f"budget, {smallest} bytes, which holds all strings of one "
                f"{('alpha', 'beta')[side]} parent"
            )


def local_index(
    strings,
    rows,
    num_orbitals,
    alpha_kind=None,
    beta_kind=None,
    classes=None,
    build_bytes=0,
):
    """Build the ``BitmapIndex`` of one rank's determinants from their ``LocalRows``, without a communicator.

    Args:
        strings: The alpha and the beta strings of all determinants, as ``(n, W)`` uint64 arrays by global id.
        rows: The ``LocalRows`` of the rank.
        num_orbitals: The number of orbitals of one spin.
        alpha_kind, beta_kind: The parent kinds; None selects the default kind.
        classes: The same-spin ``CliqueClass`` values whose parent tables to build; None
            builds all four.
        build_bytes: The memory of the working entries of one parent range; 0 builds
            each table in one range. A value below the smallest workable budget is
            refused.

    Returns:
        The index, and the alpha and the beta strings the rank holds, as ``(m, W)`` arrays by local id.
        The rows of the index are the rows of ``rows``.
    """
    held = [strings[0][rows.alpha_strings], strings[1][rows.beta_strings]]
    host = host_module(held[0].shape[1])
    if build_bytes > 0:
        _check_build_bytes(
            held, num_orbitals, (alpha_kind, beta_kind), classes, build_bytes
        )
    counts = (rows.alpha_counts, rows.beta_counts)
    alpha_ids, beta_ids = _unpack(rows.dets)
    num_bits = []
    for ids, other in ((alpha_ids, beta_ids), (beta_ids, alpha_ids)):
        bits = np.zeros(counts[len(num_bits)].size, dtype=np.int64)
        np.maximum.at(bits, ids, other + 1)
        num_bits.append(bits)

    index = host.BitmapIndex(
        (held[0], counts[0], num_bits[0]),
        (held[1], counts[1], num_bits[1]),
        num_orbitals,
        alpha_kind,
        beta_kind,
        classes=classes,
        build_bytes=build_bytes,
    )
    for first, last in _pieces(0, rows.dets.size, PIECE_DETS):
        index.add_dets(rows.dets[first:last])
    index.finish()

    return index, held
