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


from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fulqrum.gpu.distributed.local_comm import LocalComm
from fulqrum.gpu.distributed.rank_agreement import raise_on_every_rank

WORD_BITS = 64
MPI_CHUNK = 1 << 28
SAMPLE_FLOOR = 128
EXCHANGE_TAG = 7301


@dataclass(frozen=True)
class KeyBlock:
    keys: np.ndarray
    row_start: int
    num_rows: int
    block_starts: np.ndarray
    num_orbitals: int

    @property
    def n_local(self):

        return int(self.keys.shape[0])

    def owner_of(self, rows):

        return (
            np.searchsorted(
                self.block_starts, np.asarray(rows, dtype=np.int64), side="right"
            ).astype(np.int64)
            - 1
        )


def exchange_rows(comm, send, send_counts):

    size, rank = comm.Get_size(), comm.Get_rank()
    send = np.ascontiguousarray(send)
    counts = np.asarray(send_counts, dtype=np.int64)
    error = None
    if send.ndim != 2:
        error = f"the send array must be 2-D, got shape {send.shape}"
    elif (
        counts.shape != (size,)
        or np.any(counts < 0)
        or int(counts.sum()) != send.shape[0]
    ):
        error = f"send counts {counts.tolist()} do not match {size} ranks and {send.shape[0]} rows"
    raise_on_every_rank(comm, error, what="row exchange")
    matrix = np.array(comm.allgather([int(c) for c in counts]), dtype=np.int64).reshape(
        size, size
    )
    recv_counts = matrix[:, rank].copy()
    send_starts = np.concatenate(([0], np.cumsum(counts)))
    recv_starts = np.concatenate(([0], np.cumsum(recv_counts)))
    recv = np.empty((int(recv_starts[-1]), send.shape[1]), dtype=send.dtype)
    recv[recv_starts[rank] : recv_starts[rank + 1]] = send[
        send_starts[rank] : send_starts[rank + 1]
    ]
    peers = [(rank + step) % size for step in range(1, size)]
    if isinstance(comm, LocalComm):
        for peer in peers:
            comm.post(peer, send[send_starts[peer] : send_starts[peer + 1]].copy())
        for peer in peers:
            recv[recv_starts[peer] : recv_starts[peer + 1]] = comm.take(peer)
    else:
        _exchange_mpi(comm, send, send_starts, recv, recv_starts, peers)
    return recv, recv_counts


def _exchange_mpi(comm, send, send_starts, recv, recv_starts, peers):

    from mpi4py import MPI  # noqa: PLC0415
    from mpi4py.util.dtlib import from_numpy_dtype  # noqa: PLC0415

    datatype = from_numpy_dtype(send.dtype)
    width = max(1, send.shape[1])
    piece_rows = max(1, MPI_CHUNK // width)
    send_flat = send.reshape(-1)
    recv_flat = recv.reshape(-1)
    requests = []
    for peer in peers:
        for start, stop in _pieces(
            recv_starts[peer], recv_starts[peer + 1], piece_rows
        ):
            requests.append(
                comm.Irecv(
                    [recv_flat[start * width : stop * width], datatype],
                    source=peer,
                    tag=EXCHANGE_TAG,
                )
            )
    for peer in peers:
        for start, stop in _pieces(
            send_starts[peer], send_starts[peer + 1], piece_rows
        ):
            requests.append(
                comm.Isend(
                    [send_flat[start * width : stop * width], datatype],
                    dest=peer,
                    tag=EXCHANGE_TAG,
                )
            )
    MPI.Request.Waitall(requests)


def _pieces(start, stop, piece_rows):

    for first in range(int(start), int(stop), piece_rows):
        yield first, min(first + piece_rows, int(stop))


def sort_columns(keys):

    return keys[:, ::-1].T


def sort_unique(keys):

    if keys.shape[0] == 0:
        return np.ascontiguousarray(keys)
    columns = sort_columns(keys)
    order = np.lexsort(columns[::-1])
    ordered = keys[order]
    keep = np.ones(ordered.shape[0], dtype=bool)
    keep[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    return np.ascontiguousarray(ordered[keep])


def lower_bound(columns, value):

    low, high = 0, columns.shape[1]
    for column, target in zip(columns, value):
        part = column[low:high]
        first = low + int(np.searchsorted(part, target, side="left"))
        last = low + int(np.searchsorted(part, target, side="right"))
        if first == last:
            return first
        low, high = first, last
    return low


def _check_local(keys, num_orbitals):

    num_words = keys.shape[1] // 2
    if keys.shape[1] < 2 or keys.shape[1] % 2:
        return (
            f"keys must have an even, positive number of words per row, got {keys.shape[1]}",
            None,
        )
    if not 1 <= num_orbitals <= WORD_BITS * num_words:
        return (
            f"{num_orbitals} orbitals do not fit {num_words} word(s) per sector",
            None,
        )
    if keys.shape[0] == 0:
        return None, None
    word_index = np.arange(num_words)
    free_bits = np.clip(num_orbitals - WORD_BITS * word_index, 0, WORD_BITS)
    masks = np.array(
        [
            ~np.uint64(0) if bits == WORD_BITS else np.uint64((1 << int(bits)) - 1)
            for bits in free_bits
        ],
        dtype=np.uint64,
    )
    masks = np.concatenate((masks, masks))
    outside = np.any(keys & ~masks, axis=1)
    if outside.any():
        return (
            f"row {int(np.argmax(outside))} has a bit at or above orbital {num_orbitals}",
            None,
        )
    counts = np.bitwise_count(keys).astype(np.int64)
    alpha = counts[:, :num_words].sum(axis=1)
    beta = counts[:, num_words:].sum(axis=1)
    bad = (alpha != alpha[0]) | (beta != beta[0])
    if bad.any():
        row = int(np.argmax(bad))
        return (
            f"row {row} has {int(alpha[row])} alpha and {int(beta[row])} beta electrons, row 0 has "
            f"{int(alpha[0])} and {int(beta[0])}"
        ), None
    return None, (int(alpha[0]), int(beta[0]))


def _check_agreement(reports, size):

    widths = {report[0] for report in reports}
    if len(widths) != 1:
        return (
            f"ranks give keys of different widths: {[report[0] for report in reports]}"
        )
    orbitals = {report[1] for report in reports}
    if len(orbitals) != 1:
        return (
            f"ranks give different orbital counts: {[report[1] for report in reports]}"
        )
    electrons = {report[2] for report in reports if report[2] is not None}
    if len(electrons) > 1:
        found = [
            f"rank {rank}: {report[2]}"
            for rank, report in enumerate(reports)
            if report[2] is not None
        ]
        return "ranks give different (alpha, beta) electron counts: " + ", ".join(found)
    if not electrons:
        return f"no rows on any of the {size} ranks"
    return None


def check_keys(comm, keys, num_orbitals):
    """Return the keys of this rank as contiguous uint64, after a check on every rank."""
    keys = np.asarray(keys)
    error = None
    if keys.ndim != 2:
        error = f"keys must have shape (n, 2W), got shape {keys.shape}"
    elif keys.shape[0] and not np.issubdtype(keys.dtype, np.integer):
        error = f"keys must be integers, got dtype {keys.dtype}"
    raise_on_every_rank(comm, error, what="key distribution")
    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    error, electrons = _check_local(keys, int(num_orbitals))
    raise_on_every_rank(comm, error, what="key distribution")
    reports = comm.allgather((int(keys.shape[1]), int(num_orbitals), electrons))
    error = _check_agreement(reports, comm.Get_size())
    if error is not None:
        raise ValueError(f"key distribution failed: {error}")
    return keys


def distribute_keys(comm, keys, num_orbitals):

    size = comm.Get_size()
    local = sort_unique(check_keys(comm, keys, num_orbitals))
    splitters = _splitters(comm, local)
    columns = np.ascontiguousarray(sort_columns(local))
    bounds = [lower_bound(columns, splitter) for splitter in splitters]
    send_counts = np.diff(np.concatenate(([0], bounds, [local.shape[0]]))).astype(
        np.int64
    )
    received, _ = exchange_rows(comm, local, send_counts)
    local = sort_unique(received)
    counts = np.array(comm.allgather(int(local.shape[0])), dtype=np.int64)
    total = int(counts.sum())
    if total < size:
        raise ValueError(
            f"key distribution failed: {total} unique rows cannot fill {size} ranks; "
            "use fewer ranks"
        )
    starts = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    current = KeyBlock(
        keys=local,
        row_start=int(starts[comm.Get_rank()]),
        num_rows=total,
        block_starts=starts,
        num_orbitals=int(num_orbitals),
    )
    return redistribute(comm, current, row_cuts(total, size))


def row_cuts(num_rows, size):

    return np.array([num_rows * r // size for r in range(size + 1)], dtype=np.int64)


def redistribute(comm, block, block_starts):

    size, rank = comm.Get_size(), comm.Get_rank()
    targets = np.asarray(block_starts, dtype=np.int64)
    error = None
    if (
        targets.shape != (size + 1,)
        or targets[0] != 0
        or targets[-1] != block.num_rows
        or np.any(np.diff(targets) < 1)
    ):
        error = (
            f"block starts {targets.tolist()} are not a cut of {block.num_rows} rows over {size} ranks "
            "with at least one row per rank"
        )
    raise_on_every_rank(comm, error, what="row redistribution")
    if len({tuple(t) for t in comm.allgather(targets.tolist())}) != 1:
        raise ValueError("row redistribution failed: ranks give different block starts")
    first = block.row_start
    last = first + block.n_local
    overlap = np.clip(
        np.minimum(targets[1:], last) - np.maximum(targets[:-1], first), 0, None
    ).astype(np.int64)
    keys, _ = exchange_rows(comm, block.keys, overlap)
    return KeyBlock(
        keys=keys,
        row_start=int(targets[rank]),
        num_rows=block.num_rows,
        block_starts=targets,
        num_orbitals=block.num_orbitals,
    )


def _splitters(comm, local):

    size = comm.Get_size()
    count = min(local.shape[0], max(2 * size, SAMPLE_FLOOR))
    positions = (np.arange(count, dtype=np.int64) * local.shape[0]) // max(count, 1)
    samples = comm.allgather(local[positions])
    merged = sort_unique(np.concatenate(samples))
    picks = (np.arange(1, size, dtype=np.int64) * merged.shape[0]) // size
    return [tuple(row) for row in sort_columns(merged[picks]).T]
