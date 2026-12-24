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


"""Distributed determinant sorting, deduplication, and bitmap-index construction."""

import numpy as np

from ..common.wide import sort_unique_1d
from ..distributed.local_comm import mpi_namespace
from ..distributed.rank_agreement import raise_on_every_rank, run_on_every_rank
from .distribute import KeyBlock, _pieces, check_keys, exchange_rows
from .host_words import host_module
from .tile_dispatch import union_strings

PIECE_DETS = 1 << 26
ID_MASK = np.uint64(0xFFFFFFFF)
ID_BITS = np.uint64(32)


def _pack(alpha, beta):
    """Pack ``(alpha_id, beta_id)`` pairs into uint64: alpha in upper 32 bits, beta in lower 32."""
    return alpha.astype(np.uint64) << ID_BITS | beta.astype(np.uint64)


def _unpack(dets):
    return (dets >> ID_BITS).view(np.int64), (dets & ID_MASK).view(np.int64)


def _send(comm, dets, ranks):
    """Send each determinant to its rank, and return the received ones sorted and unique.

    ``dets`` must be sorted and unique, and ``ranks`` ascending.
    """
    if comm.Get_size() == 1:
        return dets
    counts = np.bincount(ranks, minlength=comm.Get_size())
    return sort_unique_1d(exchange_rows(comm, dets[:, None], counts)[0].ravel())


def distribute_dets(comm, keys, num_orbitals, alpha_kind=None, beta_kind=None):
    """Deduplicate, sort, and distribute keys across ranks, then build the shared ``BitmapIndex``.

    Strings are numbered by decreasing determinant count; rows are ordered by ``(alpha_id, beta_id)``
    and split evenly across ranks (last rank may hold fewer).

    Returns:
        ``(index, block, [alpha_strings, beta_strings])`` with strings as uint64 ``(n, W)`` in id order.
    """
    mpi = mpi_namespace(comm)
    size, rank = comm.Get_size(), comm.Get_rank()
    keys = check_keys(comm, keys, num_orbitals)
    host = host_module(keys.shape[1] // 2)
    strings = [union_strings(comm, host.unique_strings(keys, spin)) for spin in (0, 1)]
    dets = sort_unique_1d(
        _pack(*(host.string_ids(strings[spin], keys, spin) for spin in (0, 1)))
    )
    del keys

    def count(ids, spin):
        counts = np.bincount(ids, minlength=len(strings[spin])).astype(np.int64)
        comm.Allreduce(mpi.IN_PLACE, counts)
        return counts

    # With each alpha string on one rank, that rank finds all its duplicates.
    alpha = _unpack(dets)[0]
    counts = count(alpha, 0)
    owner = (np.cumsum(counts) - counts) * size // counts.sum()
    dets = _send(comm, dets, owner[alpha])

    ids = list(_unpack(dets))
    num_dets = []
    for spin in (0, 1):
        counts = count(ids[spin], spin)
        order = np.argsort(-counts, kind="stable")
        new_id = np.empty(order.size, dtype=np.int64)
        new_id[order] = np.arange(order.size)
        ids[spin] = new_id[ids[spin]]
        strings[spin] = strings[spin][order]
        num_dets.append(counts[order])
    dets = np.sort(_pack(*ids))

    num_rows = int(num_dets[0].sum())
    stride = -(-num_rows // size)
    if (size - 1) * stride >= num_rows:
        raise ValueError(
            f"{num_rows} determinants cannot fill {size} ranks; use fewer ranks"
        )
    alpha = _unpack(dets)[0]
    local = np.bincount(alpha, minlength=len(strings[0]))
    before = np.cumsum(num_dets[0]) - num_dets[0] - (np.cumsum(local) - local)
    rows = before[alpha] + np.arange(dets.size)
    dets = _send(comm, dets, rows // stride)
    del alpha, rows

    ids = _unpack(dets)
    num_bits = []
    for spin in (0, 1):
        bits = np.zeros(len(strings[spin]), dtype=np.int64)
        np.maximum.at(bits, ids[spin], ids[1 - spin] + 1)
        comm.Allreduce(mpi.IN_PLACE, bits, op=mpi.MAX)
        num_bits.append(bits)

    spins = [(strings[spin], num_dets[spin], num_bits[spin]) for spin in (0, 1)]
    index = run_on_every_rank(
        comm,
        "bitmap index",
        lambda: host.BitmapIndex(*spins, num_orbitals, alpha_kind, beta_kind),
    )
    counts = comm.allgather(dets.size)
    received = np.empty(min(PIECE_DETS, max(counts)), dtype=np.uint64)
    for root, count_dets in enumerate(counts):
        for first, last in _pieces(0, count_dets, PIECE_DETS):
            piece = dets[first:last] if rank == root else received[: last - first]
            if size > 1:
                comm.Bcast(piece, root=root)
            index.add_dets(piece)
    run_on_every_rank(comm, "bitmap index", index.finish)

    words = strings[0].shape[1]
    keys = np.empty((dets.size, 2 * words), dtype=np.uint64)
    for spin in (0, 1):
        keys[:, spin * words : (spin + 1) * words] = strings[spin][ids[spin]]
    block = KeyBlock(
        keys=keys,
        row_start=rank * stride,
        num_rows=num_rows,
        block_starts=np.minimum(np.arange(size + 1) * stride, num_rows),
        num_orbitals=int(num_orbitals),
    )
    error = (
        None
        if block.n_local == block.block_starts[rank + 1] - block.row_start
        else f"the rank holds {block.n_local} rows"
    )
    raise_on_every_rank(comm, error, RuntimeError, "bitmap index rows")
    return index, block, strings
