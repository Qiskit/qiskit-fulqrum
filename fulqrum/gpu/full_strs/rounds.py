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

"""Global rounds that move the x lines of the chunks between ranks.

Every rank has the same number of rounds. Round ``t`` reads piece ``j`` of chunk ``c`` on each rank (an empty
piece if the rank has fewer chunks), and returns the y partials of round ``t - 1``. A closing round returns the
y partials of the last round. A line travels as a ``(start, length)`` range of ``x_alpha_line`` on the owner; the
determinants of a line are in the same order on the owner and on the receiver.
"""

from dataclasses import dataclass

import numpy as np

from ..distributed.local_comm import mpi_namespace
from .distribute import exchange_rows


@dataclass(frozen=True)
class Round:
    """One round of one rank.

    Attributes:
        chunk: The chunk whose x lines arrive in this round.
        recv_peers, recv_counts, recv_offsets: The ranks that send to this rank, the determinants each sends,
            and where the first one goes in the x buffer of the chunk.
        send_peers, send_counts: The ranks this rank sends to, and the determinants of each.
        send_starts, send_lengths: For each peer, the ``(start, length)`` ranges of ``x_alpha_line`` to send.
        last_piece: True if this round completes the x buffer of its chunk.
    """

    chunk: int
    recv_peers: np.ndarray
    recv_counts: np.ndarray
    recv_offsets: np.ndarray
    send_peers: np.ndarray
    send_counts: np.ndarray
    send_starts: tuple
    send_lengths: tuple
    last_piece: bool


@dataclass(frozen=True)
class Schedule:
    """The rounds of one rank.

    Attributes:
        rounds: The rounds that read x, in order. The y partials of ``rounds[t]`` go back in round ``t + 1``,
            and those of the last round in a closing round.
        num_chunks: The chunks of every rank: the maximum over the ranks.
        pieces: The pieces of each chunk.
        remote_dets: The determinants of the remote lines of each chunk of this rank.
        chunk_dets: The determinants of the x buffer of each chunk: the remote lines, then the own lines.
        own_starts, own_lengths: For each chunk, the ``(start, length)`` ranges of ``x_alpha_line`` of its own lines.
        own_chunks: The chunks of this rank; the later chunks of the schedule are empty.
    """

    rounds: tuple
    num_chunks: int
    pieces: np.ndarray
    remote_dets: np.ndarray
    chunk_dets: np.ndarray
    own_starts: tuple
    own_lengths: tuple
    own_chunks: int = 0

    @property
    def num_rounds(self):
        return len(self.rounds)


def split_pieces(dets, pieces):
    """Return the piece (0 to ``pieces - 1``) of each line: runs of lines of about equal determinants."""
    dets = np.asarray(dets, dtype=np.int64)
    if pieces <= 1 or dets.size == 0:
        return np.zeros(dets.size, dtype=np.int64)
    total = int(dets.sum())
    middle = 2 * (np.cumsum(dets) - dets) + dets

    return np.minimum(middle * pieces // (2 * total), pieces - 1)


def build_schedule(comm, plan, line_start, line_length, send_budget=None, record_bytes=8, copy_own=True):
    """Return the ``Schedule`` of this rank. Every rank must call this together.

    Args:
        comm: The communicator.
        plan: The ``ChunkPlan`` of this rank.
        line_start, line_length: The first row and the determinants of each alpha string in ``x_alpha_line`` of its
            owner, indexed by string id; only the strings this rank owns are read.
        send_budget: The most bytes a rank sends in one round; a chunk whose round would send more is
            split into pieces on every rank alike. ``None`` does not split.
        record_bytes: The bytes of one determinant on the wire.
        copy_own: If False, the chunk buffers hold no copy of the own lines.
    """
    size = comm.Get_size()
    ops = mpi_namespace(comm)
    num_chunks = int(comm.allreduce(plan.num_chunks, op=ops.MAX))

    chunk_of_line = np.repeat(np.arange(plan.num_chunks), np.diff(plan.line_first))
    order = np.lexsort((plan.lines, chunk_of_line, plan.line_owner))
    rows = np.column_stack((chunk_of_line[order], plan.lines[order])).astype(np.int64)
    counts = np.bincount(plan.line_owner, minlength=size)
    asked, asked_counts = exchange_rows(comm, rows, counts)
    asked_first = np.concatenate(([0], np.cumsum(asked_counts)))

    sent = np.zeros(num_chunks, dtype=np.int64)
    for peer in range(size):
        part = asked[asked_first[peer] : asked_first[peer + 1]]
        if len(part):
            np.add.at(sent, part[:, 0], line_length[part[:, 1]] * record_bytes)
    comm.Allreduce(ops.IN_PLACE, sent, op=ops.MAX)
    pieces = np.ones(num_chunks, dtype=np.int64)
    if send_budget is not None:
        pieces = np.maximum(1, -(-sent // int(send_budget)))

    remote_dets = np.zeros(num_chunks, dtype=np.int64)
    chunk_dets = np.zeros(num_chunks, dtype=np.int64)
    own_starts, own_lengths = [], []
    for chunk in range(num_chunks):
        own = plan.chunk_own_lines(chunk) if copy_own and chunk < plan.num_chunks else np.zeros(0, dtype=np.int64)
        own_starts.append(line_start[own].astype(np.int64))
        own_lengths.append(line_length[own].astype(np.int64))
        if chunk < plan.num_chunks:
            remote_dets[chunk] = plan.chunk_lines(chunk)[2].sum()
        chunk_dets[chunk] = remote_dets[chunk] + int(line_length[own].sum())
    rounds = []
    for chunk in range(num_chunks):
        recv = _receive_pieces(plan, chunk, int(pieces[chunk]))
        sends = _send_pieces(asked, asked_first, chunk, int(pieces[chunk]), line_start, line_length)
        for piece in range(int(pieces[chunk])):
            r_peers, r_counts, r_offsets = recv[piece]
            s_peers, s_counts, s_starts, s_lengths = sends[piece]
            rounds.append(
                Round(
                    chunk,
                    r_peers,
                    r_counts,
                    r_offsets,
                    s_peers,
                    s_counts,
                    s_starts,
                    s_lengths,
                    piece == int(pieces[chunk]) - 1,
                )
            )

    return Schedule(
        tuple(rounds),
        num_chunks,
        pieces,
        remote_dets,
        chunk_dets,
        tuple(own_starts),
        tuple(own_lengths),
        plan.num_chunks,
    )


def _receive_pieces(plan, chunk, pieces):
    """Return, for each piece of a chunk, the peers, determinant counts and buffer offsets of what arrives."""
    empty = (np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.int64))
    if chunk >= plan.num_chunks:
        return [empty] * pieces
    lines, owners, dets = plan.chunk_lines(chunk)
    offset = np.cumsum(dets) - dets
    result = [([], [], []) for _ in range(pieces)]
    for peer in np.unique(owners):
        mine = np.flatnonzero(owners == peer)
        which = split_pieces(dets[mine], pieces)
        for piece in range(pieces):
            part = mine[which == piece]
            if part.size:
                result[piece][0].append(int(peer))
                result[piece][1].append(int(dets[part].sum()))
                result[piece][2].append(int(offset[part[0]]))

    return [
        (np.array(p, dtype=np.int32), np.array(c, dtype=np.int64), np.array(o, dtype=np.int64))
        for p, c, o in result
    ]


def _send_pieces(asked, asked_first, chunk, pieces, line_start, line_length):
    """Return, for each piece of a chunk, the peers, counts and row ranges of what this rank sends."""
    result = [([], [], [], []) for _ in range(pieces)]
    for peer in range(len(asked_first) - 1):
        part = asked[asked_first[peer] : asked_first[peer + 1]]
        lines = part[part[:, 0] == chunk, 1]
        if not lines.size:
            continue
        dets = line_length[lines]
        which = split_pieces(dets, pieces)
        for piece in range(pieces):
            chosen = lines[which == piece]
            if chosen.size:
                result[piece][0].append(peer)
                result[piece][1].append(int(line_length[chosen].sum()))
                result[piece][2].append(line_start[chosen].astype(np.int64))
                result[piece][3].append(line_length[chosen].astype(np.int64))

    return [
        (np.array(p, dtype=np.int32), np.array(c, dtype=np.int64), tuple(s), tuple(n))
        for p, c, s, n in result
    ]
