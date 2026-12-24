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

"""Multi-round peer transposes between the alpha-line and beta-line layouts."""

import cupy
import cupyx
import numpy as np

from ..distributed import _collective
from .staging import pool_options, staging_cap
from .workspace import Workspace, upload

ROUND_BYTES = 64 << 20

_copy_kernel = cupy.ElementwiseKernel(
    "raw float64 source, int32 source_index, int32 target_index",
    "raw float64 target",
    "target[target_index] = source[source_index]",
    "transpose_copy",
)

_add_kernel = cupy.ElementwiseKernel(
    "raw float64 source, int32 source_index, int32 target_index",
    "raw float64 target",
    "target[target_index] += source[source_index]",
    "transpose_add",
)


_add_through_kernel = cupy.ElementwiseKernel(
    "float64 value, int32 target_index",
    "raw float64 target",
    "target[target_index] += value",
    "transpose_add_through",
)


def _compose(plan, num_alpha_line):
    """Return ``(perm, first)`` of one rank: block ``j`` has ``x_beta_line[r] = x_alpha_line[perm[first[j] + r]]``;
    raise ``ValueError`` if a block is not a bijection."""
    if not np.array_equal(plan.send_counts, plan.recv_counts):
        raise ValueError("the send and receive counts of one rank differ")
    first = np.zeros(plan.num_blocks + 1, dtype=np.int64)
    first[1:] = np.cumsum(plan.send_counts[:, 0])
    perm = np.empty(int(first[-1]), dtype=np.int32)
    seen = np.zeros(num_alpha_line, dtype=bool)
    for block in range(plan.num_blocks):
        lo, hi = int(first[block]), int(first[block + 1])
        pack, unpack = np.asarray(plan.pack[lo:hi]), np.asarray(plan.unpack[lo:hi])
        _check_distinct(pack, num_alpha_line, seen)
        if hi > lo and (unpack.min() < 0 or unpack.max() >= hi - lo or np.count_nonzero(np.bincount(unpack, minlength=hi - lo) - 1)):
            raise ValueError("a transpose block does not move each of its rows once")
        perm[lo:hi][unpack] = pack

    return perm, first


def _check_distinct(index, size, seen):
    """Raise ``ValueError`` unless ``index`` names each element of a vector of ``size`` at most once; ``seen`` is scratch."""
    if index.size and (index.min() < 0 or index.max() >= size):
        raise ValueError("a transpose index is outside its vector")
    seen[index] = True
    distinct = int(np.count_nonzero(seen)) == index.size
    seen[index] = False
    if not distinct:
        raise ValueError("a transpose block names one element twice")


def _round_offsets(size, rounds):
    """Split the peer offsets 1 to size - 1 into ``rounds`` peer_sets of consecutive offsets."""
    offsets = np.arange(1, size)
    return [peer_set for peer_set in np.array_split(offsets, min(rounds, max(size - 1, 1))) if peer_set.size]


def _volumes(counts, rank, size, peer_sets):
    return [
        int(sum(counts[(rank + d) % size] for d in peer_set)) for peer_set in peer_sets
    ]


def _recv_volumes(counts, rank, size, peer_sets):
    return [
        int(sum(counts[(rank - d) % size] for d in peer_set)) for peer_set in peer_sets
    ]


def choose_rounds(plan, rank, size, round_bytes):
    """Return the fewest rounds in which no round of this rank sends or receives more than ``round_bytes``."""
    cap = max(round_bytes // 8, 1)
    for rounds in range(1, max(size - 1, 1) + 1):
        peer_sets = _round_offsets(size, rounds)
        worst = 0
        for counts in (plan.send_counts, plan.recv_counts):
            for row in counts:
                worst = max(worst, max(_volumes(row, rank, size, peer_sets), default=0))
                worst = max(worst, max(_recv_volumes(row, rank, size, peer_sets), default=0))
        if worst <= cap:
            return rounds

    return max(size - 1, 1)


def staging_elements(plan, rank, size, round_bytes):
    """Return the elements of the send buffer and of one receive buffer of a rank, from
    the host plan.

    The rounds are those the rank alone needs; the rounds of the job are at least as
    many, so the buffers of the job are at most these.
    """
    rounds = choose_rounds(plan, rank, size, int(round_bytes) // 3)
    peer_sets = _round_offsets(size, rounds)
    both = [row for counts in (plan.send_counts, plan.recv_counts) for row in counts]
    send = max(max(_volumes(c, rank, size, peer_sets), default=0) for c in both)
    recv = max(max(_recv_volumes(c, rank, size, peer_sets), default=0) for c in both)

    return max(send, 1), max(recv, 1)


class Transposes:
    """Moves a vector between the alpha-line layout and the beta-line layout with the ``TransposePlan`` of a rank, in
    rounds.

    Round r exchanges with the peers at the offsets of one peer_set: the rank sends to ``(rank + d) % size`` and
    receives from ``(rank - d) % size``. The elements of the rank itself are copied without a buffer. The alpha-line to
    beta-line direction packs ``x_alpha_line`` of the round into ``send``, exchanges it, and scatters the received
    elements into ``x_beta_line``. The beta-line to alpha-line direction sends ``y_beta_line`` back along the same
    chunks and adds it to ``y_alpha_line``.

    Args:
        comm: The communicator.
        plan: The ``TransposePlan``.
        stream: The stream of the exchanges. A stream that is also the compute stream serializes them.
        workspace: A ``Workspace`` that holds the buffers in its ``"vectors"`` phase, which the caller allocates before
            the first transpose; ``None`` gives the transposes their own buffers.
        round_bytes: The most bytes of the three transpose buffers together; the rounds are chosen to fit one third of it each.
    """

    def __init__(self, comm, plan, num_alpha_line, num_beta_line, stream, round_bytes=ROUND_BYTES, workspace=None):
        self.comm = comm
        self.backend = _collective.backend_for(comm)[0]
        self.stream = stream
        self.num_alpha_line, self.num_beta_line = num_alpha_line, num_beta_line
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self._perm = None
        if comm.Get_size() == 1:
            perm, self._perm_first = _compose(plan, num_alpha_line)
            self._perm = upload(perm)
            del perm
        else:
            self._check_own_parts(plan, comm.Get_rank())
            self.pack = upload(plan.pack)
            self.unpack = upload(plan.unpack)
        cupy.cuda.Device().synchronize()
        self.send_counts = np.asarray(plan.send_counts, dtype=np.int64)
        self.recv_counts = np.asarray(plan.recv_counts, dtype=np.int64)
        self.send_displs = np.asarray(plan.send_displs, dtype=np.int64)
        self.recv_displs = np.asarray(plan.recv_displs, dtype=np.int64)
        self.num_blocks = plan.num_blocks
        local = choose_rounds(plan, self.rank, self.size, int(round_bytes) // 3)
        self.rounds = max(comm.allgather(local))
        self.peer_sets = _round_offsets(self.size, self.rounds)
        both = [row for counts in (self.send_counts, self.recv_counts) for row in counts]
        send = max(max(_volumes(c, self.rank, self.size, self.peer_sets), default=0) for c in both)
        recv = max(max(_recv_volumes(c, self.rank, self.size, self.peer_sets), default=0) for c in both)
        # Staging serves both directions. The beta-line to alpha-line adds run on the compute stream, so two buffers
        # alternate.
        self._own_workspace = Workspace() if workspace is None else None
        space = self._own_workspace or workspace
        self._send = space.reserve("vectors", max(send, 1))
        self._received = [space.reserve("vectors", max(recv, 1)) for _ in range(2)]
        if self._own_workspace is not None:
            space.allocate()
        self.pool_cap = staging_cap(self.backend, 8 * (max(send, 1) + max(recv, 1)))
        self.peers_out = [q for q in range(self.size) if q != self.rank and self.send_counts[:, q].any()]
        self.peers_in = [q for q in range(self.size) if q != self.rank and self.recv_counts[:, q].any()]
        self.sent_bytes = 8 * int(self.send_counts.sum() - self.send_counts[:, self.rank].sum())
        self.received_bytes = 8 * int(self.recv_counts.sum() - self.recv_counts[:, self.rank].sum())

    def _check_own_parts(self, plan, rank):
        """Check that the own part of every block moves each element once, which the unordered copy and add need."""
        if plan.pack.dtype != np.int32 or plan.unpack.dtype != np.int32:
            raise ValueError("the transpose indices must be int32")
        seen_alpha_line = np.zeros(self.num_alpha_line, dtype=bool)
        seen_beta_line = np.zeros(self.num_beta_line, dtype=bool)
        for block in range(plan.num_blocks):
            count = int(plan.send_counts[block][rank])
            first, into = int(plan.send_displs[block][rank]), int(plan.recv_displs[block][rank])
            _check_distinct(np.asarray(plan.pack[first : first + count]), self.num_alpha_line, seen_alpha_line)
            _check_distinct(np.asarray(plan.unpack[into : into + count]), self.num_beta_line, seen_beta_line)

    @property
    def send(self):
        return self._send.array

    @property
    def received(self):
        return [region.array for region in self._received]

    def _plan_round(self, peer_set, out_counts, in_counts):
        """Return the peers, counts and staging displacements of one round, for a send and a receive side."""
        size, rank = self.size, self.rank
        out_peers = np.array([(rank + d) % size for d in peer_set], dtype=np.int32)
        in_peers = np.array([(rank - d) % size for d in peer_set], dtype=np.int32)
        out = out_counts[out_peers]
        inc = in_counts[in_peers]
        out_off = np.concatenate(([0], np.cumsum(out)[:-1])).astype(np.int64)
        in_off = np.concatenate(([0], np.cumsum(inc)[:-1])).astype(np.int64)

        return out_peers, out, out_off, in_peers, inc, in_off

    def _exchange(self, peer_set, receive, out_counts, in_counts, out_displs, index_out, source):
        """Pack the elements of one round, exchange them and return the receive layout of the round."""
        out_peers, out, out_off, in_peers, inc, in_off = self._plan_round(peer_set, out_counts, in_counts)
        for peer, count, offset in zip(out_peers, out, out_off):
            if count:
                first = out_displs[peer]
                cupy.take(source, index_out[first : first + count], out=self.send[offset : offset + count])
        self.backend.grouped_sendrecv_device(
            self.send, out, out_off, out_peers, receive, inc, in_off, in_peers, self.comm, stream=self.stream,
            **pool_options(self.pool_cap),
        )

        return in_peers, inc, in_off

    def to_beta_line(self, x_alpha_line, x_beta_line, block=0):
        """Move the elements of ``x_alpha_line`` that belong to ``block`` into ``x_beta_line`` on the exchange stream.

        Nothing is waited for: the caller orders the exchange stream after every earlier
        write of ``x_alpha_line`` and every earlier read or write of ``x_beta_line``,
        and later work waits for the exchange stream.
        """
        send_counts, recv_counts = self.send_counts[block], self.recv_counts[block]
        send_displs, recv_displs = self.send_displs[block], self.recv_displs[block]
        if self._perm is not None:
            first, count = self._perm_span(block)
            with self.stream:
                if count:
                    cupy.take(
                        x_alpha_line,
                        self._perm[first : first + count],
                        out=x_beta_line[:count],
                    )

            return
        with self.stream:
            rank = self.rank
            if send_counts[rank]:
                first, into, count = send_displs[rank], recv_displs[rank], send_counts[rank]
                _copy_kernel(
                    x_alpha_line,
                    self.pack[first : first + count],
                    self.unpack[into : into + count],
                    x_beta_line,
                )
            for peer_set in self.peer_sets:
                in_peers, inc, in_off = self._exchange(
                    peer_set, self.received[0], send_counts, recv_counts, send_displs, self.pack, x_alpha_line
                )
                for peer, count, offset in zip(in_peers, inc, in_off):
                    if count:
                        first = recv_displs[peer]
                        x_beta_line[self.unpack[first : first + count]] = self.received[0][offset : offset + count]

    def to_alpha_line(self, y_beta_line, y_alpha_line, compute, block=0):
        """Send ``y_beta_line`` of ``block`` back on the exchange stream and add it to ``y_alpha_line`` on ``compute``,
        round by round.

        The add of the own part is not atomic: it must run on ``compute``, and no other stream may write
        ``y_alpha_line`` before it has finished, because nothing joins the exchange stream back to ``compute`` after the
        last block.
        """
        send_counts, recv_counts = self.send_counts[block], self.recv_counts[block]
        send_displs, recv_displs = self.send_displs[block], self.recv_displs[block]
        if self._perm is not None:
            first, count = self._perm_span(block)
            with compute:
                if count:
                    _add_through_kernel(y_beta_line[:count], self._perm[first : first + count], y_alpha_line)

            return
        events = [None, None]
        with self.stream:
            for number, peer_set in enumerate(self.peer_sets):
                slot = number % 2
                if events[slot] is not None:
                    self.stream.wait_event(events[slot])
                in_peers, inc, in_off = self._exchange(
                    peer_set, self.received[slot], recv_counts, send_counts, recv_displs, self.unpack, y_beta_line
                )
                compute.wait_event(self.stream.record())
                with compute:
                    for peer, count, offset in zip(in_peers, inc, in_off):
                        if count:
                            first = send_displs[peer]
                            cupyx.scatter_add(
                                y_alpha_line,
                                self.pack[first : first + count],
                                self.received[slot][offset : offset + count],
                            )
                events[slot] = compute.record()
        rank = self.rank
        if recv_counts[rank]:
            first, into, count = recv_displs[rank], send_displs[rank], recv_counts[rank]
            with compute:
                _add_kernel(
                    y_beta_line,
                    self.unpack[first : first + count],
                    self.pack[into : into + count],
                    y_alpha_line,
                )

    def _perm_span(self, block):
        """Return the first position and the count of ``block`` in the composed index."""
        first = int(self._perm_first[block])

        return first, int(self._perm_first[block + 1]) - first

    def device_bytes(self):
        own = 0 if self._own_workspace is None else self._own_workspace.nbytes
        if self._perm is not None:
            return self._perm.nbytes + own

        return self.pack.nbytes + self.unpack.nbytes + own
