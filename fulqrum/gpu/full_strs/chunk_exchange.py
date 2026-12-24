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

"""Runs the rounds of a ``Schedule`` on the GPU: x chunks in, y partials out.

Each round is one grouped send and receive on one stream, with one message per peer that holds the x lines
and the y partials. The x buffer and the y partial buffer of a chunk are double buffered: the next chunk
arrives while the current one is multiplied. The y partials of chunk ``c`` go back in the round that is two
after its last x piece, and in a closing round for the last chunk, so the multiplication of ``c`` overlaps
one round of communication.
"""

import cupy
import cupyx
import numpy as np

from ..distributed import _collective
from .staging import pool_options, staging_cap
from .workspace import Workspace


def expand_ranges(starts, lengths):
    """Return the rows of ranges ``(start, length)`` as one device array."""
    total = int(lengths.sum())
    ends = cupy.cumsum(lengths)
    return cupy.arange(total, dtype=np.int64) + cupy.repeat(starts - (ends - lengths), lengths)


def _upload_ranges(starts, lengths):
    return cupy.asarray(np.asarray(starts, dtype=np.int64)), cupy.asarray(np.asarray(lengths, dtype=np.int64))


def _round_layout(schedule):
    """Return the last round of each chunk, the round of its y return, and the number of
    rounds."""
    last = {r.chunk: t for t, r in enumerate(schedule.rounds) if r.last_piece}
    num = schedule.num_chunks
    y_round = {c: last[c] + (2 if c < num - 1 else 1) for c in last}

    return last, y_round, (max(y_round.values()) + 1) if y_round else 0


def _round_peers(schedule, y_round, num_rounds):
    """Return, for each round, the ``peers`` table of its messages and the chunks whose
    y returns in it."""
    rounds = schedule.rounds
    by_chunk = {}
    for t, r in enumerate(rounds):
        by_chunk.setdefault(r.chunk, []).append(t)
    plan = []
    for t in range(num_rounds):
        x = rounds[t] if t < len(rounds) else None
        y_chunks = sorted(c for c, at in y_round.items() if at == t)
        peers = {}
        if x is not None:
            for peer, count, offset in zip(x.recv_peers, x.recv_counts, x.recv_offsets):
                peers.setdefault(int(peer), {})["x_in"] = (int(count), int(offset))
            for k, peer in enumerate(x.send_peers):
                peers.setdefault(int(peer), {})["x_out"] = (
                    int(x.send_counts[k]),
                    x.send_starts[k],
                    x.send_lengths[k],
                )
        for c in y_chunks:
            for piece in by_chunk[c]:
                r = rounds[piece]
                for peer, count, offset in zip(
                    r.recv_peers, r.recv_counts, r.recv_offsets
                ):
                    segments = peers.setdefault(int(peer), {}).setdefault("y_out", [])
                    if segments and segments[-1][2] == c:
                        segments[-1] = (
                            segments[-1][0] + int(count),
                            segments[-1][1],
                            c,
                        )
                    else:
                        segments.append((int(count), int(offset), c))
                for k, peer in enumerate(r.send_peers):
                    entry = peers.setdefault(int(peer), {})
                    have = entry.get("y_in", (0, [], []))
                    entry["y_in"] = (
                        have[0] + int(r.send_counts[k]),
                        have[1] + [r.send_starts[k]],
                        have[2] + [r.send_lengths[k]],
                    )
        plan.append((peers, y_chunks))

    return plan


def _peer_counts(entry):
    """Return the elements sent to and received from one peer in a round."""
    send = entry.get("x_out", (0,))[0] + sum(seg[0] for seg in entry.get("y_out", []))
    recv = entry.get("x_in", (0,))[0] + entry.get("y_in", (0,))[0]

    return send, recv


def message_ranges(schedule):
    """Return the number of row ranges the exchange uploads for its messages, over all
    rounds."""
    _, y_round, num_rounds = _round_layout(schedule)
    total = 0
    for peers, _ in _round_peers(schedule, y_round, num_rounds):
        for entry in peers.values():
            if "x_out" in entry:
                total += int(entry["x_out"][1].size)
            if "y_in" in entry:
                total += sum(int(starts.size) for starts in entry["y_in"][1])

    return total


def message_totals(schedule):
    """Return the largest elements one rank sends and receives in a round, from the host
    schedule alone."""
    _, y_round, num_rounds = _round_layout(schedule)
    most, most_in = 0, 0
    for peers, _ in _round_peers(schedule, y_round, num_rounds):
        counts = [_peer_counts(entry) for entry in peers.values()]
        most = max(most, sum(c[0] for c in counts))
        most_in = max(most_in, sum(c[1] for c in counts))

    return most, most_in


class ChunkExchange:
    """Moves the x lines of the chunks of a rank to it and the y partials back.

    Args:
        comm: The communicator.
        schedule: The ``Schedule`` of the rank.
        comm_stream: The stream of the exchanges.
        compute_stream: The stream of the chunk multiplications.
        workspace: A ``Workspace`` that holds the buffers in its ``"mixed"`` phase, which the caller allocates
            before the first run; ``None`` gives the exchange its own buffers.
    """

    def __init__(self, comm, schedule, comm_stream, compute_stream, workspace=None):
        self.comm = comm
        self.backend = _collective.backend_for(comm)[0]
        self.schedule = schedule
        self.comm_stream, self.compute_stream = comm_stream, compute_stream
        self.rank = comm.Get_rank()
        self._last, self._y_round, self.num_rounds = _round_layout(schedule)
        num = schedule.num_chunks
        self._messages = self._plan_messages()
        self._own = [
            (None, None)
            if schedule.own_starts[c].size == 0
            else _upload_ranges(schedule.own_starts[c], schedule.own_lengths[c])
            for c in range(num)
        ]
        largest = int(schedule.chunk_dets.max(initial=0))
        most = max((m["send_total"] for m in self._messages), default=0)
        most_in = max((m["recv_total"] for m in self._messages), default=0)
        counts = [largest] * 4 + [max(most, 1), max(most_in, 1)]
        if workspace is None:
            workspace = Workspace()
            self._own_workspace = workspace
        else:
            self._own_workspace = None
        self._regions = [workspace.reserve("mixed", count) for count in counts]
        workspace.allocate()
        self.pool_cap = staging_cap(self.backend, 8 * (max(most, 1) + max(most_in, 1)))
        self.sent_bytes = np.zeros(self.num_rounds, dtype=np.int64)
        self.received_bytes = np.zeros(self.num_rounds, dtype=np.int64)
        for t, message in enumerate(self._messages):
            self.sent_bytes[t] = 8 * message["send_total"]
            self.received_bytes[t] = 8 * message["recv_total"]
        cupy.cuda.Device().synchronize()

    @property
    def x_buffers(self):
        return [self._regions[0].array, self._regions[1].array]

    @property
    def y_buffers(self):
        return [self._regions[2].array, self._regions[3].array]

    @property
    def send_buffer(self):
        return self._regions[4].array

    @property
    def recv_buffer(self):
        return self._regions[5].array

    def _plan_messages(self):
        """Return, for each round, the message to and from each peer, and upload the row ranges."""
        return [
            self._finish(peers, t, y_chunks)
            for t, (peers, y_chunks) in enumerate(
                _round_peers(self.schedule, self._y_round, self.num_rounds)
            )
        ]

    @staticmethod
    def _x_only(message):
        """Return the message without its y parts; the row ranges on the device are shared, not uploaded again."""
        keep = [k for k, part in enumerate(message["parts"]) if part["x_ranges"] is not None or part["x_in"] is not None]
        parts = [
            dict(message["parts"][k], y_ranges=None, y_out=[], y_in=0) for k in keep
        ]
        send = np.array([part["x_out"] for part in parts], dtype=np.int64)
        recv = np.array([0 if part["x_in"] is None else part["x_in"][0] for part in parts], dtype=np.int64)
        return {
            "peers": message["peers"][keep],
            "send_counts": send,
            "recv_counts": recv,
            "send_displs": np.concatenate(([0], np.cumsum(send)[:-1])).astype(np.int64) if keep else np.zeros(0, np.int64),
            "recv_displs": np.concatenate(([0], np.cumsum(recv)[:-1])).astype(np.int64) if keep else np.zeros(0, np.int64),
            "parts": parts,
            "send_total": int(send.sum()),
            "recv_total": int(recv.sum()),
            "y_chunks": [],
        }

    def _finish(self, peers, t, y_chunks):
        order = sorted(peers)
        send_counts, recv_counts = [], []
        for peer in order:
            entry = peers[peer]
            counts = _peer_counts(entry)
            send_counts.append(counts[0])
            recv_counts.append(counts[1])
        parts = []
        for peer in order:
            entry = peers[peer]
            x_out = entry.get("x_out")
            y_in = entry.get("y_in")
            parts.append(
                {
                    "x_ranges": None if x_out is None else _upload_ranges(x_out[1], x_out[2]),
                    "y_ranges": None
                    if y_in is None
                    else _upload_ranges(
                        [s for starts in y_in[1] for s in starts], [n for lengths in y_in[2] for n in lengths]
                    ),
                    "x_out": 0 if x_out is None else x_out[0],
                    "y_out": entry.get("y_out", []),
                    "x_in": entry.get("x_in"),
                    "y_in": 0 if y_in is None else y_in[0],
                }
            )
        return {
            "peers": np.array(order, dtype=np.int32),
            "send_counts": np.array(send_counts, dtype=np.int64),
            "recv_counts": np.array(recv_counts, dtype=np.int64),
            "send_displs": np.concatenate(([0], np.cumsum(send_counts)[:-1])).astype(np.int64)
            if order
            else np.zeros(0, np.int64),
            "recv_displs": np.concatenate(([0], np.cumsum(recv_counts)[:-1])).astype(np.int64)
            if order
            else np.zeros(0, np.int64),
            "parts": parts,
            "send_total": int(sum(send_counts)),
            "recv_total": int(sum(recv_counts)),
            "y_chunks": y_chunks,
        }

    def device_bytes(self):
        """Return the GPU bytes of the buffers and the row ranges."""
        total = 0 if self._own_workspace is None else self._own_workspace.nbytes
        total += sum(a.nbytes for pair in self._own for a in pair if a is not None)
        for message in self._messages:
            for part in message["parts"]:
                for key in ("x_ranges", "y_ranges"):
                    if part[key] is not None:
                        total += sum(a.nbytes for a in part[key])

        return total

    def run(
        self,
        x_alpha_line,
        y_alpha_line,
        consume,
        compute_stream=None,
        sync=True,
        x_only=False,
    ):
        """Run all rounds.

        Args:
            x_alpha_line: The vector of the alpha-line layout on this rank.
            y_alpha_line: The vector the y partials of other ranks are added to.
            compute_stream: The stream of the multiplications, which also produced ``x_alpha_line``; ``None`` keeps the
                one of the constructor.
            sync: If True, wait on the host until all work is done; otherwise ``compute_stream`` waits for it.
            x_only: If True, move the x lines only: no y partial goes back, ``y_alpha_line`` is not read or written and
                the ``y_chunk`` that ``consume`` gets is not used. The own lines must be read in place.
            consume: ``consume(chunk, x_chunk, y_chunk, stream)`` runs on ``compute_stream`` when the x lines
                of ``chunk`` have arrived; ``x_chunk`` holds the remote lines, then a copy of the own lines.
                It must set ``y_chunk``, which has the size of ``x_chunk``. The own part of ``y_chunk`` is added to
                ``y_alpha_line`` and the remote part goes back to the line owners.
        """
        comm_stream = self.comm_stream
        compute_stream = self.compute_stream if compute_stream is None else compute_stream
        ready = cupy.cuda.get_current_stream().record()
        comm_stream.wait_event(ready)
        compute_stream.wait_event(ready)
        comm_stream.wait_event(compute_stream.record())
        rounds = self.schedule.rounds
        arrived, consumed = {}, {}
        messages = [self._x_only(m) for m in self._messages[: len(rounds)]] if x_only else self._messages
        for t in range(len(messages)):
            message = messages[t]
            x = rounds[t] if t < len(rounds) else None
            if x is not None and x.chunk >= 2 and (x.chunk - 2) in consumed:
                comm_stream.wait_event(consumed[x.chunk - 2])
            for c in message["y_chunks"]:
                comm_stream.wait_event(consumed[c])
            with comm_stream:
                self._exchange(message, x, x_alpha_line, y_alpha_line)
            if x is not None and x.last_piece:
                chunk = x.chunk
                arrived[chunk] = comm_stream.record()
                compute_stream.wait_event(arrived[chunk])
                size = int(self.schedule.chunk_dets[chunk])
                remote = int(self.schedule.remote_dets[chunk])
                starts, lengths = self._own[chunk]
                with compute_stream:
                    if size == 0 and chunk >= self.schedule.own_chunks:
                        consumed[chunk] = compute_stream.record()
                        continue
                    x_buffer, y_buffer = self.x_buffers[chunk % 2][:size], self.y_buffers[chunk % 2][:size]
                    if starts is not None:
                        rows = expand_ranges(starts, lengths)
                        x_buffer[remote:] = x_alpha_line[rows]
                    consume(chunk, x_buffer, y_buffer, compute_stream)
                    if starts is not None and not x_only:
                        # The add is atomic because the comm stream adds partials of other ranks to y_alpha_line as
                        # well.
                        cupyx.scatter_add(y_alpha_line, rows, y_buffer[remote:])
                consumed[chunk] = compute_stream.record()
        compute_stream.wait_event(comm_stream.record())
        if sync:
            comm_stream.synchronize()
            compute_stream.synchronize()

    def _exchange(self, message, x, x_alpha_line, y_alpha_line):
        peers = message["peers"]
        send, recv = self.send_buffer, self.recv_buffer
        for k, part in enumerate(message["parts"]):
            at = int(message["send_displs"][k])
            if part["x_ranges"] is not None:
                send[at : at + part["x_out"]] = x_alpha_line[
                    expand_ranges(*part["x_ranges"])
                ]
            put = at + part["x_out"]
            for count, offset, chunk in part["y_out"]:
                send[put : put + count] = self.y_buffers[chunk % 2][offset : offset + count]
                put += count
        self.backend.grouped_sendrecv_device(
            send,
            message["send_counts"],
            message["send_displs"],
            peers,
            recv,
            message["recv_counts"],
            message["recv_displs"],
            peers,
            self.comm,
            stream=self.comm_stream,
            **pool_options(self.pool_cap),
        )
        for k, part in enumerate(message["parts"]):
            at = int(message["recv_displs"][k])
            used = 0
            if part["x_in"] is not None:
                count, offset = part["x_in"]
                self.x_buffers[x.chunk % 2][offset : offset + count] = recv[at : at + count]
                used = count
            if part["y_ranges"] is not None:
                cupyx.scatter_add(
                    y_alpha_line,
                    expand_ranges(*part["y_ranges"]),
                    recv[at + used : at + used + part["y_in"]],
                )
