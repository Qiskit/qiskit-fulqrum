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

"""The mixed class of the line layouts: chunks of union parents over alpha lines that come from other ranks.

A rank owns union parents of alpha strings (``parent_owners``) and multiplies their mixed pairs chunk by chunk. A chunk
holds the x values of the remote lines of its parents, followed by a copy of the own lines of its parents, so every
member of a mixed clique is a row of the chunk buffer. Each chunk has its own alpha row bitmaps; the parent table
and the beta tables exist once on the rank.
"""

import time

import cupy

import numpy as np

from ..distributed.local_comm import mpi_namespace
from ..distributed.rank_agreement import run_on_every_rank
from . import kernel_launch
from .clique_class import CliqueClass
from .cliques import CliqueFinder
from .chunk_bitmaps import DECODE_LINES, build_chunk_bitmaps, decode_chunk_ids
from .chunk_exchange import ChunkExchange
from .chunk_plan import plan_chunks, smallest_equal_chunks
from .class_weights import fit_weights, time_batches
from .host_words import host_module
from .parent_owners import most_dets_owners, union_parents, work_greedy_owners
from .lines import ID_MASK
from .memory_estimate import check_mixed_memory
from .rounds import build_schedule

PARENT_CAP = 1.2
PARENT_CAP_MIN_RANKS = 4
RECORD_BYTES = 12
BUILD_ONLY = (
    "parents",
    "beta_id",
    "line_length",
    "line_start",
    "local_of",
    "counts",
    "alpha_owners",
)


class _ParentTable:
    """The parent table of the alpha strings, as the ``CliqueFinder`` reads an index."""

    parents_per_beta = 0

    def __init__(self, kinds, views):
        self.kinds = kinds
        self._views = views

    def parent_views(self, cls):
        if cls != CliqueClass.ALPHA_SINGLE:
            raise IndexError(f"the parent table holds ALPHA_SINGLE only, not {cls}")

        return self._views

    def bitmap_views(self):
        return {}


def _expand(starts, lengths):
    """Return the indices of the ranges ``[start, start + length)``, concatenated."""
    total = int(lengths.sum())
    at = np.repeat(starts - np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths)

    return at + np.arange(total, dtype=np.int64)


def select_parents(views, order):
    """Return the parent table ``views`` with only the parents ``order``, in that order.

    Args:
        views: The ``parent_views`` of one class of a ``BitmapIndex``.
        order: The ids of the parents to keep.
    """
    string_start = views["string_start"].astype(np.int64)
    sizes = np.diff(string_start)[order]
    members = _expand(string_start[order], sizes)
    word_sizes = np.diff(views["word_start"].astype(np.int64))[members]
    cell_sizes = np.diff(views["cell_start"])[order]

    return {
        "string_start": np.concatenate(([0], np.cumsum(sizes))).astype(np.int32),
        "strings": views["strings"][members],
        "orbitals": views["orbitals"][members],
        "word_start": np.concatenate(([0], np.cumsum(word_sizes))).astype(np.uint64).astype(np.uint32),
        "cell_start": np.concatenate(([0], np.cumsum(cell_sizes))).astype(np.int64),
        "num_words": views["num_words"][order],
        "num_dets": views["num_dets"][order],
    }


def table_parents_of(views, lines, num_strings):
    """Return the id in the table of each parent that is identified by its first two strings.

    Args:
        views: The parent table.
        lines: The global string id of each string of the table.
        num_strings: The number of global strings.

    Returns:
        A function that takes the first two global string ids of parents, and returns their ids in the table.
    """
    first = views["string_start"][:-1].astype(np.int64)
    strings = lines[views["strings"]]
    sign = strings[first] * num_strings + strings[first + 1]
    order = np.argsort(sign)
    sign = sign[order]

    def find(one, two):
        want = one * num_strings + two
        if sign.size == 0:
            raise ValueError("the parent table is empty")
        at = np.minimum(np.searchsorted(sign, want), sign.size - 1)
        if not np.array_equal(sign[at], want):
            raise ValueError("a union parent of the plan is not in the parent table of its lines")

        return order[at]

    return find


class MixedChunks:
    """The mixed class of one rank.

    Args:
        comm: The communicator; every rank must call together.
        placement: The ``Placement`` of the rank, made with ``hold_all_betas=True``.
        num_orbitals: The number of orbitals of one spin.
        kinds: The kinds of the alpha and the beta parents; the alpha kind must be ``"union"``.
        beta_finder: The ``CliqueFinder`` of the alpha-line layout, which holds the beta
            single class.
        tables: The ``FsPairTables`` fields of the multiplication.
        scratch: The ``Scratch`` of the rank.
        comm_stream, compute_stream: The streams of the exchange and the multiplications.
        chunk_bytes: The most remote x bytes of a chunk, at 12 bytes for each determinant.
        send_budget: The soft limit of the bytes a rank sends in one round; ``None`` does not split.
        scratch_bytes: The scratch budget of one batch of the finder.
        balance: If True, count the mixed pairs of every parent with the most_dets owners first, then assign the
            parents to balance ``weights[0] * pairs + weights[1] * members`` and build again.
        workspace: The ``Workspace`` for the exchange buffers; the caller allocates it before the first run.
        parent_cap: The factor of the mean pulled determinants that a rank may reach when the parents are assigned;
            ``None`` is 1.2 from 4 ranks and no cap below; 0 or False turns the cap off.
        own_in_place: If True, the own lines of a chunk are read from ``x_alpha_line``
            and added to ``y_alpha_line`` in place, with the bitmap words of the
            alpha-line layout; otherwise the chunk buffer holds a copy of them.
        chunk_plan: How the final build cuts the parents into chunks. ``"bytes"``: a
            chunk fills up to ``chunk_bytes``. ``"cap"``: also at most the predicted
            seconds ``max_r S_r / R_bytes``, with ``R_bytes`` the most chunks of a rank
            in the byte plan. ``"equal"``: every rank cuts its parents into the same
            number of chunks of equal predicted seconds, the fewest that keep each chunk
            within ``chunk_bytes``. The first build always uses the byte plan.
        mixed_weights: Three seconds per pair, member and batch that replace the measured weights; for tests.
    """

    def __init__(
        self,
        comm,
        placement,
        num_orbitals,
        kinds,
        beta_finder,
        tables,
        scratch,
        comm_stream,
        compute_stream,
        chunk_bytes,
        send_budget=None,
        scratch_bytes=None,
        balance=True,
        own_in_place=True,
        workspace=None,
        parent_cap=None,
        chunk_plan="cap",
        mixed_weights=None,
        buffer_budget_bytes=None,
    ):
        if chunk_plan not in ("bytes", "cap", "equal"):
            raise ValueError(f"chunk_plan must be 'bytes', 'cap' or 'equal', got {chunk_plan!r}")
        if kinds[0] != "union":
            raise ValueError(f"the mixed class needs the alpha kind 'union', got {kinds[0]!r}")
        size = comm.Get_size()
        strings, counts = placement.strings, placement.counts
        rows = placement.rows_alpha_line
        num_alpha = len(strings[0])
        self._tables = tables
        self._arrays = []
        self.finder = None
        self._cliques = []

        beta_id = (rows.dets & ID_MASK).astype(np.uint32)
        line_length = np.zeros(num_alpha, dtype=np.int64)
        line_start = np.zeros(num_alpha, dtype=np.int64)
        extent = np.zeros(num_alpha, dtype=np.int64)
        first = np.concatenate(([0], np.cumsum(rows.alpha_counts)[:-1])).astype(np.int64)
        line_length[rows.alpha_strings] = rows.alpha_counts
        line_start[rows.alpha_strings] = first
        extent[rows.alpha_strings] = beta_id[first + rows.alpha_counts - 1] + 1
        local_of = np.full(num_alpha, -1, dtype=np.int64)
        local_of[rows.alpha_strings] = np.arange(rows.alpha_strings.size)
        ops = mpi_namespace(comm)
        comm.Allreduce(ops.IN_PLACE, extent, op=ops.MAX)

        parents = union_parents(strings[0], counts[0], num_orbitals)
        self._context = dict(
            comm=comm,
            strings=strings,
            counts=counts,
            alpha_owners=placement.owners[0],
            num_orbitals=num_orbitals,
            kinds=kinds,
            beta_finder=beta_finder,
            scratch=scratch,
            comm_stream=comm_stream,
            compute_stream=compute_stream,
            chunk_bytes=chunk_bytes,
            send_budget=send_budget,
            scratch_bytes=scratch_bytes,
            parents=parents,
            beta_id=beta_id,
            line_length=line_length,
            line_start=line_start,
            extent=extent,
            local_of=local_of,
            num_own=int(rows.dets.size),
            own_in_place=bool(own_in_place),
            workspace=workspace,
        )
        owners = most_dets_owners(parents, placement.owners[0], counts[0], size)
        self._parent_cap = PARENT_CAP if parent_cap is None and size >= PARENT_CAP_MIN_RANKS else (parent_cap or None)
        self._chunk_plan = chunk_plan
        self._buffer_budget_bytes = buffer_budget_bytes
        self._fixed_weights = None if mixed_weights is None else np.asarray(mixed_weights, dtype=np.float64)
        self._parent_cost = None
        self.equal_chunks = None
        self.cap_seconds = None
        self.predicted_rounds = (None, None)
        self.provisional = None
        self.weights = np.zeros(3)
        self.build_seconds = []
        self._weights_follow = False
        if balance and size > 1 and parents.num_parents:
            self._weights_follow = True
            self._timed_build(owners)
            self._weights_follow = False
            self.provisional = self.accounting()
            owners = self._balanced_owners()
            self._release()
        self._timed_build(owners)
        self._free_build_state()

    def _free_build_state(self):
        """Drop the host arrays that only the plan and the build read."""
        for name in BUILD_ONLY:
            del self._context[name]
        if self.finder is not None:
            self.finder.release_build_arrays()

    def _timed_build(self, owners):
        start = time.perf_counter()
        self._build(owners)
        cupy.cuda.runtime.deviceSynchronize()
        self.build_seconds.append(time.perf_counter() - start)

    def _build(self, owners):
        """Plan the chunks of the parent ``owners``, and build the parent table, the exchange and the chunk cliques."""
        c = self._context
        comm, kinds = c["comm"], c["kinds"]
        strings, counts, alpha_owners = c["strings"], c["counts"], c["alpha_owners"]
        parents, extent, line_length = c["parents"], c["extent"], c["line_length"]
        num_alpha, num_orbitals = len(strings[0]), c["num_orbitals"]
        rank = comm.Get_rank()
        in_place = c["own_in_place"]
        self.owners = owners
        cost = self._parent_cost
        plan_args = (parents, owners, rank, alpha_owners, counts[0], c["chunk_bytes"])
        plan_options = dict(record_bytes=RECORD_BYTES, count_own=not in_place)
        self.equal_chunks, self.cap_seconds = None, None
        ops = mpi_namespace(comm)
        extra = {}
        if cost is not None and self._chunk_plan == "equal":
            smallest = run_on_every_rank(
                comm, "chunk count", lambda: smallest_equal_chunks(*plan_args, cost, **plan_options)
            )
            self.equal_chunks = int(comm.allreduce(smallest, op=ops.MAX))
            extra = dict(parent_cost=cost, num_chunks=self.equal_chunks)
        elif cost is not None and self._chunk_plan == "cap":
            by_bytes = run_on_every_rank(
                comm, "chunk count", lambda: plan_chunks(*plan_args, parent_cost=cost, **plan_options)
            )
            seconds = float(by_bytes.chunk_seconds.sum())
            count = int(comm.allreduce(by_bytes.num_chunks, op=ops.MAX))
            self.cap_seconds = float(comm.allreduce(seconds, op=ops.MAX)) / max(count, 1)
            extra = dict(parent_cost=cost, cap=self.cap_seconds)
        elif cost is not None:
            extra = dict(parent_cost=cost)
        self.plan = plan = run_on_every_rank(
            comm, "chunk plan", lambda: plan_chunks(*plan_args, **extra, **plan_options)
        )
        self.predicted_rounds = (None, None)
        if plan.chunk_seconds is not None:
            every = comm.allgather([float(v) for v in plan.chunk_seconds])
            lockstep = sum(max((r[t] for r in every if t < len(r)), default=0.0) for t in range(max(len(r) for r in every)))
            self.predicted_rounds = (lockstep, max(sum(r) for r in every))
        self.schedule = schedule = build_schedule(
            comm, plan, c["line_start"], line_length, c["send_budget"], copy_own=not in_place
        )
        self.lines = lam = np.unique(np.concatenate((plan.lines, plan.own_lines)))
        check_mixed_memory(
            comm,
            c["workspace"],
            schedule,
            plan,
            parents,
            lam.size,
            extent,
            len(c["beta_id"]),
            in_place,
            self._vector_rows() + int(schedule.chunk_dets.max(initial=0))
            if comm.Get_rank() == 0
            and self._fixed_weights is None
            and self._weights_follow
            else 0,
            self._buffer_budget_bytes,
        )
        scratch_bytes = c["scratch_bytes"]

        def prepare():
            if not plan.owned_parents.size:
                return None
            host = host_module(strings[0].shape[1])
            index = host.BitmapIndex(
                (strings[0][lam], counts[0][lam], extent[lam]),
                (strings[1][:1], np.ones(1, dtype=np.int64), np.ones(1, dtype=np.int64)),
                num_orbitals,
                kinds[0],
                None,
                bitmaps=False,
                classes=(CliqueClass.ALPHA_SINGLE,),
            )
            views = index.parent_views(CliqueClass.ALPHA_SINGLE)
            find = table_parents_of(views, lam, num_alpha)
            first_two = parents.members[
                parents.first[plan.owned_parents, None] + np.arange(2)
            ]
            order = find(first_two[:, 0], first_two[:, 1])
            table = _ParentTable(index.kinds, select_parents(views, order))
            del index, views
            budget = {} if scratch_bytes is None else {"scratch_bytes": int(scratch_bytes)}

            return CliqueFinder(
                table, classes=(CliqueClass.MIXED,), scratch=c["scratch"], shared=c["beta_finder"], **budget
            )

        self.finder = run_on_every_rank(comm, "mixed parent table", prepare)
        self._arrays, self._cliques = [], []
        own_lines = cupy.zeros(lam.size, dtype=np.int64)
        if in_place and self.finder is not None:
            mine = np.flatnonzero(alpha_owners[lam] == rank)
            alpha_line_arrays = c["beta_finder"]._arrays["alpha_lines"]
            own_lines[cupy.asarray(mine)] = alpha_line_arrays[cupy.asarray(c["local_of"][lam[mine]])]
        if c["workspace"] is not None:
            c["workspace"].release("mixed")
        self.exchange = ChunkExchange(comm, schedule, c["comm_stream"], c["compute_stream"], c["workspace"])
        ids = cupy.asarray(c["beta_id"]).astype(np.float64)
        sink = cupy.zeros(len(c["beta_id"]), dtype=np.float64)

        def build(chunk, x_chunk, _, stream):
            if self.finder is None:
                return
            remote, _, remote_dets = plan.chunk_lines(chunk)
            own = np.zeros(0, dtype=np.int64) if in_place else plan.chunk_own_lines(chunk)
            lines = np.concatenate((remote, own))
            dets = np.concatenate((remote_dets, line_length[own]))
            words, starts = build_chunk_bitmaps(
                x_chunk.astype(np.int64), dets, (extent[lines] + 63) // 64, c["num_own"] if in_place else 0
            )
            pointers = own_lines.copy()
            pointers[cupy.asarray(np.searchsorted(lam, lines))] = words.data.ptr + 8 * starts
            self._arrays.append((pointers, words))
            parent_range = (
                int(plan.parent_first[chunk]),
                int(plan.parent_first[chunk + 1]),
            )
            self._cliques.append(self.finder.attach(pointers, parent_range))

        self.exchange.run(ids, sink, build)
        del ids, sink
        self.rebind()

    def _measured_weights(self):
        """Return the seconds per pair, per member and per batch of the mixed class, timed on rank 0 and shared.

        A rank 0 without chunks, or a fit of zero, gives zeros: the caller then falls back to counts.
        Fixed ``mixed_weights`` of the constructor replace the measurement, for tests.
        """
        if self._fixed_weights is not None:
            return self._fixed_weights.copy()
        c = self._context
        comm = c["comm"]
        ops = mpi_namespace(comm)
        weights = np.zeros(3)
        if comm.Get_rank() == 0 and self._cliques:
            length = self._vector_rows() + int(self.schedule.chunk_dets.max())
            with c["compute_stream"]:
                x = cupy.asarray(np.random.default_rng(4).normal(size=length))
                y = cupy.zeros(length)
            c["compute_stream"].synchronize()
            samples = []
            for chunk in sorted({0, len(self._cliques) // 2, len(self._cliques) - 1}):
                found = time_batches(
                    self._cliques[chunk],
                    self.finder.parent_counts,
                    self._tables,
                    x,
                    y,
                    c["compute_stream"],
                )
                samples.extend(found.get(CliqueClass.MIXED, []))
            weights[:] = fit_weights(samples)
        comm.Allreduce(ops.IN_PLACE, weights)

        return weights

    def _balanced_owners(self):
        """Return the owners that balance the mixed work, from the clique counts of the current plan.

        The work of a parent is its pairs and members times the measured weights, in seconds.
        """
        c = self._context
        comm, parents = c["comm"], c["parents"]
        ops = mpi_namespace(comm)
        pairs = np.zeros(parents.num_parents, dtype=np.int64)
        members = np.zeros(parents.num_parents, dtype=np.int64)
        if self.finder is not None:
            _, found_members, found_pairs = self.finder.parent_counts(CliqueClass.MIXED)
            pairs[self.plan.owned_parents] = found_pairs
            members[self.plan.owned_parents] = found_members
        for array in (pairs, members):
            comm.Allreduce(ops.IN_PLACE, array)
        self.weights = weights = self._measured_weights()
        if not weights.any():
            weights = np.array([1.0, 8.0, 0.0])
        work = weights[0] * pairs + weights[1] * members
        self._parent_cost = work
        owners = np.full(parents.num_parents, -1, dtype=np.int32)
        if comm.Get_rank() == 0:
            owners = work_greedy_owners(
                parents,
                c["alpha_owners"],
                work,
                np.zeros(comm.Get_size()),
                comm.Get_size(),
                c["counts"][0],
                self._parent_cap,
            )
        comm.Allreduce(ops.IN_PLACE, owners, op=ops.MAX)

        return owners

    def _vector_rows(self):
        """Return the rows of ``x_alpha_line`` that the chunk cliques address in
        place."""
        c = self._context

        return c["num_own"] if c["own_in_place"] else 0

    def _release(self):
        """Free the GPU objects of the current plan."""
        self._cliques, self._arrays, self.finder, self.exchange = [], [], None, None

    def rebind(self):
        """Point the launch fields at the current ``Scratch`` buffer."""
        for cliques in self._cliques:
            cliques.rebind()

    def run(self, x, y, stream):
        """Add the mixed class of the parents of this rank to ``y``, and the partials to the ranks that own the lines.

        All ranks must call together. The work runs on ``stream`` after the work already on it.
        """
        in_place = self._context["own_in_place"]
        num_own = self._context["num_own"]

        def consume(chunk, x_chunk, y_chunk, s):
            y_chunk.fill(0.0)
            if not self._cliques:
                return
            for _, values, bucket_sizes in self._cliques[chunk].find(s):
                if in_place:
                    kernel_launch.launch_multiply_cliques(
                        values, self._tables, bucket_sizes, x.data.ptr, y.data.ptr, s.ptr,
                        x_chunk.data.ptr, y_chunk.data.ptr, num_own,
                    )
                else:
                    kernel_launch.launch_multiply_cliques(
                        values, self._tables, bucket_sizes, x_chunk.data.ptr, y_chunk.data.ptr, s.ptr
                    )

        self.exchange.run(x, y, consume, compute_stream=stream, sync=False)

    def rdm_extra_rows(self):
        """Return the rows that ``rdm_visits`` needs after the own rows: the determinants of the largest chunk."""
        return int(self.schedule.chunk_dets.max(initial=0))

    def rdm_buffer_bytes(self):
        """Return the temporary GPU bytes of the id decode of ``rdm_visits``, for its widest slice of lines."""
        widest = np.sort((self._context["extent"] + 63) // 64)[::-1][:DECODE_LINES].sum()

        return 64 * int(widest)

    def chunk_keys(self, chunk, beta_table):
        """Return the ``(rows, 2W)`` device keys of the remote lines of a chunk, in the row order of its buffer.

        The alpha strings are the lines; the beta strings come from the beta ids that the resident bitmaps of
        the chunk hold. ``beta_table`` is the device table of the beta strings of the alpha-line layout by their ids.
        """
        c = self._context
        remote, _, remote_dets = self.plan.chunk_lines(chunk)
        ids = decode_chunk_ids(self._arrays[chunk][1], remote_dets, (c["extent"][remote] + 63) // 64)
        line_of = cupy.repeat(cupy.arange(len(remote)), cupy.asarray(remote_dets, dtype=np.int64))
        alpha_table = cupy.asarray(c["strings"][0][remote])

        return cupy.concatenate((alpha_table[line_of], beta_table[ids]), axis=1)

    def rdm_visits(self, x_ext, keys_ext, beta_table, visit, stream):
        """Call ``visit(views, keys_ext, x_ext, num_rows)`` for every chunk of this rank, with the rows of the chunk.

        All ranks must call together. ``x_ext`` and ``keys_ext`` hold the vector and the keys of the alpha-line layout
        in their first ``num_own`` rows and have ``rdm_extra_rows`` more; each chunk writes its remote rows there.
        ``beta_table`` is the device table of the beta strings of the alpha-line layout by their ids, which the beta ids
        of the bitmaps index. ``views`` are the ``(class, CliqueView)`` of the mixed cliques of the chunk, which address
        rows of the extended tables. A mixed clique holds one flipped pair of alpha orbitals and one of beta orbitals
        between any two members that count, which is what the kernel assumes. The chunks are those of the matvec.
        """
        c = self._context
        if not c["own_in_place"]:
            raise ValueError("the RDMs need the own lines of the mixed class in place (own_in_place=True)")
        num_own = c["num_own"]
        if x_ext.size < num_own + self.rdm_extra_rows() or keys_ext.shape[0] < num_own + self.rdm_extra_rows():
            raise ValueError("the extended vector and keys are too short for the largest chunk")

        def consume(chunk, x_chunk, _, s):
            if not self._cliques:
                return
            size = int(x_chunk.size)
            x_ext[num_own : num_own + size] = x_chunk
            began, ended = cupy.cuda.Event(), cupy.cuda.Event()
            began.record(s)
            keys_ext[num_own : num_own + size] = self.chunk_keys(chunk, beta_table)
            ended.record(s)
            decode_events.append((began, ended))
            visit(self._cliques[chunk].clique_views(s), keys_ext, x_ext, num_own + size)
            s.synchronize()

        decode_events = []
        self.exchange.run(x_ext[:num_own], x_ext[:num_own], consume, compute_stream=stream, sync=True, x_only=True)
        self.rdm_decode_seconds = sum(cupy.cuda.get_elapsed_time(a, b) for a, b in decode_events) / 1000.0

    def device_bytes(self):
        """Return the GPU bytes by owner: the parent table, the chunk bitmaps, the exchange buffers and the finder."""
        parts = (
            self.finder.device_breakdown()
            if self.finder is not None
            else {"parent_tables": {}, "counters": 0, "bitmaps": 0}
        )

        return {
            "parent_table": sum(parts["parent_tables"].values()),
            "parent_table_classes": sorted(parts["parent_tables"]),
            "finder_bitmaps": parts["bitmaps"],
            "counters": parts["counters"],
            "chunk_bitmaps": sum(a.nbytes + b.nbytes for a, b in self._arrays),
            "exchange": self.exchange.device_bytes(),
        }

    def accounting(self):
        """Return the counted figures of one matvec on this rank, in bytes of FP64 values."""
        schedule, exchange = self.schedule, self.exchange
        copied = schedule.chunk_dets - schedule.remote_dets

        pairs = members = 0
        if self.finder is not None:
            _, found_members, found_pairs = self.finder.parent_counts(CliqueClass.MIXED)
            pairs, members = int(found_pairs.sum()), int(found_members.sum())

        batches = sum(len(g._batches) for g in self._cliques)
        predicted = float(self.weights @ [pairs, members, batches])
        scratch = self._context["scratch"]

        return {
            "write_kernel": {
                f"{bits}/{ratio}": dict(choice)
                for (bits, ratio), choice in scratch.write_choices.items()
            },
            "weights_seconds": self.weights.tolist(),
            "predicted_seconds": predicted,
            "build_seconds": list(self.build_seconds),
            "pairs": pairs,
            "members": members,
            "mask_bits": None
            if self.finder is None
            else self.finder.mask_bits,
            "chunks": self.plan.num_chunks,
            "chunk_plan": self._chunk_plan
            if self._parent_cost is not None
            else "bytes",
            "equal_chunks": self.equal_chunks,
            "cap_seconds": self.cap_seconds,
            "largest_round_message_bytes": 8
            * int(max((m["send_total"] for m in exchange._messages), default=0)),
            "chunk_seconds": None
            if self.plan.chunk_seconds is None
            else [float(v) for v in self.plan.chunk_seconds],
            "predicted_lockstep_seconds": self.predicted_rounds[0],
            "predicted_own_seconds": self.predicted_rounds[1],
            "global_chunks": schedule.num_chunks,
            "rounds": exchange.num_rounds,
            "remote_x_bytes": 8 * int(schedule.remote_dets.sum()),
            "own_copy_bytes": 8 * int(copied.sum()),
            "largest_chunk_bytes": 8 * int(schedule.chunk_dets.max(initial=0)),
            "sent_bytes": int(exchange.sent_bytes.sum()),
            "received_bytes": int(exchange.received_bytes.sum()),
            "owned_parents": int(self.plan.owned_parents.size),
        }
