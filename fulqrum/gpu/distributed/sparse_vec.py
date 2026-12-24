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

"""Sparse input vector selection for tile matvecs."""

import time
from dataclasses import dataclass

import numpy as np

from .rank_agreement import ERROR_TYPES, _report, run_on_every_rank

_STATUS_OK = 0
_STATUS_ERROR = 1
_STATUS_SCRATCH_OOM = 2


@dataclass
class SparseInput:
    columns: list
    scratch: object


def probe_limit(grid, mode):
    """Return the maximum global nonzero count eligible for the sparse-vector matvec path."""
    if mode == "off":
        return 0

    if mode == "probe":
        return 256

    alpha = min(stop - start for start, stop in grid.alpha_ranges)
    beta = min(stop - start for start, stop in grid.beta_ranges)

    if alpha * beta < 65536:
        return 0

    return max(1, min(256, min(alpha, beta) // 32))


def _gather_sparse_buffer(operator, local, limit, timing, started, cupy):
    """Probe local nonzeros and gather them across ranks via ``Allgather`` + ``Allgatherv``.

    Returns a :class:`SparseInput` when the global nonzero count is within
    ``limit`` and every rank has scratch memory; otherwise returns ``None``
    so all ranks fall back to the dense-vector matvec together.
    """
    comm = operator._comm
    entries, error = None, None

    try:
        entries = local()
    except Exception as exc:  # noqa: BLE001
        error = exc

    scratch = None

    if error is not None:
        status = _STATUS_ERROR
        count = 0
    elif entries is None:
        status = _STATUS_OK
        count = limit + 1
    else:
        count = len(entries)

        try:
            with operator._compute_stream:
                scratch = cupy.empty(
                    1 + operator._n_a_local + operator._n_b_local, dtype=cupy.uint64
                )

            status = _STATUS_OK
        except cupy.cuda.memory.OutOfMemoryError:
            status = _STATUS_SCRATCH_OOM

    nranks = comm.Get_size()
    send_meta = np.array([status, count], dtype=np.int64)
    recv_meta = np.empty((nranks, 2), dtype=np.int64)
    comm.Allgather(send_meta, recv_meta)
    timing["sparse_probe"] = time.perf_counter() - started

    if np.any(recv_meta[:, 0] == _STATUS_ERROR):
        report = None if error is None else _report(error)
        reports = comm.allgather(report)
        found = [(rank, rep) for rank, rep in enumerate(reports) if rep]
        error_type = ERROR_TYPES[found[0][1][0]]
        message = "; ".join(f"rank {rank}: {text}" for rank, (_name, text) in found)
        raise error_type(f"sparse input probe failed: {message}") from error

    counts = recv_meta[:, 1]
    total = int(counts.sum())

    if total > limit:
        return None

    if np.any(recv_meta[:, 0] == _STATUS_SCRATCH_OOM):
        return None

    if total == 0:
        timing.update(
            sparse_nnz=0,
            exchange=0.0,
            exchange_alpha=0.0,
            exchange_beta=0.0,
            exchange_mixed=0.0,
            allgatherv_bytes=0,
            exchange_bandwidth_gbps=0.0,
            hierarchical_path=False,
            ringshift_path=False,
        )
        return SparseInput([[] for _ in range(nranks)], scratch)

    word_counts = [int(c) * 2 for c in counts]
    word_displs = []
    offset = 0

    for wc in word_counts:
        word_displs.append(offset)
        offset += wc

    send_words = np.ascontiguousarray(entries, dtype=np.uint64).reshape(-1)
    recv_words = np.empty(total * 2, dtype=np.uint64)
    started = time.perf_counter()
    comm.Allgatherv(send_words, (recv_words, (word_counts, word_displs)))
    elapsed = time.perf_counter() - started

    moved = (total - count) * 16
    timing.update(
        sparse_nnz=total,
        exchange=elapsed,
        exchange_alpha=0.0,
        exchange_beta=0.0,
        exchange_mixed=elapsed,
        allgatherv_bytes=moved,
        exchange_bandwidth_gbps=moved / 1e9 / elapsed if elapsed else 0.0,
        hierarchical_path=False,
        ringshift_path=False,
    )

    columns = [[] for _ in range(nranks)]

    for rank, (cnt, disp) in enumerate(zip(counts.tolist(), word_displs)):
        if cnt == 0:
            continue

        words = recv_words[disp : disp + 2 * cnt].reshape(cnt, 2)
        columns[rank] = sorted(
            zip(words[:, 0].tolist(), words[:, 1].view(np.float64).tolist())
        )

    return SparseInput(columns, scratch)


def gather_sparse(operator, vector, limit, timing):
    """Collectively probe ``vector`` and gather its nonzeros if globally sparse.

    Returns a :class:`SparseInput` when every rank agrees the input is eligible
    and has at most ``limit`` global nonzeros; otherwise returns ``None`` so all
    ranks take the standard dense-vector path together.
    """
    import cupy

    from .kernel_launch import sparse_probe

    started = time.perf_counter()

    def local():
        if not operator._sparse_eligible:
            return None

        try:
            with operator._compute_stream:
                packet = sparse_probe(vector, limit)

                if packet is not None and np.any(
                    np.abs(packet[:, 1].view(np.float64))
                    > operator._sparse_amplitude_limit
                ):
                    return None

                return packet
        except cupy.cuda.memory.OutOfMemoryError:
            return None

    comm = operator._comm

    if hasattr(comm, "Allgather") and hasattr(comm, "Allgatherv"):
        return _gather_sparse_buffer(operator, local, limit, timing, started, cupy)

    # Fallback for communicators (e.g., LocalComm) without buffer-based collectives.
    entries = run_on_every_rank(comm, "sparse input probe", local)
    count = len(entries) if entries is not None else limit + 1
    total = comm.allreduce(count, op=operator._MPI.SUM)
    timing["sparse_probe"] = time.perf_counter() - started

    # Any rank returning None contributes limit + 1, so total <= limit guarantees
    # entries is non-None on every rank.
    if total > limit:
        return None

    try:
        with operator._compute_stream:
            scratch = cupy.empty(
                1 + operator._n_a_local + operator._n_b_local, dtype=cupy.uint64
            )
    except cupy.cuda.memory.OutOfMemoryError:
        scratch = None

    if comm.allreduce(int(scratch is None), op=operator._MPI.MAX):
        return None

    started = time.perf_counter()
    packets = comm.allgather(entries.tobytes())
    elapsed = time.perf_counter() - started
    moved = (total - count) * 16
    timing.update(
        sparse_nnz=total,
        exchange=elapsed,
        exchange_alpha=0.0,
        exchange_beta=0.0,
        exchange_mixed=elapsed,
        allgatherv_bytes=moved,
        exchange_bandwidth_gbps=moved / 1e9 / elapsed if elapsed else 0.0,
        hierarchical_path=False,
        ringshift_path=False,
    )

    columns = []

    for packet in packets:
        if not packet:
            columns.append([])
            continue

        words = np.frombuffer(packet, dtype=np.uint64).reshape(-1, 2)
        columns.append(
            sorted(zip(words[:, 0].tolist(), words[:, 1].view(np.float64).tolist()))
        )

    return SparseInput(columns, scratch)
