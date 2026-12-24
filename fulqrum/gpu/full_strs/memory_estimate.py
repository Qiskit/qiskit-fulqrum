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

"""GPU memory estimation and collective OOM refusal for the line layouts.

Checks device memory at three host-only checkpoints before large GPU allocations,
then agrees on any refusal across all ranks:
1. After ``place``: exact lower bound from host placement and buffer budgets.
2. After host clique-index build, before upload: adds exact index upload sizes.
3. Inside ``MixedChunks`` after scheduling, before exchange buffer allocation.

Available memory is measured from the CUDA driver after releasing cached CuPy pool
blocks. ``DEVICE_RESERVE_BYTES`` reserves headroom for uncounted runtime overhead
(driver allocation floor, CUDA kernel module loading, MPI peer state, and library
workspaces). Any unexpected OOM inside layout setup aborts all ranks via
``abort_on_error``.
"""

from __future__ import annotations

import cupy
import numpy as np

from ..distributed.rank_agreement import raise_on_every_rank, run_on_every_rank
from .buffer_budget import MIN_BUDGET_BYTES
from .chunk_bitmaps import SPAN_WORDS
from .chunk_exchange import message_ranges, message_totals
from .transposes import ROUND_BYTES, staging_elements

__all__ = [
    "check_index_memory",
    "check_layout_memory",
    "check_mixed_memory",
    "estimate_layout_bytes",
    "mixed_build_bytes",
]

DEVICE_RESERVE_BYTES = 512 << 20
_GIB = 2**30


def _size(num_bytes):
    """Return a byte count as GiB, or as MiB below one GiB."""
    if num_bytes >= _GIB:
        return f"{num_bytes / _GIB:.2f} GiB"

    return f"{num_bytes / 2**20:.1f} MiB"


def _budget_note(budget_bytes, smaller=None):
    """Return the sentence that names the buffer budget and, if given, a smaller one
    that the estimate fits."""
    if budget_bytes is None:
        return ""

    note = f"; the buffer budget is {_size(budget_bytes)} (buffer_budget_bytes)"
    if smaller is not None:
        note += (
            f", and {_size(smaller)} would not be refused by this lower bound "
            "(the finder indexes are checked later)"
        )

    return note


def _smaller_budget(need_at, available, budget_bytes):
    """Return the largest budget below ``budget_bytes`` and above the floor whose need
    fits, or None.

    ``need_at(budget)`` is the need of the rank at a budget; it does not rise when the
    budget falls.
    """
    low, high = MIN_BUDGET_BYTES, int(budget_bytes) - (1 << 20)
    if high < low or need_at(low) > available:
        return None

    while high - low > (1 << 20):
        middle = (low + high) // 2
        if need_at(middle) <= available:
            low = middle
        else:
            high = middle

    return low


def free_device_bytes():
    """Return the device bytes a rank can still allocate, after the pool returns its
    cached blocks.

    Only the driver's free memory counts: an allocation outside the pool gets no retry
    from the pool.
    """
    cupy.get_default_memory_pool().free_all_blocks()

    return int(cupy.cuda.runtime.memGetInfo()[0])


def estimate_layout_bytes(
    placement,
    num_orbitals,
    classes,
    scratch_bytes,
    rank=0,
    size=1,
    transpose_bytes=None,
    doubles_planes=2,
    mixed_planes=2,
):
    """Return a lower bound of the device bytes of one rank's layout, split by how they
    scale with the ranks.

    ``fixed`` (the pair tables, the finder scratch and the transpose buffers) does not
    fall when ranks are added; ``scaled`` (the held strings and the vectors) falls with
    the rows of the rank. Each of these is known from the host structures. The finders'
    parent tables and bitmaps are left out: parents shared by many strings make the real
    tables much smaller than any count from the strings, so ``check_index_memory``
    counts them from the built host indexes.
    """
    from .cliques import SCRATCH_BYTES  # noqa: PLC0415

    m = int(num_orbitals)
    pairs = m * (m - 1) // 2
    tables = 8 * (2 * pairs * (1 + 2 * m) + doubles_planes * pairs * pairs)
    tables += 8 * pairs * pairs * (mixed_planes if "mixed" in classes else 0)
    scratch = int(SCRATCH_BYTES if scratch_bytes is None else scratch_bytes)
    words = placement.strings[0].shape[1]
    sides = []
    if "beta" in classes or "mixed" in classes:
        sides.append(placement.rows_alpha_line)
    if "alpha" in classes:
        sides.extend(rows for rows in placement.blocks_beta_line if rows is not None)
    held = sum(
        8 * words * (len(rows.alpha_strings) + len(rows.beta_strings)) for rows in sides
    )
    block_rows = max(
        (len(rows.dets) for rows in placement.blocks_beta_line if rows is not None),
        default=0,
    )
    num_alpha_line = len(placement.rows_alpha_line.dets)
    scaled = held + 16 * block_rows + 8 * num_alpha_line
    transposes = 0
    if "alpha" in classes:
        send, receive = staging_elements(
            placement.plan,
            rank,
            size,
            ROUND_BYTES if transpose_bytes is None else transpose_bytes,
        )
        transposes = 8 * (send + 2 * receive)

    return {
        "fixed": tables + scratch + transposes,
        "scaled": scaled,
        "tables": tables,
        "scratch": scratch,
        "transposes": transposes,
        "strings": held,
    }


def _named_ranks(table, size):
    """Return the smallest rank count above ``size`` at which every rank's fixed and
    scaled bytes fit, or None.

    A rank needs ``fixed + scaled * size / ranks`` bytes at ``ranks`` ranks, so the
    count has a closed form; None means that the fixed bytes of some rank alone do not
    fit.
    """
    ranks = size + 1
    for fixed, scaled, free in table:
        room = free - DEVICE_RESERVE_BYTES - fixed
        if room <= 0:
            return None
        ranks = max(ranks, -(-size * scaled // room))

    return int(ranks)


def check_layout_memory(
    comm,
    placement,
    num_orbitals,
    classes,
    scratch_bytes,
    transpose_bytes=None,
    buffer_budget_bytes=None,
    rescale=None,
    plane_counts=(2, 2),
):
    """Raise the same ``MemoryError`` on every rank if the layout of any rank cannot fit
    its GPU, before any index.

    The need is a lower bound (see ``estimate_layout_bytes``), so a layout that fits is
    never refused. The message names the bytes, the buffer budget, a smaller budget that
    fits by the bound if one above the floor does, and the smallest rank count that
    fits, or says that none does. ``rescale(budget)`` gives the scratch and the
    transpose round bytes that a budget implies.
    """

    def local():
        figures = estimate_layout_bytes(
            placement,
            num_orbitals,
            classes,
            scratch_bytes,
            comm.Get_rank(),
            comm.Get_size(),
            transpose_bytes,
            *plane_counts,
        )

        free = free_device_bytes()
        smaller = None
        if (
            rescale is not None
            and figures["fixed"] + figures["scaled"] <= free - DEVICE_RESERVE_BYTES
        ):
            smaller = buffer_budget_bytes
        elif rescale is not None:

            def need_at(budget):
                scratch, transpose = rescale(budget)
                at = estimate_layout_bytes(
                    placement,
                    num_orbitals,
                    classes,
                    scratch,
                    comm.Get_rank(),
                    comm.Get_size(),
                    transpose,
                    *plane_counts,
                )

                return at["fixed"] + at["scaled"]

            smaller = _smaller_budget(
                need_at, free - DEVICE_RESERVE_BYTES, buffer_budget_bytes
            )

        return figures, free, smaller

    figures, free, smaller = run_on_every_rank(comm, "GPU memory estimate", local)
    table = comm.allgather((figures["fixed"], figures["scaled"], free))
    gathered = comm.allgather(smaller)
    named = None if None in gathered else min(gathered)
    need = figures["fixed"] + figures["scaled"]
    available = free - DEVICE_RESERVE_BYTES
    error = None
    if need > available:
        ranks = _named_ranks(table, comm.Get_size())
        worst = min(range(len(table)), key=lambda r: table[r][2] - table[r][0])
        advice = (
            f"use at least {ranks} ranks (estimate)"
            if ranks is not None
            else f"no rank count fits: on rank {worst} the pair tables, scratch and "
            "transpose buffers alone need "
            f"{_size(table[worst][0])} and "
            f"{_size(max(table[worst][2] - DEVICE_RESERVE_BYTES, 0))} is free"
        )
        error = (
            f"needs {_size(need)} of GPU memory (pair tables "
            f"{_size(figures['tables'])}, "
            f"scratch {_size(figures['scratch'])}, transposes "
            f"{_size(figures['transposes'])}, strings "
            f"and vectors {_size(figures['scaled'])}) before the finder indexes, which "
            "are not counted yet, "
            f"{_size(max(available, 0))} is "
            f"available{_budget_note(buffer_budget_bytes, named)}; "
            f"{advice} or free GPU memory"
        )
    raise_on_every_rank(comm, error, MemoryError, "GPU memory check")


def check_index_memory(
    comm,
    placement,
    num_orbitals,
    classes,
    scratch_bytes,
    transpose_bytes,
    uploads,
    counts,
    buffer_budget_bytes=None,
    plane_counts=(2, 2),
):
    """Raise the same ``MemoryError`` on every rank if the finders of any rank do not
    fit, before the first upload.

    Args:
        uploads: One dict per finder of this rank, the result of
            ``CliqueFinder.upload_bytes`` of its built index.
        counts: One number per finder, the result of ``CliqueFinder.count_bytes``.

    The finders are built one after another and each holds its count arrays while it
    counts. The need is the lower bound of ``estimate_layout_bytes`` plus the most that
    the uploads so far and one count hold. The message names the bytes of the bitmaps
    and of each parent table class.
    """

    def local():
        figures = estimate_layout_bytes(
            placement,
            num_orbitals,
            classes,
            scratch_bytes,
            comm.Get_rank(),
            comm.Get_size(),
            transpose_bytes,
            *plane_counts,
        )

        return figures, free_device_bytes()

    figures, free = run_on_every_rank(comm, "GPU memory estimate", local)
    named = {}
    for parts in uploads:
        for name, size in parts.items():
            named[name] = named.get(name, 0) + size
    index = sum(named.values())
    held, most = 0, 0
    for parts, count in zip(uploads, counts):
        held += sum(parts.values())
        most = max(most, held + count)
    table = comm.allgather((figures["fixed"], figures["scaled"] + most, free))
    need = figures["fixed"] + figures["scaled"] + most
    available = free - DEVICE_RESERVE_BYTES
    error = None
    if need > available:
        ranks = _named_ranks(table, comm.Get_size())
        advice = (
            f"use at least {ranks} ranks (estimate)"
            if ranks is not None
            else "no rank count fits"
        )
        by_name = ", ".join(
            f"{'bitmaps' if name == 'bitmaps' else f'class {name}'} {_size(size)}"
            for name, size in named.items()
        )
        error = (
            f"needs {_size(need)} of GPU memory (pair tables "
            f"{_size(figures['tables'])}, scratch "
            f"{_size(figures['scratch'])}, transposes {_size(figures['transposes'])}, "
            "strings and vectors "
            f"{_size(figures['scaled'])}, finder indexes {_size(index)}: {by_name}, "
            "and "
            f"{_size((most - index))} more while the cliques are counted), "
            f"{_size(max(available, 0))} is "
            f"available{_budget_note(buffer_budget_bytes)}; "
            f"{advice} or free GPU memory"
        )
    raise_on_every_rank(comm, error, MemoryError, "GPU memory check")


def _bitmap_transient_bytes(num_lines, num_dets, num_words):
    """Return the pool bytes one ``build_chunk_bitmaps`` call holds above what it
    returns.

    The call holds six int64 vectors of the lines. The determinant stage adds the
    caller's int64 copy of the ids and six 8-byte vectors of the determinants. The word
    stage keeps four 8-byte vectors and one 4-byte vector of the determinants and adds
    56 bytes for each word. The returned words and line starts are counted by their own
    terms.
    """
    determinants = max(56 * num_dets, 44 * num_dets + 56 * num_words)

    return 40 * num_lines + determinants - 8 * num_words


def mixed_build_bytes(
    schedule,
    plan,
    parents,
    num_lines,
    extent,
    num_ids,
    in_place,
    weights_rows,
    workspace_bytes=0,
):
    """Return the device bytes, by name, that the mixed class allocates after its
    schedule, from host values.

    Args:
        schedule: The ``Schedule`` of the rank.
        plan: The ``ChunkPlan`` of the rank.
        parents: The ``UnionParents`` of the alpha strings; the rank's mixed parent
            table holds those of ``plan``.
        num_lines: The lines the chunk cliques address (the size of the line list
            ``lam``).
        extent: The largest beta id of each line.
        num_ids: The beta ids of the rank (the size of the sink and of the id vector).
        in_place: Whether the chunk cliques address the own rows of ``x`` in place.
        weights_rows: The rows of the timing vectors of the weight measurement, 0 on a
            rank that does not time.
        workspace_bytes: The bytes the shared workspace already holds.
    """
    largest = int(schedule.chunk_dets.max(initial=0))
    most, most_in = message_totals(schedule)
    wanted = 8 * (4 * largest + max(most, 1) + max(most_in, 1))
    terms = {"buffers": max(0, wanted - workspace_bytes)}
    owned = np.asarray(plan.owned_parents, dtype=np.int64)
    members = int((parents.first[owned + 1] - parents.first[owned]).sum())
    terms["finder"] = 10 * members + 12 * int(owned.size) + 16 if owned.size else 0
    terms["count_arrays"] = 24 * int(owned.size)
    terms["own_lines"] = 8 * int(num_lines)
    terms["ids_sink"] = 24 * int(num_ids)
    terms["ranges"] = 16 * (
        sum(int(a.size) for a in schedule.own_starts) + message_ranges(schedule)
    )
    words, transient, pointers = 0, 0, 0
    if plan.owned_parents.size:
        for chunk in range(plan.num_chunks):
            lines = plan.chunk_lines(chunk)[0]
            if not in_place:
                lines = np.concatenate((lines, plan.chunk_own_lines(chunk)))
            line_words = (np.asarray(extent)[lines] + 63) // 64
            size = int((line_words + (line_words + SPAN_WORDS - 1) // SPAN_WORDS).sum())
            words += size
            transient = max(
                transient,
                _bitmap_transient_bytes(
                    int(lines.size), int(schedule.chunk_dets[chunk]), size
                ),
            )
            pointers += 8 * int(num_lines)
    terms["chunk_bitmaps"] = 8 * words
    terms["chunk_pointers"] = pointers
    terms["bitmap_transient"] = transient
    terms["weights"] = 16 * int(weights_rows)

    return terms


def check_mixed_memory(
    comm,
    workspace,
    schedule,
    plan,
    parents,
    num_lines,
    extent,
    num_ids,
    in_place,
    weights_rows,
    buffer_budget_bytes=None,
):
    """Raise the same ``MemoryError`` on every rank if the mixed class does not fit,
    before it allocates.

    The need is the sum of ``mixed_build_bytes``. The message names the largest messages
    of the rank, which may exceed one chunk when the lists are skewed.
    """

    def local():
        terms = mixed_build_bytes(
            schedule,
            plan,
            parents,
            num_lines,
            extent,
            num_ids,
            in_place,
            weights_rows,
            0 if workspace is None else workspace.nbytes,
        )

        return sum(terms.values()), free_device_bytes(), message_totals(schedule)

    need, free, (most, most_in) = run_on_every_rank(
        comm, "mixed GPU memory estimate", local
    )
    available = free - DEVICE_RESERVE_BYTES
    error = None
    if need > available:
        error = (
            f"the mixed messages need {_size(8 * int(most))} to send and "
            f"{_size(8 * int(most_in))} to "
            f"receive in one round, {_size(need)} of GPU memory in all, "
            f"{_size(max(available, 0))} is "
            f"available{_budget_note(buffer_budget_bytes)}; use more ranks or free GPU "
            "memory"
        )
    raise_on_every_rank(comm, error, MemoryError, "mixed GPU memory check")
