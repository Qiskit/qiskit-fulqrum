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

"""The GPU-memory refusal of the line layouts: one agreed error, before the memory is
allocated."""

import gc
import threading

import numpy as np
import pytest

from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.test.full_strs_cases import make_case
from fulqrum.test.gpu_support import requires_gpu

GIB = 2**30
DRIVER_PAGE_BYTES = 2 << 20


def _settled_own_bytes():
    """Return the device bytes of this process after the pool has returned its cached
    blocks, or None.

    The figure comes from the driver per process, so it sees native allocations and
    ignores other processes.
    """
    import cupy  # noqa: PLC0415

    gc.collect()
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.cuda.Device().synchronize()
    try:
        import ctypes  # noqa: PLC0415
        import os  # noqa: PLC0415

        class Info(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("used", ctypes.c_ulonglong),
                ("gpu", ctypes.c_uint),
                ("compute", ctypes.c_uint),
            ]

        lib = ctypes.CDLL("libnvidia-ml.so.1")
        handle = ctypes.c_void_p()
        count = ctypes.c_uint(64)
        infos = (Info * 64)()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(
            cupy.cuda.Device().id, ctypes.byref(handle)
        ):
            return None
        if lib.nvmlDeviceGetComputeRunningProcesses_v3(
            handle, ctypes.byref(count), infos
        ):
            return None
    except OSError:
        return None
    for k in range(count.value):
        if infos[k].pid == os.getpid():
            return int(infos[k].used)

    return None


def _build(op, keys, ranks, expect_error):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    parts = np.array_split(keys, ranks)
    pool = cupy.get_default_memory_pool()

    def body(comm):
        cupy.cuda.Device(0).use()
        before = pool.total_bytes()
        try:
            FullStrsGPUHamiltonian(
                op, parts[comm.Get_rank()], comm=comm, engine="general"
            )
        except Exception as error:  # noqa: BLE001
            return type(error).__name__, str(error), pool.total_bytes() - before

        return None, None, 0

    results = run_ranks(LocalComm.create(ranks, timeout=120.0), body)
    if expect_error:
        assert all(name is not None for name, _, _ in results), results

    return results


@requires_gpu
def test_a_layout_whose_tables_do_not_fit_raises_one_agreed_error_before_any_allocation(
    monkeypatch,
):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + (1 << 20),
    )
    op, keys = make_case("half_filled")
    own_before = _settled_own_bytes()
    results = _build(op, keys, 2, True)
    own_after = _settled_own_bytes()

    assert {name for name, _, _ in results} == {"MemoryError"}
    assert results[0][1] == results[1][1]
    assert "GPU memory check failed" in results[0][1]
    assert "rank 0" in results[0][1] and "rank 1" in results[0][1]
    assert "no rank count fits" in results[0][1]
    assert "the buffer budget is 768.0 MiB (buffer_budget_bytes)" in results[0][1]
    assert all(grown == 0 for _, _, grown in results)
    if own_before is not None and own_after is not None:
        assert abs(own_after - own_before) <= DRIVER_PAGE_BYTES


@requires_gpu
def test_the_refusal_names_the_smallest_rank_count_that_fits(monkeypatch):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    figures = {
        "fixed": 1 << 20,
        "scaled": 4 * GIB,
        "tables": 1 << 20,
        "scratch": 0,
        "transposes": 0,
    }
    monkeypatch.setattr(
        memory_estimate, "estimate_layout_bytes", lambda *args, **kwargs: dict(figures)
    )
    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + 3 * GIB // 2,
    )
    op, keys = make_case("half_filled")
    results = _build(op, keys, 2, True)

    assert "at least 6 ranks" in results[0][1]
    assert results[0][1] == results[1][1]


@requires_gpu
def test_an_estimate_that_fails_on_one_rank_raises_one_agreed_error_and_does_not_hang(
    monkeypatch,
):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    calls = []
    lock = threading.Lock()
    real = memory_estimate.estimate_layout_bytes

    def estimate(*args, **kwargs):
        with lock:
            calls.append(1)
            first = len(calls) == 1
        if first:
            raise ZeroDivisionError("model edge case")

        return real(*args, **kwargs)

    monkeypatch.setattr(memory_estimate, "estimate_layout_bytes", estimate)
    op, keys = make_case("half_filled")
    results = _build(op, keys, 2, True)

    assert results[0][1] == results[1][1]
    assert "GPU memory estimate failed" in results[0][1]
    assert "model edge case" in results[0][1]


def _record_index_check(monkeypatch):
    """Wrap the exact index check so that it records its need and whether a finder was
    already built."""
    from fulqrum.gpu.full_strs import (  # noqa: PLC0415
        cliques,
        lines_layout,
        memory_estimate,
    )

    seen = {"finders_before": 0, "built": 0, "need": {}, "bound": {}}
    real_check = memory_estimate.check_index_memory
    real_init = cliques.CliqueFinder.__init__

    def init(self, *args, **kwargs):
        seen["built"] += 1
        real_init(self, *args, **kwargs)

    def check(
        comm,
        placement,
        num_orbitals,
        classes,
        scratch_bytes,
        transpose_bytes,
        uploads,
        counts,
        *rest,
    ):
        seen["finders_before"] += seen["built"]
        figures = memory_estimate.estimate_layout_bytes(
            placement,
            num_orbitals,
            classes,
            scratch_bytes,
            comm.Get_rank(),
            comm.Get_size(),
            transpose_bytes,
            *rest[1],
        )
        seen["bound"][comm.Get_rank()] = figures["fixed"] + figures["scaled"]
        held, most = 0, 0
        for part, count in zip(uploads, counts):
            held += sum(part.values())
            most = max(most, held + count)
        seen["need"][comm.Get_rank()] = seen["bound"][comm.Get_rank()] + most

        return real_check(
            comm,
            placement,
            num_orbitals,
            classes,
            scratch_bytes,
            transpose_bytes,
            uploads,
            counts,
            *rest,
        )

    monkeypatch.setattr(lines_layout, "check_index_memory", check)
    monkeypatch.setattr(cliques.CliqueFinder, "__init__", init)

    return seen


@requires_gpu
@pytest.mark.parametrize("ranks", [1, 2])
def test_the_index_check_refuses_at_nine_tenths_of_the_need_before_any_finder_is_built(
    ranks, monkeypatch
):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    seen = _record_index_check(monkeypatch)
    op, keys = make_case("half_filled")
    assert all(name is None for name, _, _ in _build(op, keys, ranks, False))
    rank = max(seen["need"], key=seen["need"].get)
    bound, need = seen["bound"][rank], seen["need"][rank]
    assert seen["finders_before"] == 0 and need > bound
    seen["built"] = 0

    # The bound alone fits; nine tenths of the exact index bytes on top of it do not.
    free = memory_estimate.DEVICE_RESERVE_BYTES + bound + int(0.9 * (need - bound))
    monkeypatch.setattr(memory_estimate, "free_device_bytes", lambda: free)
    results = _build(op, keys, ranks, True)

    assert {name for name, _, _ in results} == {"MemoryError"}
    assert "finder indexes" in results[0][1] and "class 0" in results[0][1]
    assert "the buffer budget is 768.0 MiB (buffer_budget_bytes)" in results[0][1]
    assert seen["finders_before"] == 0


@requires_gpu
def test_the_index_check_passes_at_the_exact_need(monkeypatch):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415

    seen = _record_index_check(monkeypatch)
    op, keys = make_case("half_filled")
    _build(op, keys, 1, False)
    need = seen["need"][0]
    monkeypatch.setattr(
        memory_estimate,
        "free_device_bytes",
        lambda: memory_estimate.DEVICE_RESERVE_BYTES + need,
    )

    assert all(name is None for name, _, _ in _build(op, keys, 1, False))


@pytest.mark.parametrize(
    ("uploads", "counts", "most"),
    [
        ([{"bitmaps": 1000}, {"bitmaps": 2000}], [300, 5000], 8000),
        ([{"bitmaps": 1000}, {"bitmaps": 2000}], [9000, 100], 10000),
    ],
)
def test_the_index_check_holds_the_uploads_so_far_and_the_largest_count(
    uploads, counts, most, monkeypatch
):
    from fulqrum.gpu.full_strs import memory_estimate  # noqa: PLC0415
    from fulqrum.gpu.full_strs.memory_estimate import (
        check_index_memory,
        estimate_layout_bytes,
    )  # noqa: PLC0415

    placement = _placement([[5, 3, 2], [1, 4, 6]], [[1, 1, 1], [7, 0, 2]])
    arguments = (placement, 4, ("alpha", "beta"), 1000, 3 * 8 * 100)

    def check(free):
        monkeypatch.setattr(memory_estimate, "free_device_bytes", lambda: free)

        def body(comm):
            check_index_memory(comm, *arguments, uploads, counts)

        return run_ranks(LocalComm.create(1, timeout=60.0), body)

    figures = estimate_layout_bytes(*arguments[:3], 1000, 0, 1, 3 * 8 * 100)
    need = figures["fixed"] + figures["scaled"] + most
    check(memory_estimate.DEVICE_RESERVE_BYTES + need)
    with pytest.raises(MemoryError, match="while the cliques are counted"):
        check(memory_estimate.DEVICE_RESERVE_BYTES + need - 1)


@requires_gpu
@pytest.mark.parametrize("skew", ["send", "receive"])
def test_mixed_messages_that_do_not_fit_are_refused_before_the_mixed_class_allocates(
    skew, monkeypatch
):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import memory_estimate, mixed_chunks  # noqa: PLC0415

    big = 1 << 31
    monkeypatch.setattr(
        memory_estimate,
        "message_totals",
        lambda schedule: (big, 1) if skew == "send" else (1, big),
    )
    pool = cupy.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    start = pool.used_bytes()
    seen = {}
    real = mixed_chunks.check_mixed_memory

    def watched(comm, *args):
        rank = comm.Get_rank()
        seen[rank] = [pool.used_bytes()]
        try:
            real(comm, *args)
        finally:
            seen[rank].append(pool.used_bytes())

    monkeypatch.setattr(mixed_chunks, "check_mixed_memory", watched)
    made = []
    real_finder = mixed_chunks.CliqueFinder

    def counting_finder(*args, **kwargs):
        made.append(1)

        return real_finder(*args, **kwargs)

    monkeypatch.setattr(mixed_chunks, "CliqueFinder", counting_finder)
    op, keys = make_case("half_filled")
    own_before = _settled_own_bytes()
    results = _build(op, keys, 2, True)

    assert {name for name, _, _ in results} == {"MemoryError"}
    assert results[0][1] == results[1][1]
    assert "mixed GPU memory check failed" in results[0][1]
    assert "the mixed messages need" in results[0][1]
    assert "the buffer budget is 768.0 MiB (buffer_budget_bytes)" in results[0][1]
    for before, after in seen.values():
        assert before == after
    assert made == []
    seen.clear()
    del results
    gc.collect()
    pool.free_all_blocks()

    assert pool.used_bytes() == start
    own_after = _settled_own_bytes()
    if own_before is not None and own_after is not None:
        assert abs(own_after - own_before) <= DRIVER_PAGE_BYTES


@requires_gpu
@pytest.mark.parametrize("ranks", [2, 4])
def test_the_host_message_totals_equal_the_totals_of_the_exchange_that_allocates_them(
    ranks,
):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415
    from fulqrum.gpu.full_strs.chunk_exchange import message_totals  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        mixed = FullStrsGPUHamiltonian(
            op, parts[comm.Get_rank()], comm=comm, engine="general"
        )._layout.mixed
        sends = [m["send_total"] for m in mixed.exchange._messages]
        receives = [m["recv_total"] for m in mixed.exchange._messages]

        return message_totals(mixed.schedule), (
            max(sends, default=0),
            max(receives, default=0),
        )

    for got, want in run_ranks(LocalComm.create(ranks, timeout=120.0), body):
        assert got == want

    assert (
        max(
            max(got)
            for got, _ in run_ranks(LocalComm.create(ranks, timeout=120.0), body)
        )
        > 0
    )


def _placement(send_counts, recv_counts):
    from types import SimpleNamespace  # noqa: PLC0415

    def rows(alpha, beta, pairs):
        dets = np.array([(a << 32) | b for a, b in pairs], dtype=np.uint64)

        return SimpleNamespace(
            alpha_strings=np.arange(alpha), beta_strings=np.arange(beta), dets=dets
        )

    strings = (
        np.array([[3], [5], [6]], dtype=np.uint64),
        np.array([[3], [5], [6]], dtype=np.uint64),
    )
    plan = SimpleNamespace(
        send_counts=np.array(send_counts), recv_counts=np.array(recv_counts)
    )

    return SimpleNamespace(
        strings=strings,
        rows_alpha_line=rows(3, 2, [(0, 0), (1, 0), (1, 1), (2, 1)]),
        rows_beta_line=rows(2, 3, [(0, 0), (0, 1), (1, 2)]),
        blocks_beta_line=[rows(2, 3, [(0, 0), (0, 1), (1, 2)])],
        plan=plan,
    )


@pytest.mark.parametrize(
    "doubles_planes,mixed_planes", [(1, 1), (1, 2), (2, 1), (2, 2)]
)
def test_the_table_term_counts_the_planes_in_exact_bytes(doubles_planes, mixed_planes):
    from fulqrum.gpu.full_strs.memory_estimate import (  # noqa: PLC0415
        estimate_layout_bytes,
    )

    placement = _placement([[5, 3, 2], [1, 4, 6]], [[1, 1, 1], [7, 0, 2]])
    m = 4
    pairs = m * (m - 1) // 2

    def tables(classes):
        return estimate_layout_bytes(
            placement, m, classes, 1000, 0, 3, 3 * 8 * 100, doubles_planes, mixed_planes
        )["tables"]

    singles = 8 * 2 * pairs * (1 + 2 * m)
    assert tables(("alpha", "beta", "mixed")) == singles + 8 * pairs * pairs * (
        doubles_planes + mixed_planes
    )
    assert tables(("alpha", "beta")) == singles + 8 * pairs * pairs * doubles_planes


def test_the_estimate_counts_each_term_in_exact_bytes():
    from fulqrum.gpu.full_strs.memory_estimate import (  # noqa: PLC0415
        estimate_layout_bytes,
    )

    counts = [[5, 3, 2], [1, 4, 6]]
    placement = _placement(counts, [[1, 1, 1], [7, 0, 2]])
    m = 4
    pairs = m * (m - 1) // 2
    tables = 8 * (2 * pairs * (1 + 2 * m) + 2 * pairs * pairs)

    def estimate(classes, transpose_bytes):
        return estimate_layout_bytes(
            placement, m, classes, 1000, rank=0, size=3, transpose_bytes=transpose_bytes
        )

    wide = estimate(("alpha", "beta"), 3 * 8 * 100)
    narrow = estimate(("alpha", "beta"), 3 * 8 * 5)
    beta_only = estimate(("beta",), 3 * 8 * 100)

    assert wide["tables"] == tables
    assert wide["strings"] == 8 * (3 + 2) + 8 * (2 + 3)
    # The bound leaves the finder indexes out; the exact check counts them from the
    # built indexes.
    assert "index" not in wide
    assert wide["scaled"] == 80 + 16 * 3 + 8 * 4
    assert wide["transposes"] == 8 * (10 + 2 * 10)
    assert narrow["transposes"] == 8 * (6 + 2 * 6)
    assert beta_only["transposes"] == 0
    assert wide["fixed"] == tables + 1000 + wide["transposes"]


def _schedule_and_plan():
    from types import SimpleNamespace  # noqa: PLC0415

    piece = SimpleNamespace(
        chunk=0,
        last_piece=True,
        recv_peers=[1],
        recv_counts=[3],
        recv_offsets=[0],
        send_peers=[1],
        send_counts=[4],
        send_starts=[np.array([0, 10])],
        send_lengths=[np.array([2, 2])],
    )
    schedule = SimpleNamespace(
        rounds=[piece],
        num_chunks=1,
        chunk_dets=np.array([6]),
        own_starts=[np.array([0, 5, 9])],
    )
    plan = SimpleNamespace(
        owned_parents=np.array([0, 2]),
        num_chunks=1,
        chunk_lines=lambda chunk: (np.array([0, 1]), None, None),
        chunk_own_lines=lambda chunk: np.array([2]),
    )

    return schedule, plan


def _parents():
    from types import SimpleNamespace  # noqa: PLC0415

    return SimpleNamespace(first=np.array([0, 2, 5, 9]))


def test_the_mixed_estimate_counts_each_term_in_exact_bytes():
    from fulqrum.gpu.full_strs.memory_estimate import mixed_build_bytes  # noqa: PLC0415

    schedule, plan = _schedule_and_plan()
    extent = np.array([64, 200, 130])
    terms = mixed_build_bytes(
        schedule, plan, _parents(), 3, extent, 5, True, 9, workspace_bytes=100
    )

    assert terms == {
        "buffers": 8 * (4 * 6 + 4 + 4) - 100,
        "finder": 10 * 6 + 12 * 2 + 16,
        "count_arrays": 24 * 2,
        "own_lines": 8 * 3,
        "ids_sink": 24 * 5,
        "ranges": 16 * (3 + 4),
        "chunk_bitmaps": 8 * (2 + 5),
        "chunk_pointers": 8 * 3,
        "bitmap_transient": 40 * 2 + 44 * 6 + 56 * 7 - 8 * 7,
        "weights": 16 * 9,
    }
    outside = mixed_build_bytes(schedule, plan, _parents(), 3, extent, 5, False, 0)

    assert outside["chunk_bitmaps"] == 8 * (2 + 5 + 3 + 1)
    assert outside["weights"] == 0
@requires_gpu
@pytest.mark.parametrize(
    ("num_lines", "dets_per_line", "extent"),
    [
        (1000, 50, 2000),
        (4000, 20, 40000),
        (200, 3000, 4096),
        (50, 20000, 60000),
        (2000, 300, 640),
    ],
)
def test_the_bitmap_transient_equals_the_pool_peak_of_the_chunk_bitmap_build(
    num_lines, dets_per_line, extent
):
    import cupy  # noqa: PLC0415
    from cupy.cuda import memory_hook  # noqa: PLC0415

    from fulqrum.gpu.full_strs.chunk_bitmaps import (  # noqa: PLC0415
        SPAN_WORDS,
        build_chunk_bitmaps,
    )
    from fulqrum.gpu.full_strs.memory_estimate import (  # noqa: PLC0415
        _bitmap_transient_bytes,
    )

    class Peak(memory_hook.MemoryHook):
        name = "peak"

        def __init__(self):
            self.live, self.peak, self.sizes = 0, 0, {}

        def malloc_postprocess(self, **kwargs):
            self.live += kwargs["mem_size"]
            self.sizes[kwargs["mem_ptr"]] = kwargs["mem_size"]
            self.peak = max(self.peak, self.live)

        def free_postprocess(self, **kwargs):
            self.live -= self.sizes.pop(kwargs["mem_ptr"], 0)

    rng = np.random.default_rng(1)
    line_dets = np.full(num_lines, dets_per_line, dtype=np.int64)
    line_words = np.full(num_lines, (extent + 63) // 64, dtype=np.int64)
    ids = np.concatenate(
        [
            np.sort(rng.choice(extent, dets_per_line, replace=False))
            for _ in range(num_lines)
        ]
    )
    caller_copy = cupy.asarray(ids.astype(np.int32)).astype(np.int64)
    cupy.get_default_memory_pool().free_all_blocks()
    hook = Peak()
    with hook:
        words, line_start = build_chunk_bitmaps(caller_copy, line_dets, line_words)
        cupy.cuda.Device().synchronize()
    spans = (line_words + SPAN_WORDS - 1) // SPAN_WORDS
    num_words = int((line_words + spans).sum())
    returned = words.nbytes + line_start.nbytes
    num_dets = int(line_dets.sum())
    modelled = (
        _bitmap_transient_bytes(num_lines, num_dets, num_words)
        + returned
        - 8 * num_dets
    )

    # The pool rounds each of its blocks up to 512 bytes; the build makes under 64 of
    # them.
    assert modelled + 64 * 512 >= hook.peak
    assert modelled <= hook.peak + (1 << 16)



def test_the_rank_count_has_a_closed_form_without_a_cap():
    from fulqrum.gpu.full_strs.memory_estimate import (  # noqa: PLC0415
        DEVICE_RESERVE_BYTES,
        _named_ranks,
    )

    free = DEVICE_RESERVE_BYTES + 100
    # room 90 bytes after the fixed 10: size 8, scaled 90 * 5000 / 8 per rank needs
    # ceil(8 * scaled / 90) ranks.
    assert _named_ranks([(10, 90 * 5000 // 8, free)], 8) == 5000
    assert _named_ranks([(10, 0, free)], 8) == 9
    assert (
        _named_ranks([(10, 90 * 5000 // 8, free), (10, 90 * 9000 // 8, free)], 8)
        == 9000
    )
    assert _named_ranks([(10, 1, free), (100, 1, free)], 8) is None
    assert _named_ranks([(10, 1, free)], 5000) == 5001
