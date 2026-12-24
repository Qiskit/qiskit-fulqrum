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

"""GPU tests of the line layouts (engine="general")."""

import threading

import numpy as np
import pytest

from fulqrum import FermionicOperator
from fulqrum.gpu.distributed.local_comm import LocalComm, run_ranks
from fulqrum.test.cpu_oracle import cpu_matvec, relative_difference
from fulqrum.test.full_strs_cases import (
    WIDE_CASES,
    dense_parent_case,
    full_parent_case,
    hermitian_operator,
    make_case,
    many_beta_case,
)
from fulqrum.test.gpu_support import requires_gpu
from fulqrum.test.second_quantization import (
    reference_matvec,
    reference_opposite_spin_rdm2,
    reference_same_spin_rdms,
)
from fulqrum.test.test_full_strs_lines import NUM_ORBITALS, make_keys


def oracle_matvec(op, keys, values):
    """Return ``(keys, y)`` of the CPU Hamiltonian on the list, for the vector ``values``."""
    x = np.array([values[tuple(row)] for row in keys])

    return keys, cpu_matvec(op, keys, x)


def lines_matvec(op, keys, values, ranks, options=None, accounting=None):
    """Return the ``(keys, y, diagonal)`` of all ranks of engine='general', joined.

    ``accounting``, a list, receives the ``accounting`` of every rank.
    """
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op,
            parts[comm.Get_rank()],
            comm=comm,
            engine="general",
            _options={"lines_classes": ("alpha", "beta"), **(options or {})},
        )
        assert ham.engine == "general"
        own = ham.keys
        x = np.array([values[tuple(row)] for row in own])
        y = ham.matvec(x)
        cupy.cuda.Device().synchronize()
        return own, y, ham.diag_local, ham.accounting

    results = run_ranks(LocalComm.create(ranks, timeout=60.0), body)
    if accounting is not None:
        accounting.extend(r[3] for r in results)

    return (
        np.concatenate([r[0] for r in results]),
        np.concatenate([r[1] for r in results]),
        np.concatenate([r[2] for r in results]),
    )


def lines_rdms(op, keys, values, ranks, options=None, rank=1, accounting=None):
    """Return the RDMs of every rank of engine='general' for the vector ``values``; the ranks must agree.

    With ``rank=1`` the result is ``(gamma_a, gamma_b)``; with ``rank=2`` it is
    ``((gamma_a, gamma_b), (G_aa, G_ab, G_bb))``. ``accounting``, a list, receives
    ``(rank, accounting)`` of every rank.
    """
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], ranks)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op, parts[comm.Get_rank()], comm=comm, engine="general", _options=options
        )
        x = np.array([values[tuple(row)] for row in ham.keys])
        if accounting is not None:
            accounting.append((comm.Get_rank(), ham.accounting))
        if rank == -2:
            from fulqrum.gpu.full_strs.rdm import _lines_sums, _same_spin  # noqa: PLC0415

            raw = _lines_sums(ham, x, 2, opposite=False)
            m = int(ham.num_orbitals)
            gamma_a, block_a = _same_spin(raw, "alpha", m)
            gamma_b, block_b = _same_spin(raw, "beta", m)

            return (gamma_a, gamma_b), (block_a, block_b)

        return ham.compute_rdms(x, rank=rank)

    results = run_ranks(LocalComm.create(ranks, timeout=120.0), body)
    for other in results[1:]:
        for got, want in zip(_flat(other), _flat(results[0])):
            assert np.array_equal(got, want)

    return results[0]


def _flat(result):
    out = []
    for part in result:
        out.extend(part if isinstance(part, tuple) else [part])

    return out


def by_key(keys, y):
    return {tuple(row): value for row, value in zip(keys, y)}


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 3])
@pytest.mark.parametrize("case", ["half_filled", "unequal_spins", WIDE_CASES[0]])
def test_the_same_spin_classes_equal_the_cpu_hamiltonian(case, ranks):
    op, keys = make_case(case, mixed=False)
    rng = np.random.default_rng(11)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    got_keys, got, _ = lines_matvec(op, keys, values, ranks)
    assert len(got_keys) == len(want_keys)
    expected = by_key(want_keys, want)
    actual = by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    error = max(abs(actual[k] - expected[k]) for k in expected)
    assert error <= 1e-12 * np.abs(want).max()


@requires_gpu
@pytest.mark.gpu
def test_serialized_transposes_give_the_same_result():
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(12)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    first = lines_matvec(op, keys, values, 2)
    second = lines_matvec(op, keys, values, 2, {"overlap_transposes": False})
    expected = by_key(first[0], first[1])
    actual = by_key(second[0], second[1])
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * max(
        abs(v) for v in expected.values()
    )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 3])
@pytest.mark.parametrize("budget", [None, 40_000])
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("stored", [False, True])
def test_the_full_operator_equals_the_cpu_hamiltonian(ranks, budget, in_place, stored):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(14)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    options = {"lines_classes": None, "lines_own_in_place": in_place, "lines_stored_diagonal": stored}
    if budget is not None:
        options["lines_chunk_bytes"] = budget
    got_keys, got, _ = lines_matvec(op, keys, values, ranks, options)
    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(want).max()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    "option", [{"lines_host_build_bytes": 4096}, {"lines_host_build_partition": False}]
)
def test_the_host_build_budget_does_not_change_y(ranks, option):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(18)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    base = {"lines_classes": None}
    want_keys, want, _ = lines_matvec(op, keys, values, ranks, base)
    got_keys, got, _ = lines_matvec(op, keys, values, ranks, {**base, **option})

    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert (
        max(abs(actual[k] - expected[k]) for k in expected)
        <= 1e-14 * np.abs(want).max()
    )


@requires_gpu
@pytest.mark.gpu
def test_a_host_build_budget_below_the_smallest_is_refused_with_the_figure():
    op, keys = make_case("half_filled")
    with pytest.raises(ValueError, match="smallest workable budget, [0-9]+ bytes"):
        single_rank_hamiltonian(
            op, keys, {"lines_classes": None, "lines_host_build_bytes": 1}
        )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2])
def test_every_mixed_write_kernel_mode_gives_the_same_y(ranks):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(16)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    results = {}
    for mode in ("auto", "timed", "thread", "warp"):
        figures = []
        options = {"lines_classes": None, "lines_write_kernel": mode}
        got_keys, got, _ = lines_matvec(op, keys, values, ranks, options, figures)
        results[mode] = by_key(got_keys, got)
        choices = [f["mixed"]["write_kernel"] for f in figures]
        if mode == "timed":
            assert all(choices)
            assert all(c["warp"] in (0, 1) and c["thread_ms"] > 0 for f in choices for c in f.values())
        else:
            assert not any(choices)
    scale = max(abs(v) for v in results["auto"].values())
    for mode in ("timed", "thread", "warp"):
        assert results[mode].keys() == results["auto"].keys()
        assert max(abs(results[mode][k] - results["auto"][k]) for k in results["auto"]) <= 1e-15 * scale


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("smallest_timed", [1, 1 << 62])
@pytest.mark.parametrize("forced, rule", [("thread", 0.0), ("warp", 1e18)])
def test_a_forced_mixed_write_kernel_overrides_the_rule_and_the_timing(
    forced, rule, smallest_timed, monkeypatch
):
    from fulqrum.gpu.full_strs import cliques  # noqa: PLC0415

    seen = []
    write = cliques.CliqueFinder._write

    def spy(self, batch, values, stream):
        write(self, batch, values, stream)
        if batch.cls == cliques.MIXED:
            seen.append(values["write_warp"])

    monkeypatch.setattr(cliques.CliqueFinder, "_write", spy)
    monkeypatch.setattr(cliques, "WARP_WRITE_MEMBERS_PER_CLIQUE", rule)
    monkeypatch.setattr(cliques, "MIN_TIMED_MEMBERS", smallest_timed)
    op, keys = make_case("half_filled")
    values = {tuple(row): 1.0 for row in keys}
    lines_matvec(
        op, keys, values, 1, {"lines_classes": None, "lines_write_kernel": forced}
    )
    assert seen
    assert set(seen) == {int(forced == "warp")}


@requires_gpu
@pytest.mark.gpu
def test_two_builds_in_one_process_do_not_share_the_write_kernel_choices(monkeypatch):
    from fulqrum.gpu.full_strs import cliques  # noqa: PLC0415

    timed = []
    time_write = cliques.CliqueFinder._time_write

    def spy(self, *args):
        timed.append(1)

        return time_write(self, *args)

    monkeypatch.setattr(cliques.CliqueFinder, "_time_write", spy)
    op, keys = make_case("half_filled")
    values = {tuple(row): 1.0 for row in keys}
    counts = []
    for _ in range(2):
        timed.clear()
        lines_matvec(
            op, keys, values, 1, {"lines_classes": None, "lines_write_kernel": "timed"}
        )
        counts.append(len(timed))
    assert counts[0] > 0
    assert counts[1] == counts[0]


@requires_gpu
@pytest.mark.gpu
def test_the_accounting_and_device_byte_figures_have_the_documented_names():
    op, keys = make_case("half_filled")
    ham = single_rank_hamiltonian(op, keys)
    ham.matvec(np.ones(ham.n_local))
    figures = ham.accounting
    assert set(figures) == {
        "blocks",
        "buffer_budget_bytes",
        "build_seconds",
        "device_bytes",
        "doubles_planes",
        "exchange_bytes",
        "min_free_device_bytes",
        "mixed",
        "mixed_planes",
        "own_rows",
        "partner_strings_held",
        "peak_host_rss_bytes",
        "peers",
        "pinned_pool_bytes",
        "pinned_pool_bytes_held",
        "pinned_pool_planned_bytes",
        "pinned_pool_reference_bytes",
        "strings_held",
        "transpose_rounds",
    }
    for name in ("own_rows", "strings_held", "partner_strings_held"):
        assert set(figures[name]) == {"alpha_line", "beta_line"}
    for name in ("exchange_bytes", "peers"):
        assert set(figures[name]) == {"alpha_to_beta", "beta_to_alpha"}
    assert set(figures["device_bytes"]) == {
        "bitmaps",
        "counters",
        "index",
        "mixed",
        "parent_tables",
        "scratch",
        "strings",
        "tables_and_diagonal",
        "transposes",
        "workspace",
    }
    assert set(figures["mixed"]["write_kernel"]) == set()
    assert {"owned_parents", "weights_seconds", "write_kernel"} <= set(figures["mixed"])
    assert set(ham._layout.mixed.device_bytes()) == {
        "chunk_bitmaps",
        "counters",
        "exchange",
        "finder_bitmaps",
        "parent_table",
        "parent_table_classes",
    }


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "option, message",
    [
        ({"lines_write_kernel": "fast"}, "lines_write_kernel must be one of"),
        ({"lines_key_cap": 1.2}, "unknown options: lines_key_cap"),
        ({"lines_balance_keys": True}, "unknown options: lines_balance_keys"),
    ],
)
def test_an_unknown_option_or_write_kernel_is_refused(option, message):
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    with pytest.raises(ValueError, match=message):
        FullStrsGPUHamiltonian(op, keys, engine="general", _options=option)


@requires_gpu
@pytest.mark.gpu
def test_the_measured_mixed_weights_give_the_oracle_matvec_on_two_ranks():
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(23)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    figures = []
    got_keys, got, _ = lines_matvec(
        op, keys, values, 2, {"lines_classes": None}, figures
    )
    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert (
        max(abs(actual[k] - expected[k]) for k in expected)
        <= 1e-12 * np.abs(want).max()
    )
    weights = [f["mixed"]["weights_seconds"] for f in figures]
    assert weights[0] == weights[1]
    assert np.isfinite(weights[0]).all() and (np.asarray(weights[0]) > 0).any()
    assert figures[0]["mixed"]["chunks"] > 0


@requires_gpu
@pytest.mark.gpu
def test_the_measured_mixed_weights_give_the_reference_rdms_on_two_ranks():
    op, keys = make_case("half_filled")
    values = {
        tuple(row): v
        for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))
    }
    (want_a, want_b), (want_aa, want_ab, want_bb) = _reference_rdms(
        "half_filled", keys, values, 10
    )
    figures = []
    (got_a, got_b), (got_aa, got_ab, got_bb) = lines_rdms(
        op, keys, values, 2, rank=2, accounting=figures
    )
    scale = max(np.abs(want_aa).max(), np.abs(want_a).max())
    for got, want in (
        (got_a, want_a),
        (got_b, want_b),
        (got_aa, want_aa),
        (got_ab, want_ab),
        (got_bb, want_bb),
    ):
        assert np.abs(got - want).max() <= 1e-12 * scale
    by_rank = {rank: figure["mixed"] for rank, figure in figures}
    assert (
        np.isfinite(by_rank[0]["weights_seconds"]).all()
        and (np.asarray(by_rank[0]["weights_seconds"]) > 0).any()
    )
    assert by_rank[0]["chunks"] > 0


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 3, 4])
@pytest.mark.parametrize("budget", [40_000, 8_000])
def test_the_chunk_plans_give_the_same_y(ranks, budget):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(17)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    results, figures = {}, {}
    for plan in ("bytes", "cap", "equal"):
        figures[plan] = []
        options = {"lines_classes": None, "lines_chunk_bytes": budget, "lines_chunk_plan": plan}
        got_keys, got, _ = lines_matvec(op, keys, values, ranks, options, figures[plan])
        results[plan] = by_key(got_keys, got)
    scale = max(abs(v) for v in results["bytes"].values())
    for plan in ("cap", "equal"):
        assert results["bytes"].keys() == results[plan].keys()
        assert max(abs(results[plan][k] - results["bytes"][k]) for k in results["bytes"]) <= 1e-12 * scale
    for plan in ("bytes", "cap", "equal"):
        mixed = [f["mixed"] for f in figures[plan]]
        assert all(m["chunk_plan"] == plan for m in mixed)
        assert all(m["predicted_own_seconds"] <= m["predicted_lockstep_seconds"] + 1e-12 for m in mixed)
    assert len({f["mixed"]["equal_chunks"] for f in figures["equal"]}) == 1
    assert figures["equal"][0]["mixed"]["equal_chunks"] >= 1
    caps = {f["mixed"]["cap_seconds"] for f in figures["cap"]}
    assert len(caps) == 1 and None not in caps


STREAM_POSITIONS = {
    "launch_find_cliques": 1,
    "launch_write_cliques": 1,
    "launch_multiply_cliques": 5,
    "launch_diagonal": 4,
}


class StreamFuzz:
    """Delays random stream operations with spin kernels, so that a missing stream wait shows up as a wrong y."""

    def __init__(self, seed, max_cycles=3_000_000):
        import cupy  # noqa: PLC0415

        self._spin = cupy.RawKernel(
            r"""
            extern "C" __global__ void spin(long long cycles) {
                long long start = clock64();
                while (clock64() - start < cycles) {}
            }
            """,
            "spin",
        )
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._busy = threading.local()
        self._max_cycles = max_cycles
        self._undo = []
        self.keep = []
        self.spins = 0

    def delay(self, stream):
        import cupy  # noqa: PLC0415

        with self._lock:
            cycles = int(self._rng.integers(0, self._max_cycles)) if self._rng.random() < 0.6 else 0
        if cycles and not getattr(self._busy, "flag", False):
            self.spins += 1
            self._busy.flag = True
            try:
                with stream if stream is not None else cupy.cuda.get_current_stream():
                    self._spin((1,), (1,), (cycles,))
            finally:
                self._busy.flag = False

    def __enter__(self):
        import cupy  # noqa: PLC0415

        from fulqrum.gpu.full_strs import kernel_launch  # noqa: PLC0415

        fuzz = self
        enter, record = cupy.cuda.Stream.__enter__, cupy.cuda.Stream.record

        def delayed_enter(stream):
            fuzz.delay(stream)

            return enter(stream)

        def delayed_record(stream, event=None):
            fuzz.delay(stream)

            return record(stream, event)

        cupy.cuda.Stream.__enter__, cupy.cuda.Stream.record = delayed_enter, delayed_record
        self._undo.append(lambda: setattr(cupy.cuda.Stream, "__enter__", enter))
        self._undo.append(lambda: setattr(cupy.cuda.Stream, "record", record))
        import cupyx  # noqa: PLC0415

        scatter_add = cupyx.scatter_add

        def delayed_scatter_add(*args, **kwargs):
            fuzz.delay(cupy.cuda.get_current_stream())

            return scatter_add(*args, **kwargs)

        cupyx.scatter_add = delayed_scatter_add
        self._undo.append(lambda: setattr(cupyx, "scatter_add", scatter_add))
        from fulqrum.gpu.distributed.backends.inproc import _InProcessBackend  # noqa: PLC0415

        exchange = _InProcessBackend.grouped_sendrecv_device

        def delayed_exchange(backend, *args, stream=None, **kwargs):
            fuzz.delay(stream)
            result = exchange(backend, *args, stream=stream, **kwargs)
            fuzz.delay(stream)

            return result

        receive = _InProcessBackend._receive

        def streamed_receive(comm, source, recv, count, stream):
            snapshot = comm.take(source)
            count = int(snapshot.size) if count is None else int(count)
            target = stream if stream is not None else cupy.cuda.Stream.null
            fuzz.delay(target)
            if count:
                recv.data.copy_from_device_async(snapshot.data, snapshot.nbytes, stream=target)
            fuzz.keep.append(snapshot)

        _InProcessBackend._receive = staticmethod(streamed_receive)
        self._undo.append(lambda: setattr(_InProcessBackend, "_receive", staticmethod(receive)))
        _InProcessBackend.grouped_sendrecv_device = delayed_exchange
        self._undo.append(lambda: setattr(_InProcessBackend, "grouped_sendrecv_device", exchange))
        for name, position in STREAM_POSITIONS.items():
            original = getattr(kernel_launch, name)

            def delayed(*args, _original=original, _position=position, **kwargs):
                fuzz.delay(cupy.cuda.ExternalStream(args[_position]))

                return _original(*args, **kwargs)

            setattr(kernel_launch, name, delayed)
            self._undo.append(lambda name=name, original=original: setattr(kernel_launch, name, original))

        return self

    def __exit__(self, *exc):
        import cupy  # noqa: PLC0415

        cupy.cuda.Device().synchronize()
        for undo in reversed(self._undo):
            undo()
        self.keep.clear()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 3])
def test_random_stream_delays_do_not_change_y(ranks):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(31)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    expected = by_key(want_keys, want)
    scale = np.abs(want).max()
    for seed in range(10):
        with StreamFuzz(seed) as fuzz:
            got_keys, got, _ = lines_matvec(op, keys, values, ranks, {"lines_classes": None, "lines_chunk_bytes": 4096})
        actual = by_key(got_keys, got)
        assert fuzz.spins > 0
        assert actual.keys() == expected.keys()
        assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * scale, f"seed {seed}"


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [("alpha", "beta"), None])
@pytest.mark.parametrize("blocks", [1, 2])
@pytest.mark.parametrize("ranks", [1, 2])
def test_a_long_delay_on_the_exchange_stream_does_not_change_y(
    monkeypatch, classes, blocks, ranks
):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import transposes  # noqa: PLC0415

    spin = cupy.RawKernel(
        r"""
        extern "C" __global__ void spin(long long cycles) {
            long long start = clock64();
            while (clock64() - start < cycles) {}
        }
        """,
        "spin",
    )
    to_alpha_line = transposes.Transposes.to_alpha_line

    def delayed_to_alpha_line(self, *args, **kwargs):
        with self.stream:
            spin((1,), (1,), (200_000_000,))

        return to_alpha_line(self, *args, **kwargs)

    def delayed_before(kernel):
        def delayed(*args, **kwargs):
            spin((1,), (1,), (200_000_000,))

            return kernel(*args, **kwargs)

        return delayed

    op, keys = make_case("half_filled")
    rng = np.random.default_rng(31)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    options = {"lines_classes": classes, "lines_blocks": blocks}
    expected_keys, expected_y, _ = lines_matvec(op, keys, values, ranks, options)
    monkeypatch.setattr(transposes.Transposes, "to_alpha_line", delayed_to_alpha_line)
    monkeypatch.setattr(
        transposes, "_add_kernel", delayed_before(transposes._add_kernel)
    )
    monkeypatch.setattr(
        transposes,
        "_add_through_kernel",
        delayed_before(transposes._add_through_kernel),
    )
    got_keys, got_y, _ = lines_matvec(op, keys, values, ranks, options)
    expected = by_key(expected_keys, expected_y)
    actual = by_key(got_keys, got_y)
    assert actual.keys() == expected.keys()
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(expected_y).max()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [4, 5])
def test_random_stream_delays_do_not_change_y_with_many_transpose_rounds(ranks):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(37)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    expected = by_key(want_keys, want)
    scale = np.abs(want).max()
    options = {"lines_classes": None, "lines_transpose_bytes": 3 * 256, "lines_blocks": 2}
    for seed in range(10):
        accounting = []
        with StreamFuzz(seed, max_cycles=20_000_000) as fuzz:
            got_keys, got, _ = lines_matvec(op, keys, values, ranks, options, accounting)
        actual = by_key(got_keys, got)
        assert fuzz.spins > 0
        assert accounting[0]["transpose_rounds"] > 1
        assert actual.keys() == expected.keys()
        assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * scale, f"seed {seed}"


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("cap", [0, 1.05])
def test_the_parent_owner_cap_gives_the_same_y(ranks, cap):
    op, keys = make_case("half_filled")
    rng = np.random.default_rng(21)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    got_keys, got, _ = lines_matvec(op, keys, values, ranks, {"lines_classes": None, "lines_parent_cap": cap})
    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(want).max()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4, 8])
@pytest.mark.parametrize("budget", [None, 15000])
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("transpose_bytes, blocks", [(None, 1), (400, 1), (400, 3), (None, 2)])
def test_the_full_operator_at_up_to_eight_ranks(ranks, budget, in_place, transpose_bytes, blocks):
    op, keys = small_list_with_many_strings()
    rng = np.random.default_rng(15)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    options = {"lines_classes": None, "lines_own_in_place": in_place}
    if budget is not None:
        options["lines_chunk_bytes"] = budget
    if transpose_bytes is not None:
        options["lines_transpose_bytes"] = transpose_bytes
    options["lines_blocks"] = blocks
    figures = []
    got_keys, got, _ = lines_matvec(op, keys, values, ranks, options, accounting=figures)
    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(want).max()
    if budget is not None:
        assert max(f["mixed"]["global_chunks"] for f in figures) > 1
    if transpose_bytes is not None and ranks > 2:
        assert all(f["transpose_rounds"] > 1 for f in figures)
    assert all(f["blocks"] == blocks for f in figures)
    assert sum(f["mixed"]["sent_bytes"] for f in figures) == sum(f["mixed"]["received_bytes"] for f in figures)
    for f in figures:
        owned = f["device_bytes"]["mixed"]
        # The beta tables and beta_parents belong to the alpha-line layout; the mixed finder holds the alpha parent
        # table only.
        assert owned["finder_bitmaps"] == 0
        assert owned["parent_table_classes"] in ([], [0])
        if in_place:
            assert f["mixed"]["own_copy_bytes"] == 0
        assert owned["chunk_bitmaps"] > 0 or f["mixed"]["owned_parents"] == 0


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_balanced_parents_give_the_same_result_and_no_more_imbalance(
    ranks, monkeypatch
):
    from fulqrum.gpu.full_strs.mixed_chunks import MixedChunks  # noqa: PLC0415

    # Timed weights are noise at this size; the fallback weights of the counts make the check exact.
    monkeypatch.setattr(MixedChunks, "_measured_weights", lambda self: np.zeros(3))
    op, keys = small_list_with_many_strings()
    rng = np.random.default_rng(16)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    runs = {}
    for balance in (False, True):
        figures = []
        options = {"lines_classes": None, "lines_balance_parents": balance, "lines_chunk_bytes": 60_000}
        runs[balance] = (lines_matvec(op, keys, values, ranks, options, accounting=figures), figures)
    off, on = (by_key(runs[b][0][0], runs[b][0][1]) for b in (False, True))
    assert max(abs(on[k] - off[k]) for k in off) <= 1e-12 * max(abs(v) for v in off.values())
    work = {b: np.array([f["mixed"]["pairs"] + 8 * f["mixed"]["members"] for f in runs[b][1]]) for b in runs}
    assert work[True].sum() == work[False].sum()
    assert work[True].max() <= work[False].max()
    assert all(f["mixed"]["provisional"] is None for f in runs[False][1])
    assert all(f["mixed"]["provisional"]["pairs"] >= 0 for f in runs[True][1])


def small_list_with_many_strings(mixed=True):
    """Return an operator and keys with 495 alpha and 495 beta strings, enough for 8 ranks."""
    op = hermitian_operator(NUM_ORBITALS, 5, mixed=mixed)
    return op, make_keys(6_000, 21)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
def test_the_same_spin_classes_equal_the_cpu_hamiltonian_at_up_to_eight_ranks(ranks):
    op, keys = small_list_with_many_strings(mixed=False)
    rng = np.random.default_rng(13)
    values = {tuple(row): v for row, v in zip(keys, rng.normal(size=len(keys)))}
    want_keys, want = oracle_matvec(op, keys, values)
    got_keys, got, _ = lines_matvec(op, keys, values, ranks)
    expected, actual = by_key(want_keys, want), by_key(got_keys, got)
    assert actual.keys() == expected.keys()
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(want).max()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4])
def test_counted_exchange_bytes_equal_the_rows_that_move(ranks):
    op, keys = small_list_with_many_strings()
    values = {tuple(row): 1.0 for row in keys}
    figures = []
    lines_matvec(op, keys, values, ranks, accounting=figures)
    assert (
        sum(f["own_rows"]["alpha_line"] for f in figures)
        == sum(f["own_rows"]["beta_line"] for f in figures)
        == len(keys)
    )
    for direction in ("alpha_to_beta", "beta_to_alpha"):
        assert sum(f["exchange_bytes"][direction]["sent"] for f in figures) == sum(
            f["exchange_bytes"][direction]["received"] for f in figures
        )
    # A row moves unless its alpha line and its beta line are owned by the same rank.
    moved = sum(f["exchange_bytes"]["alpha_to_beta"]["sent"] for f in figures) // 8
    assert 0 < moved < len(keys)
    for f in figures:
        assert f["device_bytes"]["workspace"] > 0 and f["min_free_device_bytes"] > 0
        assert f["peers"]["alpha_to_beta"]["out"] <= ranks - 1


def test_an_index_without_strings_is_refused():
    from fulqrum.gpu.full_strs.host_words import host_module  # noqa: PLC0415

    empty = (np.zeros((0, 1), dtype=np.uint64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError, match="string"):
        host_module(1).BitmapIndex(empty, empty, 4, None, None)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2])
def test_the_finders_share_one_scratch_and_a_small_budget_gives_the_same_y(ranks):
    op, keys = small_list_with_many_strings()
    values = {tuple(row): float(i % 7) - 3.0 for i, row in enumerate(keys)}
    figures = []
    k_ref, y_ref, _ = lines_matvec(op, keys, values, ranks, accounting=figures)
    small = []
    k_small, y_small, _ = lines_matvec(op, keys, values, ranks, options={"scratch_bytes": 1 << 16}, accounting=small)
    expected, actual = by_key(k_ref, y_ref), by_key(k_small, y_small)
    assert max(abs(actual[k] - expected[k]) for k in expected) <= 1e-12 * np.abs(y_ref).max()
    for f, g in zip(figures, small):
        parts = f["device_bytes"]
        assert parts["scratch"] > 0
        assert (
            parts["index"]
            == parts["scratch"]
            + parts["bitmaps"]
            + sum(parts["parent_tables"].values())
            + parts["counters"]
        )
        assert (
            set(parts["parent_tables"]) == {0, 1, 2, 3}
            if ranks == 1
            else set(parts["parent_tables"]) <= {0, 1, 2, 3}
        )
        assert g["device_bytes"]["scratch"] <= parts["scratch"]


def exchange_case(size, budget, send_budget, seed=11):
    """Run the chunk exchange on simulated ranks and return the owners, the counts and the per-rank results."""
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.chunk_exchange import ChunkExchange  # noqa: PLC0415
    from fulqrum.gpu.full_strs.chunk_plan import plan_chunks  # noqa: PLC0415
    from fulqrum.gpu.full_strs.lines import line_owners  # noqa: PLC0415
    from fulqrum.gpu.full_strs.parent_owners import (  # noqa: PLC0415
        most_dets_owners,
        union_parents,
    )
    from fulqrum.gpu.full_strs.rounds import build_schedule  # noqa: PLC0415
    from fulqrum.test.test_full_strs_parent_owners import (  # noqa: PLC0415
        NUM_ORBITALS,
        strings_and_counts,
    )

    strings, counts = strings_and_counts(seed)
    owners, _ = line_owners(strings, counts, size, NUM_ORBITALS, order="given")
    parents = union_parents(strings, counts, NUM_ORBITALS)
    parent_owner = most_dets_owners(parents, owners, counts, size)
    start = np.zeros(len(counts), dtype=np.int64)
    for rank in range(size):
        mine = np.flatnonzero(owners == rank)
        start[mine] = np.cumsum(counts[mine]) - counts[mine]

    def value(s, i):
        return float(s * 1000 + i)

    def body(comm):
        cupy.cuda.Device(0).use()
        rank = comm.Get_rank()
        plan = plan_chunks(parents, parent_owner, rank, owners, counts, budget, hard_limit=10**9)
        schedule = build_schedule(comm, plan, start, counts, send_budget, record_bytes=8)
        mine = np.flatnonzero(owners == rank)
        x_alpha_line = cupy.asarray(np.array([value(s, i) for s in mine for i in range(counts[s])]))
        y_alpha_line = cupy.zeros(x_alpha_line.size)
        stream = cupy.cuda.Stream(non_blocking=True)
        compute = cupy.cuda.Stream(non_blocking=True)
        exchange = ChunkExchange(comm, schedule, stream, compute)
        seen = {}

        def consume(chunk, x_chunk, y_chunk, on):
            seen[chunk] = cupy.asnumpy(x_chunk)
            y_chunk[:] = 2.0 * x_chunk

        exchange.run(x_alpha_line, y_alpha_line, consume)

        return plan, schedule, seen, cupy.asnumpy(y_alpha_line), mine, exchange

    results = run_ranks(LocalComm.create(size, timeout=300.0), body)

    return owners, counts, value, results


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("send_budget", [None, 8 * 40])
@pytest.mark.parametrize("size", [2, 3, 4])
def test_the_chunk_exchange_delivers_x_and_returns_y_partials(size, send_budget):
    owners, counts, value, results = exchange_case(size, 12 * 150, send_budget)
    requested = np.zeros(len(counts), dtype=np.int64)
    for plan, *_ in results:
        for chunk in range(plan.num_chunks):
            requested[plan.chunk_lines(chunk)[0]] += 1
    for plan, schedule, seen, y_alpha_line, mine, exchange in results:
        for chunk in range(plan.num_chunks):
            lines = np.concatenate((plan.chunk_lines(chunk)[0], plan.chunk_own_lines(chunk)))
            want = np.array([value(s, i) for s in lines for i in range(counts[s])])
            assert np.array_equal(seen[chunk], want)
        own_chunks = np.zeros(len(counts), dtype=np.int64)
        for chunk in range(plan.num_chunks):
            own_chunks[plan.chunk_own_lines(chunk)] += 1
        expected = np.array(
            [2.0 * value(s, i) * (requested[s] + own_chunks[s]) for s in mine for i in range(counts[s])]
        )
        assert np.allclose(y_alpha_line, expected)
        assert exchange.device_bytes() > 0
    assert sum(r[5].sent_bytes.sum() for r in results) == sum(r[5].received_bytes.sum() for r in results)
    assert len({r[0].num_chunks for r in results}) > 1 or size == 2
    if send_budget is not None:
        assert int(results[0][1].pieces.max()) > 1


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("num_betas", [40, 300])
def test_chunk_bitmaps_equal_the_words_of_a_bitmap_index(num_betas):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.chunk_bitmaps import build_chunk_bitmaps  # noqa: PLC0415
    from fulqrum.gpu.full_strs.host_words import host_module  # noqa: PLC0415

    rng = np.random.default_rng(num_betas)
    num_alphas = 12
    present = rng.random((num_alphas, num_betas)) < 0.3
    present[:, -1] |= rng.random(num_alphas) < 0.5
    counts = present.sum(axis=1).astype(np.int64)
    extent = np.array([row.nonzero()[0].max() + 1 if row.any() else 0 for row in present])
    alpha_strings = np.arange(num_alphas, dtype=np.uint64).reshape(-1, 1)
    beta_strings = np.arange(num_betas, dtype=np.uint64).reshape(-1, 1)
    host = host_module(1)
    beta_counts = present.sum(axis=0).astype(np.int64)
    beta_bits = np.array([col.nonzero()[0].max() + 1 if col.any() else 0 for col in present.T], dtype=np.int64)
    index = host.BitmapIndex(
        (alpha_strings, counts, extent.astype(np.int64)), (beta_strings, beta_counts, beta_bits), 8, None, None
    )
    dets = np.array([(a << 32) | b for a in range(num_alphas) for b in range(num_betas) if present[a, b]], dtype=np.uint64)
    index.add_dets(dets)
    index.finish()
    views = index.bitmap_views()
    world_start = views["alpha_start"]
    world_words = views["alpha_words"]

    order = rng.permutation(num_alphas)[:7]
    order = order[counts[order] > 0]
    ids = np.concatenate([np.flatnonzero(present[a]) for a in order])
    line_words = (extent[order] + 63) // 64
    words, starts = build_chunk_bitmaps(cupy.asarray(ids), counts[order], line_words)
    got = cupy.asnumpy(words)
    starts = cupy.asnumpy(starts)
    base = np.concatenate(([0], np.cumsum(counts[order])[:-1]))
    for k, a in enumerate(order):
        size = line_words[k] + (line_words[k] + 6) // 7
        mine = got[starts[k] : starts[k] + size]
        theirs = world_words[world_start[a] : world_start[a] + size]
        low = np.uint64(0xFFFFFFFF)
        prefix = np.arange(size) % 8 == 0
        assert np.array_equal(mine[~prefix], theirs[~prefix])
        assert np.array_equal(mine[prefix] & low, (theirs[prefix] & low) - (theirs[0] & low) + np.uint64(base[k]))


def open_mpi_has_cuda(ompi_info):
    """True if the Open MPI behind `ompi_info` was built with CUDA support."""
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run([ompi_info, "--parsable", "--all"], capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return False

    return "mpi_built_with_cuda_support:value:true" in out


@requires_gpu
@pytest.mark.gpu
def test_an_error_on_one_rank_inside_the_chunk_exchange_ends_the_job():
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import time  # noqa: PLC0415

    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    if mpirun is None:
        pytest.skip("needs mpirun")
    if not open_mpi_has_cuda(os.path.join(os.path.dirname(mpirun), "ompi_info")):
        pytest.skip("needs an Open MPI built with CUDA support")
    env = dict(os.environ, FQ_DIST_BACKEND="cuda_mpi", OMPI_MCA_opal_cuda_support="true")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(os.path.dirname(__file__))), env.get("PYTHONPATH")]))
    probe = os.path.join(os.path.dirname(__file__), "lines_abort_probe.py")
    started = time.time()
    done = subprocess.run(
        [mpirun, "-n", "2", "--oversubscribe", sys.executable, probe], env=env, capture_output=True, text=True, timeout=180, check=False
    )
    assert done.returncode != 0
    assert time.time() - started < 120
    assert "injected failure on rank 1" in done.stderr
    assert "Aborting the MPI job" in done.stderr
    assert "the build returned" not in done.stdout


def test_an_error_on_one_rank_ends_the_job_with_a_host_communicator():
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import time  # noqa: PLC0415

    pytest.importorskip("mpi4py")
    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    if mpirun is None:
        pytest.skip("needs mpirun")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(os.path.dirname(__file__))), env.get("PYTHONPATH")]))
    probe = os.path.join(os.path.dirname(__file__), "rank_abort_host_probe.py")
    started = time.time()
    done = subprocess.run(
        [mpirun, "-n", "2", "--oversubscribe", sys.executable, probe], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode != 0
    assert time.time() - started < 60
    assert "injected failure on rank 1" in done.stderr
    assert "Aborting the MPI job" in done.stderr
    assert "the step returned" not in done.stdout


@requires_gpu
@pytest.mark.parametrize("ipc", ["0", "1"])
def test_two_host_mpi_ranks_equal_the_cpu_hamiltonian(ipc):
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    pytest.importorskip("mpi4py")
    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    if mpirun is None:
        pytest.skip("needs mpirun")
    env = dict(os.environ, FQ_DIST_BACKEND="host_mpi", FQ_HOST_MPI_USE_CUDA_IPC=ipc)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(os.path.dirname(__file__))), env.get("PYTHONPATH")]))
    probe = os.path.join(os.path.dirname(__file__), "host_mpi_probe.py")
    done = subprocess.run(
        [mpirun, "-n", "2", "--oversubscribe", sys.executable, probe, "small"], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    figures = json.loads([line for line in done.stdout.splitlines() if line.startswith("{")][-1])
    if ipc == "0":
        assert figures["ipc"].startswith("ipc off (FQ_HOST_MPI_USE_CUDA_IPC is off")
    elif figures["devices"] == 1:
        assert "share a GPU" in figures["ipc"]
    else:
        assert figures["ipc"].startswith("ipc on"), figures["ipc"]
    assert figures["difference"] <= 1e-12
    assert figures["rdm_difference"] <= 1e-12
    assert all(rounds >= 1 for rounds in figures["transpose_rounds"])
    assert all(count > 1 for count in figures["global_chunks"])
    assert all(0 < size <= 8 << 30 for size in figures["pinned_pool_bytes"])
    from fulqrum.gpu.distributed.backends.host_mpi import SLOTS  # noqa: PLC0415

    for planned, held, reference, largest, budget in zip(
        figures["pinned_pool_planned_bytes"],
        figures["pinned_pool_bytes_held"],
        figures["pinned_pool_reference_bytes"],
        figures["largest_round_message_bytes"],
        figures["buffer_budget_bytes"],
    ):
        assert 0 < held <= planned
        assert reference > 0
        assert held <= reference + SLOTS * largest
        assert budget == 768 << 20


@requires_gpu
def test_a_list_with_a_hub_string_is_refused_on_every_host_mpi_rank():
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    pytest.importorskip("mpi4py")
    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    if mpirun is None:
        pytest.skip("needs mpirun")
    env = dict(os.environ, FQ_DIST_BACKEND="host_mpi")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(os.path.dirname(__file__))), env.get("PYTHONPATH")]))
    probe = os.path.join(os.path.dirname(__file__), "host_mpi_probe.py")
    done = subprocess.run(
        [mpirun, "-n", "2", "--oversubscribe", sys.executable, probe, "hub"], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    messages = [json.loads(line)["message"] for line in done.stdout.splitlines() if line.startswith("{")]
    assert len(messages) == 2
    assert messages[0] == messages[1]
    assert "determinants, more than" in messages[0] and "allowed for 2 ranks" in messages[0]


def single_rank_hamiltonian(op, keys, options=None):
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    return FullStrsGPUHamiltonian(
        op, keys, comm=LocalComm.create(1)[0], engine="general", _options=options
    )


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("classes", [None, ("alpha", "beta")])
def test_the_line_layouts_refuse_the_intersection_kind_for_alpha(classes):
    op, keys = make_case("half_filled")
    options = {"alpha_kind": "intersection", "lines_classes": classes}
    with pytest.raises(ValueError, match="alpha kind 'union', got 'intersection'"):
        single_rank_hamiltonian(op, keys, options)
    for kind in (None, "union"):
        ham = single_rank_hamiltonian(op, keys, {"alpha_kind": kind, "lines_classes": classes})
        assert ham.n_local == len(keys)


def oracle_difference(op, ham, norb, seed):
    x = np.random.default_rng(seed).normal(size=ham.n_local)

    return relative_difference(ham.matvec(x), cpu_matvec(op, np.array(ham.keys), x))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("blocks", [None, 4])
@pytest.mark.parametrize(
    "electrons, orbitals", [((1, 1), 4), ((2, 1), 4), ((1, 1), 3), ((2, 0), 4), ((4, 4), 4), ((1, 3), 4)]
)
def test_one_rank_runs_a_list_with_fewer_than_eight_strings_per_spin(electrons, orbitals, blocks):
    import itertools  # noqa: PLC0415

    from fulqrum.test.test_full_strs_coefficients import random_operator  # noqa: PLC0415

    strings = [
        [sum(1 << k for k in combo) for combo in itertools.combinations(range(orbitals), count)] for count in electrons
    ]
    assert max(len(spin) for spin in strings) < 8
    keys = np.array([(a, b) for a in strings[0] for b in strings[1]], dtype=np.uint64)
    op = random_operator(orbitals, 5)
    ham = single_rank_hamiltonian(op, keys, {} if blocks is None else {"lines_blocks": blocks})
    assert ham.engine == "general" and ham.n_local == len(keys)
    assert oracle_difference(op, ham, orbitals, 3) <= 1e-12


@requires_gpu
@pytest.mark.gpu
def test_the_build_logs_each_stage_and_a_second_build_has_little_fixed_cost(caplog):
    import logging  # noqa: PLC0415
    import time  # noqa: PLC0415

    from fulqrum.test.test_full_strs_coefficients import random_operator  # noqa: PLC0415

    keys = np.array([(a, b) for a in (0b0011, 0b0101, 0b1001, 0b0110) for b in (0b0011, 0b0101, 0b1100)], dtype=np.uint64)
    op = random_operator(4, 6)
    single_rank_hamiltonian(op, keys)
    with caplog.at_level(logging.INFO):
        started = time.perf_counter()
        ham = single_rank_hamiltonian(op, keys)
        elapsed = time.perf_counter() - started
    assert elapsed <= 2.0
    stages = [record.getMessage() for record in caplog.records if "lines build stages" in record.getMessage()]
    assert len(stages) == 1
    for name in ("place=", "host_tables=", "cliques=", "pair_tables=", "diagonal=", "transposes=", "mixed="):
        assert name in stages[0]
    assert set(ham.accounting["build_seconds"]) == {"host_tables", "cliques", "diagonal", "pair_tables", "transposes", "mixed"}


DENSE_CASES = {
    "narrow": (lambda: dense_parent_case(36, 10, 12), 36, 32),
    "alpha_34_strings": (lambda: dense_parent_case(100, 33, 12), 100, 64),
    "alpha_71_strings": (lambda: dense_parent_case(100, 70, 40), 100, 128),
    "alpha_65_strings": (lambda: dense_parent_case(128, 64, 40), 128, 128),
    "alpha_128_strings": (full_parent_case, 128, 128),
    "beta_128_strings": (many_beta_case, 128, 128),
}


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("name", list(DENSE_CASES))
def test_one_rank_runs_cliques_of_up_to_128_strings(name):
    build, orbitals, mask_bits = DENSE_CASES[name]
    op, keys = build()
    ham = single_rank_hamiltonian(op, keys)
    assert ham._layout.mixed.finder.mask_bits == mask_bits
    assert ham.accounting["mixed"]["pairs"] > 0
    if name == "beta_128_strings":
        assert max(np.unique(keys[:, 0], return_counts=True)[1]) >= 128
    assert oracle_difference(op, ham, orbitals, 4) <= 1e-12


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4])
def test_ranks_run_cliques_of_71_alpha_strings(ranks):
    op, keys = dense_parent_case(100, 70, 40, parents=3)
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(8).normal(size=len(keys)))}
    accounting = []
    got_keys, got, _ = lines_matvec(op, keys, values, ranks, {"lines_classes": None}, accounting)
    assert sum(1 for figures in accounting if figures["mixed"]["members"] > 0) > 1
    assert sum(1 for figures in accounting if figures["mixed"]["mask_bits"] == 128) > 1
    x = np.array([values[tuple(row)] for row in got_keys])
    assert relative_difference(got, cpu_matvec(op, got_keys, x)) <= 1e-12


@requires_gpu
@pytest.mark.gpu
def test_two_ranks_run_cliques_of_up_to_64_alpha_strings():
    op, keys = dense_parent_case(100, 40, 40, parents=3)
    x_all = np.random.default_rng(9).normal(size=len(keys))
    values = {tuple(row): v for row, v in zip(keys, x_all)}
    accounting = []
    options = {"lines_classes": None}
    got_keys, got, _ = lines_matvec(op, keys, values, 2, options, accounting)
    assert [figures["mixed"]["mask_bits"] for figures in accounting] == [64, 64]
    assert all(figures["mixed"]["members"] > 0 for figures in accounting)
    x = np.array([values[tuple(row)] for row in got_keys])
    assert relative_difference(got, cpu_matvec(op, got_keys, x)) <= 1e-12


@requires_gpu
@pytest.mark.gpu
def test_y_does_not_depend_on_the_number_of_ranks():
    op, keys = small_list_with_many_strings()
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(23).normal(size=len(keys)))}
    options = {"lines_classes": None, "lines_chunk_bytes": 20_000, "lines_blocks": 2, "lines_transpose_bytes": 3 * 256}

    def solve(ranks):
        figures = []
        got_keys, got, _ = lines_matvec(op, keys, values, ranks, options, figures)
        order = np.lexsort(got_keys.T)

        return got[order], figures

    first, figures = solve(1)
    second, _ = solve(1)
    scale = np.abs(first).max()
    self_difference = np.abs(first - second).max()
    epsilon = np.finfo(np.float64).eps
    for ranks in (2, 4, 8):
        y, figures = solve(ranks)
        difference = np.abs(y - first).max()
        assert difference <= min(1e-15 * scale, max(3 * self_difference, 4 * epsilon * scale))
        assert all(f["mixed"]["global_chunks"] > 1 for f in figures)
        assert all(f["blocks"] == 2 for f in figures)
        if ranks >= 4:
            assert all(f["transpose_rounds"] > 1 for f in figures), [f["transpose_rounds"] for f in figures]
        if ranks == 8:
            assert sum(1 for f in figures if f["mixed"]["owned_parents"] > 0) > 1


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("name", ["one_word", "two_word"])
def test_one_rank_equals_the_second_quantization_reference(name):
    from fulqrum.test.test_second_quantization_reference import one_word_list, two_word_list  # noqa: PLC0415

    orbitals, terms, keys = one_word_list() if name == "one_word" else two_word_list()
    op = FermionicOperator(2 * orbitals, terms).extended_jw_transformation()
    ham = single_rank_hamiltonian(op, keys)
    x = np.random.default_rng(5).normal(size=ham.n_local)
    got = ham.matvec(x)
    assert relative_difference(got, reference_matvec(terms, np.array(ham.keys), x, orbitals)) <= 1e-12


FIXED_WEIGHTS = (1.0, 8.0, 0.0)
_REFERENCES = {}


def _reference_rdms(case, keys, values, orbitals):
    if case not in _REFERENCES:
        x = np.array([values[tuple(row)] for row in keys])
        gammas, blocks = reference_same_spin_rdms(keys, x, orbitals)
        _REFERENCES[case] = (gammas, (blocks[0], reference_opposite_spin_rdm2(keys, x, orbitals), blocks[1]))

    return _REFERENCES[case]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "case, ranks, classes",
    [
        ("half_filled", 1, None),
        ("half_filled", 2, None),
        ("half_filled", 4, None),
        ("unequal_spins", 1, None),
        ("unequal_spins", 2, None),
        ("half_filled_72", 1, None),
        ("half_filled_72", 2, None),
        ("half_filled", 1, ("alpha", "beta")),
        ("half_filled", 2, ("alpha", "beta")),
    ],
)
def test_the_rdms_equal_the_second_quantization_reference(case, ranks, classes):
    op, keys = make_case(case)
    orbitals = 72 if case.endswith("_72") else NUM_ORBITALS_OF[case]
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))}
    (want_a, want_b), (want_aa, want_ab, want_bb) = _reference_rdms(case, keys, values, orbitals)
    options = {"lines_mixed_weights": FIXED_WEIGHTS}
    if classes is not None:
        options["lines_classes"] = classes
    scale = max(np.abs(want_aa).max(), np.abs(want_a).max())
    if classes is None:
        (got_a, got_b), (got_aa, got_ab, got_bb) = lines_rdms(op, keys, values, ranks, options, rank=2)
        pairs = ((got_a, want_a), (got_b, want_b), (got_aa, want_aa), (got_ab, want_ab), (got_bb, want_bb))
    else:
        (got_a, got_b), (got_aa, got_bb) = lines_rdms(op, keys, values, ranks, options, rank=-2)
        pairs = ((got_a, want_a), (got_b, want_b), (got_aa, want_aa), (got_bb, want_bb))
    for got, want in pairs:
        assert np.abs(got - want).max() <= 1e-12 * scale
    one_a, one_b = lines_rdms(op, keys, values, ranks, options, rank=1)
    assert np.abs(one_a - want_a).max() <= 1e-12 * scale
    assert np.abs(one_b - want_b).max() <= 1e-12 * scale


NUM_ORBITALS_OF = {"half_filled": 10, "unequal_spins": 10}


@requires_gpu
@pytest.mark.gpu
def test_rdms_do_not_depend_on_the_number_of_ranks():
    op, keys = small_list_with_many_strings()
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(37).normal(size=len(keys)))}
    options = {
        "lines_chunk_bytes": 20_000,
        "lines_blocks": 2,
        "lines_transpose_bytes": 3 * 256,
        "lines_mixed_weights": FIXED_WEIGHTS,
    }
    (first_a, first_b), (first_aa, first_ab, first_bb) = lines_rdms(op, keys, values, 1, options, rank=2)
    scale = np.abs(first_aa).max()
    for ranks in (2, 4, 8):
        (got_a, got_b), (got_aa, got_ab, got_bb) = lines_rdms(op, keys, values, ranks, options, rank=2)
        for got, want in (
            (got_a, first_a), (got_b, first_b), (got_aa, first_aa), (got_ab, first_ab), (got_bb, first_bb)
        ):
            assert np.abs(got - want).max() <= 1e-12 * scale


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2])
def test_the_rdms_obey_the_partial_trace_identities(ranks):
    op, keys = make_case("half_filled")
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(41).normal(size=len(keys)))}
    norm = sum(v * v for v in values.values())
    electrons = [int(np.unpackbits(keys[0, k : k + 1].view(np.uint8)).sum()) for k in (0, 1)]
    (gamma_a, gamma_b), (g_aa, g_ab, g_bb) = lines_rdms(op, keys, values, ranks, rank=2)
    n_a, n_b = electrons
    assert abs(np.trace(gamma_a) - n_a * norm) <= 1e-12 * norm
    assert abs(np.trace(gamma_b) - n_b * norm) <= 1e-12 * norm
    assert np.abs(np.einsum("pqrr->pq", g_aa) - (n_a - 1) * gamma_a).max() <= 1e-12 * norm
    assert np.abs(np.einsum("pqrr->pq", g_bb) - (n_b - 1) * gamma_b).max() <= 1e-12 * norm
    assert np.abs(np.einsum("pqrr->pq", g_ab) - n_b * gamma_a).max() <= 1e-12 * norm
    assert np.abs(np.einsum("rrpq->pq", g_ab) - n_a * gamma_b).max() <= 1e-12 * norm
    assert abs(np.einsum("ppqq->", g_ab) - n_a * n_b * norm) <= 1e-12 * norm


@requires_gpu
@pytest.mark.gpu
def test_an_rdm_order_other_than_one_or_two_is_refused():
    op, keys = make_case("half_filled")
    ham = single_rank_hamiltonian(op, keys)
    x = np.random.default_rng(1).normal(size=ham.n_local)
    with pytest.raises(ValueError, match="rank must be 1 or 2"):
        ham.compute_rdms(x, rank=3)
    gamma_a, gamma_b = ham.compute_rdms(x, rank=1)
    assert np.allclose(ham.compute_rdms(x, rank=1, spin_summed=True), gamma_a + gamma_b)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [2, 4])
def test_the_decoded_keys_of_the_chunks_are_the_true_keys_of_their_rows(ranks):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = small_list_with_many_strings()
    words = keys.shape[1] // 2
    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], ranks)
    by_alpha = {}
    for row in keys:
        by_alpha.setdefault(tuple(row[:words]), []).append(tuple(row[words:]))

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op, parts[comm.Get_rank()], comm=comm, engine="general",
            _options={"lines_chunk_bytes": 20_000},
        )
        mixed = ham._layout.mixed
        beta_table = ham._layout.arrays_alpha_line[1]
        strings = mixed._context["strings"][0]
        beta_id = {tuple(row): k for k, row in enumerate(cupy.asnumpy(beta_table))}
        checked = 0
        for chunk in range(len(mixed._cliques)):
            remote, _, _ = mixed.plan.chunk_lines(chunk)
            got = cupy.asnumpy(mixed.chunk_keys(chunk, beta_table))
            want = np.array(
                [tuple(strings[line]) + beta for line in remote for beta in sorted(by_alpha[tuple(strings[line])], key=beta_id.get)],
                dtype=np.uint64,
            ).reshape(-1, 2 * words)
            assert np.array_equal(got, want)
            checked += len(got)

        return len(mixed._cliques), checked

    results = run_ranks(LocalComm.create(ranks, timeout=120.0), body)
    assert max(chunks for chunks, _ in results) > 1
    assert sum(checked for _, checked in results) > 0


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("which", ["host", "device"])
def test_a_rank_2_rdm_that_does_not_fit_raises_on_every_rank_before_any_allocation(which, monkeypatch):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian, rdm  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, 2)
    if which == "host":
        monkeypatch.setattr(rdm, "_host_available_bytes", lambda: 1000)
    else:
        monkeypatch.setattr(rdm, "DEVICE_RESERVE_BYTES", 1 << 50)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(op, parts[comm.Get_rank()], comm=comm, engine="general")
        x = np.ones(ham.n_local)
        before = cupy.get_default_memory_pool().total_bytes()
        with pytest.raises(MemoryError) as raised:
            ham.compute_rdms(x, rank=2)
        assert cupy.get_default_memory_pool().total_bytes() == before

        return str(raised.value)

    messages = run_ranks(LocalComm.create(2, timeout=120.0), body)
    assert all(text == messages[0] for text in messages)
    assert "rank 0" in messages[0] and "rank 1" in messages[0]
    assert ("host memory" if which == "host" else "GPU memory") in messages[0]


@requires_gpu
@pytest.mark.gpu
def test_empty_beta_line_blocks_are_skipped_and_the_rdms_stay_right():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))}
    options = {"lines_blocks": 16}
    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], 4)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(
            op, parts[comm.Get_rank()], comm=comm, engine="general", _options=options
        )
        x = np.array([values[tuple(row)] for row in ham.keys])

        return [block is None for block in ham._layout._blocks_beta_line], ham.compute_rdms(x, rank=2)

    results = run_ranks(LocalComm.create(4, timeout=120.0), body)
    assert all(any(flags) for flags, _ in results)
    (want_a, want_b), (want_aa, want_ab, want_bb) = _reference_rdms("half_filled", keys, values, 10)
    (got_a, got_b), (got_aa, got_ab, got_bb) = results[0][1]
    scale = np.abs(want_aa).max()
    for got, want in ((got_a, want_a), (got_b, want_b), (got_aa, want_aa), (got_ab, want_ab), (got_bb, want_bb)):
        assert np.abs(got - want).max() <= 1e-12 * scale


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_random_stream_delays_do_not_change_the_rdms(ranks):
    op, keys = make_case("half_filled")
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))}
    options = {
        "lines_chunk_bytes": 20_000,
        "lines_blocks": 2,
        "lines_transpose_bytes": 3 * 256,
        "lines_mixed_weights": FIXED_WEIGHTS,
    }
    (want_a, want_b), (want_aa, want_ab, want_bb) = _reference_rdms("half_filled", keys, values, 10)
    scale = np.abs(want_aa).max()
    for seed in range(20):
        with StreamFuzz(seed) as fuzz:
            (got_a, got_b), (got_aa, got_ab, got_bb) = lines_rdms(op, keys, values, ranks, options, rank=2)
        assert fuzz.spins > 0
        for got, want in ((got_a, want_a), (got_b, want_b), (got_aa, want_aa), (got_ab, want_ab), (got_bb, want_bb)):
            assert np.abs(got - want).max() <= 1e-12 * scale, f"seed {seed}"


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_random_stream_delays_do_not_change_the_one_particle_rdms(ranks):
    op, keys = make_case("half_filled")
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))}
    options = {"lines_chunk_bytes": 20_000, "lines_blocks": 2, "lines_transpose_bytes": 3 * 256}
    (want_a, want_b), _ = _reference_rdms("half_filled", keys, values, 10)
    scale = np.abs(want_a).max()
    for seed in range(10):
        with StreamFuzz(seed) as fuzz:
            got_a, got_b = lines_rdms(op, keys, values, ranks, options, rank=1)
        assert fuzz.spins > 0
        for got, want in ((got_a, want_a), (got_b, want_b)):
            assert np.abs(got - want).max() <= 1e-12 * scale, f"seed {seed}"


@requires_gpu
@pytest.mark.gpu
def test_an_error_on_one_rank_inside_the_rdm_kernels_ends_every_rank_and_names_the_error(capsys):
    import time  # noqa: PLC0415

    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed.local_comm import LocalCommAborted  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, 3)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(op, parts[comm.Get_rank()], comm=comm, engine="general")
        x = np.ones(ham.n_local)
        if comm.Get_rank() == 1:

            def broken(*args, **kwargs):
                raise RuntimeError("injected failure on rank 1")

            ham._layout.mixed.rdm_visits = broken
        started = time.perf_counter()
        try:
            ham.compute_rdms(x, rank=2)
        except LocalCommAborted:
            return time.perf_counter() - started

        return None

    seconds = run_ranks(LocalComm.create(3, timeout=120.0), body)
    assert all(value is not None and value < 30.0 for value in seconds)
    assert "injected failure on rank 1" in capsys.readouterr().err


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("weights", [(1.0, 8.0, 0.0), (8.0, 1.0, 0.0), (0.0, 1.0, 5.0), (3.0, 3.0, 100.0)])
def test_the_rdms_do_not_depend_on_the_mixed_weights_that_shape_the_plan(weights):
    op, keys = make_case("half_filled")
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(31).normal(size=len(keys)))}
    (want_a, want_b), (want_aa, want_ab, want_bb) = _reference_rdms("half_filled", keys, values, 10)
    options = {"lines_chunk_bytes": 20_000, "lines_mixed_weights": weights}
    scale = np.abs(want_aa).max()
    for ranks in (2, 4):
        (got_a, got_b), (got_aa, got_ab, got_bb) = lines_rdms(op, keys, values, ranks, options, rank=2)
        for got, want in ((got_a, want_a), (got_b, want_b), (got_aa, want_aa), (got_ab, want_ab), (got_bb, want_bb)):
            assert np.abs(got - want).max() <= 1e-12 * scale, f"{weights} at {ranks} ranks"


@requires_gpu
@pytest.mark.gpu
def test_many_rdm_calls_split_the_node_communicator_only_once(monkeypatch):
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.distributed import _collective  # noqa: PLC0415
    from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian  # noqa: PLC0415

    op, keys = make_case("half_filled")
    parts = np.array_split(keys, 2)
    splits = []
    original = _collective.backend_for

    def counted(comm):
        backend, extra = original(comm)
        if not getattr(backend, "_split_counted", False):
            split = backend.comm_split_type_node

            def counting(target):
                splits.append(target.Get_rank())

                return split(target)

            backend.comm_split_type_node = counting
            backend._split_counted = True

        return backend, extra

    monkeypatch.setattr(_collective, "backend_for", counted)

    def body(comm):
        cupy.cuda.Device(0).use()
        ham = FullStrsGPUHamiltonian(op, parts[comm.Get_rank()], comm=comm, engine="general")
        x = np.ones(ham.n_local)
        for _ in range(50):
            ham.compute_rdms(x, rank=1)
        ham.compute_rdms(x, rank=2)

    before = len(splits)
    run_ranks(LocalComm.create(2, timeout=120.0), body)
    assert len(splits) - before == 2


@requires_gpu
@pytest.mark.gpu
def test_the_decode_of_chunk_ids_checks_the_count_of_every_line():
    import cupy  # noqa: PLC0415

    from fulqrum.gpu.full_strs.chunk_bitmaps import build_chunk_bitmaps, decode_chunk_ids  # noqa: PLC0415

    ids = cupy.asarray(np.array([1, 5, 2, 3, 9], dtype=np.int64))
    dets, line_words = np.array([2, 3]), np.array([1, 1])
    words, starts = build_chunk_bitmaps(ids, dets, line_words, 0)
    assert cupy.asnumpy(decode_chunk_ids(words, dets, line_words)).tolist() == [1, 5, 2, 3, 9]
    first, second = int(starts[0]) + 1, int(starts[1]) + 1
    words[first] &= ~cupy.uint64(1 << 5)
    words[second] |= cupy.uint64(1 << 11)
    with pytest.raises(ValueError, match="different number of determinants than the line"):
        decode_chunk_ids(words, dets, line_words)


@requires_gpu
@pytest.mark.gpu
def test_the_rank_2_rdm_reports_the_seconds_of_its_stages():
    op, keys = make_case("half_filled")
    ham = single_rank_hamiltonian(op, keys)
    ham.compute_rdms(np.ones(ham.n_local), rank=2)
    assert set(ham.rdm_seconds) == {"decode", "kernels", "reduce", "mirror", "expand"}
    assert all(value >= 0.0 for value in ham.rdm_seconds.values())
    assert ham.rdm_seconds["decode"] <= ham.rdm_seconds["kernels"]
