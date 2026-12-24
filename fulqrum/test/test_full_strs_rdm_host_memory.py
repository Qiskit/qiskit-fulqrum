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

"""The device sum of the in-process backend against a host sum."""

"""The host-memory estimate of the full-string rank-2 RDM against the measured peak of the expand stage."""

import tracemalloc

import numpy as np
import pytest

from fulqrum.gpu.common import host_memory
from fulqrum.gpu.full_strs.rdm import _add_mirror, _expand, _Sums, host_peak_bytes


@pytest.mark.parametrize("m", [24, 40])
def test_the_host_peak_bound_covers_the_measured_peak_and_is_tight(m):
    tracemalloc.start()
    small = {
        name: np.ones(m * m)
        for name in (
            "gamma_alpha",
            "gamma_beta",
            "pairs_alpha",
            "pairs_beta",
            "pairs_mixed",
        )
    }
    small.update(
        {
            name: np.ones(m**3)
            for name in ("same_alpha", "same_beta", "other_alpha", "other_beta")
        }
    )
    _add_mirror(small, m)
    raw = _Sums(
        small,
        {
            name: (lambda: np.ones(m**4))
            for name in ("canonical_alpha", "canonical_beta", "mixed")
        },
    )
    _expand(raw, m)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    bound = host_peak_bytes(m, 2)
    assert peak <= bound <= 1.15 * peak


def test_a_large_array_is_fetched_once_on_first_read_and_not_before():
    calls = []
    raw = _Sums(
        {"gamma_alpha": np.zeros(4)}, {"mixed": lambda: calls.append(1) or np.ones(2)}
    )
    assert calls == []
    assert raw["mixed"] is raw["mixed"]
    assert calls == [1]
    assert "mixed" in raw
    assert raw.pop("mixed").shape == (2,)


def test_the_available_host_memory_is_the_smaller_of_the_node_and_the_cgroup(tmp_path, monkeypatch):
    monkeypatch.setattr(host_memory, "_meminfo_available", lambda: 8 << 30)
    (tmp_path / "job").mkdir()
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "job" / "memory.max").write_text(f"{3 << 30}\n")
    (tmp_path / "job" / "memory.current").write_text(f"{1 << 30}\n")
    (tmp_path / "memory.current").write_text("0\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/job\n")
    got = host_memory.host_available_bytes(root=str(tmp_path), proc_cgroup=str(proc))
    assert got == 2 << 30
    (tmp_path / "job" / "memory.max").write_text("max\n")
    assert host_memory.host_available_bytes(root=str(tmp_path), proc_cgroup=str(proc)) == 8 << 30
