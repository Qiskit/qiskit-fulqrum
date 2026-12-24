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

"""The parent tables are the same whatever the host memory budget of their build."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

host_module = pytest.importorskip("fulqrum.gpu.full_strs.host")

ENTRY_BYTES = {1: 16, 2: 24}
KIND_PAIRS = [("union", "union"), ("union", "intersection"), ("intersection", "union")]
# Digests of the tables of ``lists`` as built before the build was split into ranges.
FROZEN = {
    (
        1,
        "union",
        "union",
    ): "f76a65b119aaf3435fbccb4c956c61a3ef0e12a7db3dd25a609ede3329e77016",
    (
        1,
        "union",
        "intersection",
    ): "14b4bdab158cfcbe2504b31272dc21c8acacac9b4fb7db04b4facbdded8ddcb5",
    (
        1,
        "intersection",
        "union",
    ): "02b2274202e6f6f597a3833ca1f844054a50f4c6db3a99948698a993fdaa59f0",
    (
        2,
        "union",
        "union",
    ): "12cbc08a0c296eff3bf3fda71954822d010ab2a22281d4d9b1e3156dafd50e94",
    (
        2,
        "union",
        "intersection",
    ): "4c2a3bbe0c161f328b837040056335303e34765e32d913c11ca4c7fe0ce3af6f",
    (
        2,
        "intersection",
        "union",
    ): "d05183e158ed63a3b3d3f02b4c82df690dfe2d0b70ad959efcdb5cab9b5223ec",
}


def spin(words, num_orbitals, num_electrons, count, seed):
    """Return ``count`` distinct strings of ``num_electrons`` orbitals as
    ``BitmapIndex`` input."""
    rng = np.random.default_rng(seed)
    strings = np.zeros((count, words), dtype=np.uint64)
    for row in range(count):
        for orbital in rng.permutation(num_orbitals)[:num_electrons]:
            strings[row, orbital // 64] |= np.uint64(1) << np.uint64(orbital % 64)
    strings = np.unique(strings[:, ::-1], axis=0)[:, ::-1].copy()
    dets = rng.integers(1, 5, size=len(strings)).astype(np.int64)

    return strings, dets, dets


def module_of(words):
    return (
        host_module
        if words == 1
        else pytest.importorskip("fulqrum.gpu.full_strs.host_w2")
    )


def lists(words):
    num_orbitals = 14 if words == 1 else 70
    count = 900 if words == 1 else 500

    return (
        num_orbitals,
        spin(words, num_orbitals, 5, count, 1),
        spin(words, num_orbitals, 4, count, 2),
    )


def tables_of(index):
    found = {"parents_per_beta": index.parents_per_beta}
    for cls in range(4):
        for name, view in index.parent_views(cls).items():
            found[cls, name] = np.array(view)
    found["beta_parents"] = np.array(index.bitmap_views()["beta_parents"])

    return found


def digest(tables):
    out = hashlib.sha256()
    for key in sorted(tables, key=str):
        value = tables[key]
        out.update(str(key).encode())
        out.update(
            np.ascontiguousarray(value).tobytes()
            if isinstance(value, np.ndarray)
            else str(value).encode()
        )

    return out.hexdigest()


def build(words, kinds, build_bytes):
    num_orbitals, alpha, beta = lists(words)
    index = module_of(words).BitmapIndex(
        alpha, beta, num_orbitals, *kinds, build_bytes=build_bytes
    )

    return tables_of(index)


@pytest.mark.parametrize("kinds", KIND_PAIRS)
@pytest.mark.parametrize(
    ("words", "entries"),
    [
        (1, 1),
        (1, 7),
        (1, 400),
        (1, 5_000),
        (1, 80_000),
        (2, 400),
        (2, 5_000),
        (2, 80_000),
    ],
)
def test_every_table_is_byte_identical_under_any_range_size(words, kinds, entries):
    want = build(words, kinds, 0)
    got = build(words, kinds, 2 * ENTRY_BYTES[words] * entries)

    assert digest(want) == FROZEN[(words, *kinds)]
    assert set(got) == set(want)
    for key in want:
        assert np.array_equal(got[key], want[key]), key
    assert digest(got) == FROZEN[(words, *kinds)]


@pytest.mark.parametrize("words", [1, 2])
def test_the_tables_do_not_depend_on_the_thread_count(words):
    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "import test_full_strs_build_ranges as t\n"
        "print(json.dumps([t.digest(t.build(%d, ('union', 'intersection'), b)) for b "
        "in (0, %d)]))\n"
    ) % (os.path.dirname(__file__), words, 2 * ENTRY_BYTES[words] * 300)
    digests = []
    for threads in ("1", "4"):
        env = dict(os.environ, OMP_NUM_THREADS=threads)
        output = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        digests.append(json.loads(output.strip().splitlines()[-1]))

    assert digests[0] == digests[1]
    assert digests[0][0] == digests[0][1]


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("entries", [400, 5_000])
def test_a_small_budget_splits_each_table_and_no_range_exceeds_it(words, entries):
    num_orbitals, alpha, beta = lists(words)
    index = module_of(words).BitmapIndex(
        alpha,
        beta,
        num_orbitals,
        "union",
        "union",
        build_bytes=2 * ENTRY_BYTES[words] * entries,
    )
    whole = module_of(words).BitmapIndex(alpha, beta, num_orbitals, "union", "union")

    assert set(index.build_ranges) == {0, 1, 2, 3}
    for cls, (ranges, largest) in index.build_ranges.items():
        total = whole.build_ranges[cls][1]
        assert whole.build_ranges[cls][0] == 1
        assert largest <= max(entries, 21)
        if total > 4 * entries:
            assert ranges >= 4


def test_the_smallest_budget_holds_all_strings_of_one_parent():
    from fulqrum.gpu.full_strs.host_build import smallest_build_bytes  # noqa: PLC0415

    assert smallest_build_bytes(2, 27, 70, "union", 2) == 2 * 24 * 406
    assert smallest_build_bytes(2, 27, 70, "union", 1) == 2 * 24 * 28
    assert smallest_build_bytes(2, 27, 70, "intersection", 2) == 2 * 24 * 990
    assert smallest_build_bytes(2, 27, 70, "intersection", 1) == 2 * 24 * 44
    assert smallest_build_bytes(2, 27, 70, None, 2) == 2 * 24 * 990
    assert smallest_build_bytes(1, 5, 14, "union", 1) == 2 * 16 * 6


def test_a_budget_below_the_smallest_is_refused_and_the_smallest_is_accepted():
    from fulqrum.gpu.full_strs.lines import _check_build_bytes  # noqa: PLC0415

    num_orbitals, alpha, beta = lists(1)
    held = [alpha[0], beta[0]]
    smallest = 2 * ENTRY_BYTES[1] * 21

    _check_build_bytes(held, num_orbitals, ("union", "union"), None, smallest)
    with pytest.raises(ValueError, match=f"smallest workable budget, {smallest} bytes"):
        _check_build_bytes(held, num_orbitals, ("union", "union"), None, smallest - 1)


def peak_of(build_bytes):
    """Return the memory growth of the build on a list of low-ordered strings, in bytes,
    and the table bytes."""
    code = (
        "import json, sys\n"
        "import numpy as np\n"
        "sys.path.insert(0, %r)\n"
        "import test_full_strs_build_ranges as t\n"
        "rng = np.random.default_rng(5)\n"
        "def low(num_electrons):\n"
        "    out = np.zeros((20000, 2), dtype=np.uint64)\n"
        "    for row in range(len(out)):\n"
        "        for orbital in rng.permutation(36)[:num_electrons]:\n"
        "            out[row, 0] |= np.uint64(1) << np.uint64(orbital)\n"
        "    out = np.unique(out[:, ::-1], axis=0)[:, ::-1].copy()\n"
        "    dets = rng.integers(1, 5, size=len(out)).astype(np.int64)\n"
        "    return out, dets, dets\n"
        "def peak():\n"
        "    return int([l for l in open('/proc/self/status') if "
        "l.startswith('VmHWM')][0].split()[1])\n"
        "alpha, beta = low(27), low(26)\n"
        "open('/proc/self/clear_refs', 'w').write('5')\n"
        "before = peak()\n"
        "index = t.module_of(2).BitmapIndex(alpha, beta, 70, 'union', 'intersection', "
        "build_bytes=%d)\n"
        "after = peak()\n"
        "tables = t.tables_of(index)\n"
        "size = sum(v.nbytes for v in tables.values() if isinstance(v, np.ndarray))\n"
        "print(json.dumps([1024 * (after - before), size, max(r[1] for r in "
        "index.build_ranges.values())]))\n"
    ) % (os.path.dirname(__file__), build_bytes)
    output = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, OMP_NUM_THREADS="4"),
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    return json.loads(output.strip().splitlines()[-1])


def test_the_build_peak_follows_the_budget_and_not_the_largest_parent_range():
    budget = 32 << 20
    growth_off, tables, largest_off = peak_of(0)
    growth_on, _, largest_on = peak_of(budget)
    entry = 2 * ENTRY_BYTES[2]

    assert growth_off >= 0.9 * entry * largest_off
    assert largest_on * ENTRY_BYTES[2] * 2 <= budget
    assert growth_on <= budget + 2 * tables + (256 << 20)
    assert growth_on < growth_off / 4


def fake_cgroups(tmp_path, tree):
    """Write ``{path: (memory.max, memory.current)}`` under a fake root and a cgroup
    file naming the leaf."""
    root = tmp_path / "cgroup"
    for path, (limit, current) in tree.items():
        directory = root / path.strip("/")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "memory.max").write_text(f"{limit}\n")
        (directory / "memory.current").write_text(f"{current}\n")
    leaf = max(tree, key=len)
    process = tmp_path / "cgroup_of_process"
    process.write_text(f"0::{leaf}\n")

    return str(root), str(process)


def test_the_room_is_the_smallest_free_part_over_the_leaf_and_its_ancestors(tmp_path):
    from fulqrum.gpu.full_strs.host_build import _cgroup_room  # noqa: PLC0415

    root, process = fake_cgroups(
        tmp_path,
        {
            "/": ("max", 0),
            "/job": (1000, 300),
            "/job/step": ("max", 50),
            "/job/step/task": ("max", 10),
        },
    )

    assert _cgroup_room(root, process) == 700


def test_a_tighter_leaf_limit_wins_over_the_ancestors(tmp_path):
    from fulqrum.gpu.full_strs.host_build import _cgroup_room  # noqa: PLC0415

    root, process = fake_cgroups(
        tmp_path, {"/": ("max", 0), "/job": (1000, 300), "/job/task": (400, 100)}
    )

    assert _cgroup_room(root, process) == 300


def test_the_room_is_none_without_a_numeric_limit(tmp_path):
    from fulqrum.gpu.full_strs.host_build import _cgroup_room  # noqa: PLC0415

    root, process = fake_cgroups(tmp_path, {"/": ("max", 0), "/job": ("max", 5)})

    assert _cgroup_room(root, process) is None
    assert _cgroup_room(root, str(tmp_path / "missing")) is None
