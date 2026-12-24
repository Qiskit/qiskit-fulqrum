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

"""Host memory budgeting for partitioned parent-table construction.

Splits parent-table builds into ranges whose working entries fit within the
memory budget; smaller budgets produce identical tables in more passes.
"""

from __future__ import annotations

import math
import os

from ..distributed.local_comm import mpi_namespace

CGROUP_ROOT = "/sys/fs/cgroup"
MIN_BUILD_BYTES = 1 << 30
SHARE_OF_ROOM = 4


def entry_bytes(num_words):
    """Return the bytes of one working entry: the parent words, the string, the slot and
    the orbital count."""
    return 8 * num_words + 8


def room_bytes():
    """Return the host memory left to this process: the smallest free part of the cgroup
    limits, else MemAvailable."""
    room = _cgroup_room(CGROUP_ROOT)
    if room is not None:
        return room

    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return 1024 * int(line.split()[1])

    raise OSError("MemAvailable is missing from /proc/meminfo")


def default_build_bytes(comm):
    """Return the budget of one rank: a quarter of its share of the node memory, at
    least 1 GiB."""
    node = comm.Split_type(mpi_namespace(comm).COMM_TYPE_SHARED, key=comm.Get_rank())
    ranks = node.Get_size()
    if hasattr(node, "Free"):
        node.Free()

    return max(MIN_BUILD_BYTES, room_bytes() // (SHARE_OF_ROOM * ranks))


def smallest_build_bytes(num_words, num_electrons, num_orbitals, kind, num_changed):
    """Return the smallest workable budget: the entries of all strings that share one
    parent, counted twice.

    Args:
        num_words: The words of one string.
        num_electrons: The electrons of the spin.
        num_orbitals: The orbitals of one spin.
        kind: ``"union"``, ``"intersection"`` or None, which takes the larger of the
            two.
        num_changed: The orbitals that a parent leaves out, 1 or 2.
    """
    shared = []
    if kind in (None, "union"):
        shared.append(math.comb(num_electrons + num_changed, num_changed))
    if kind in (None, "intersection"):
        shared.append(
            math.comb(num_orbitals - num_electrons + num_changed, num_changed)
        )

    return 2 * entry_bytes(num_words) * max(shared)


def _cgroup_room(root, cgroup_file="/proc/self/cgroup"):
    """Return the smallest ``memory.max - memory.current`` from the cgroup of the
    process up to ``root``."""
    try:
        with open(cgroup_file) as handle:
            path = next(
                line.strip().split(":", 2)[2]
                for line in handle
                if line.startswith("0::")
            )
    except (OSError, StopIteration):
        return None

    room = None
    directory = os.path.normpath(root + path)
    while True:
        try:
            with open(os.path.join(directory, "memory.max")) as handle:
                text = handle.read().strip()
            if text != "max":
                with open(os.path.join(directory, "memory.current")) as handle:
                    free = int(text) - int(handle.read().strip())
                room = free if room is None else min(room, free)
        except (OSError, ValueError):
            pass

        if directory == os.path.normpath(root) or not directory.startswith(
            os.path.normpath(root)
        ):
            return room

        directory = os.path.dirname(directory)


