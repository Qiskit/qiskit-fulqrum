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

"""The host memory that the job can still use: the node's available memory, less any cgroup limit."""

from __future__ import annotations

import os

CGROUP_ROOT = "/sys/fs/cgroup"
UNLIMITED = 1 << 60


def _read(path):
    with open(path) as handle:
        return handle.read().strip()


def _meminfo_available():
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return 1024 * int(line.split()[1])

    raise ValueError("MemAvailable is not in /proc/meminfo")


def _cgroup_v2_headroom(root, path):
    """Return the smallest ``memory.max - memory.current`` of the cgroup and its parents, or None."""
    smallest = None
    parts = [part for part in path.split("/") if part]
    for depth in range(len(parts), -1, -1):
        directory = os.path.join(root, *parts[:depth])
        try:
            limit = _read(os.path.join(directory, "memory.max"))
            used = int(_read(os.path.join(directory, "memory.current")))
        except (OSError, ValueError):
            continue
        if limit != "max":
            room = int(limit) - used
            smallest = room if smallest is None else min(smallest, room)

    return smallest


def _cgroup_v1_headroom(root, path):
    """Return ``limit - usage`` of the v1 memory cgroup of the process, or None."""
    directory = os.path.join(root, "memory", path.lstrip("/"))
    try:
        limit = int(_read(os.path.join(directory, "memory.limit_in_bytes")))
        used = int(_read(os.path.join(directory, "memory.usage_in_bytes")))
    except (OSError, ValueError):
        return None

    return limit - used if limit < UNLIMITED else None


def host_available_bytes(root=CGROUP_ROOT, proc_cgroup="/proc/self/cgroup"):
    """Return the host bytes this process may still allocate: the smaller of ``MemAvailable`` and the cgroup headroom.

    The cgroup headroom is ``memory.max - memory.current`` of the process's cgroup v2 and its parents, or the v1
    ``limit - usage``; a limit that is not set does not count. Returns None if the node's figure cannot be read.
    """
    try:
        available = _meminfo_available()
    except (OSError, ValueError):
        return None
    try:
        lines = _read(proc_cgroup).splitlines()
    except OSError:
        return available
    v2 = next((line.split(":", 2)[2] for line in lines if line.startswith("0::")), None)
    v1 = next((line.split(":", 2)[2] for line in lines if ":memory:" in line), None)
    rooms = [
        room
        for room in (
            _cgroup_v2_headroom(root, v2) if v2 is not None else None,
            _cgroup_v1_headroom(root, v1) if v1 is not None else None,
        )
        if room is not None
    ]

    return max(0, min([available, *rooms]))
