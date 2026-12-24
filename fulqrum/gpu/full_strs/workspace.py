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

"""Reusable device workspace shared across non-overlapping matvec phases."""

import cupy
import numpy as np


class Region:
    """A run of float64 elements of a ``Workspace``; ``array`` is valid once the workspace is allocated."""

    def __init__(self, workspace, offset, count):
        self._workspace = workspace
        self.offset = offset
        self.count = count

    @property
    def array(self):
        return self._workspace.buffer[self.offset : self.offset + self.count]


class Workspace:
    """The memory of buffers whose lifetimes do not overlap.

    Each phase reserves its regions one after another from the start of the buffer, so the buffer holds the
    largest phase and not the sum. Buffers that are in flight during another phase belong to the same phase as it.
    """

    def __init__(self):
        self._used = {}
        self.buffer = None

    def reserve(self, phase, count):
        """Return a ``Region`` of ``count`` elements in ``phase``."""
        offset = self._used.get(phase, 0)
        self._used[phase] = offset + int(count)

        return Region(self, offset, int(count))

    def release(self, phase):
        """Forget the regions of ``phase``, to reserve it again."""
        self._used.pop(phase, None)

    def allocate(self):
        """Allocate the buffer, or a larger one if the reservations outgrew it; regions read the new buffer."""
        needed = max(self._used.values(), default=0)
        if self.buffer is None or self.buffer.size < needed:
            self.buffer = None
            self.buffer = cupy.zeros(needed, dtype=np.float64)

    @property
    def nbytes(self):
        return 0 if self.buffer is None else self.buffer.nbytes


def upload(array):
    """Return a GPU copy of a NumPy array. Unlike ``cupy.asarray``, keeps no pinned host memory."""
    out = cupy.empty(array.shape, dtype=array.dtype)
    out.set(np.ascontiguousarray(array))
    return out
