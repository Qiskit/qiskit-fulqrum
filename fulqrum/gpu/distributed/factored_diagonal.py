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

"""A local Hamiltonian diagonal in factored form, applied without storing it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SingleEntryStart:
    """Lightweight representation of a unit-basis distributed initial guess.

    Represents a local vector slice of length ``size`` containing a single ``1``
    at ``index`` (or all zeros when ``index is None``), avoiding materializing a
    full initial-guess vector until needed.
    """

    size: int
    index: int | None


class FactoredDiagonal:
    """This rank's diagonal, applied by the operator's own diagonal kernel.

    Element ``b * n_a + a`` (beta-outer, alpha-inner, as ``diag_local``) is
    computed when it is used, from the tables the matvec uses for its
    diagonal, so no vector of length ``n_local`` is stored.
    """

    def __init__(self, operator, geometry, tables, num_alpha):
        self._operator = operator
        self._geometry = tuple(geometry)
        self._tables = tuple(int(t) for t in tables)
        self._num_alpha = int(num_alpha)
        self.n_a = int(geometry[1])
        self.n_b = int(geometry[3])
        self.size = self.n_a * self.n_b

    def apply_shifted_inverse(self, x, y, shift, offset=0):
        """Set ``y = x / (d - shift)`` with the clamp of the Jacobi preconditioner.

        ``x`` and ``y`` are CuPy vectors of the same length holding the
        elements ``offset:offset + len(y)``; ``y`` may be ``x``.
        """
        import cupy  # noqa: PLC0415

        from .kernel_launch import launch_diagonal_shifted_inverse  # noqa: PLC0415

        launch_diagonal_shifted_inverse(
            self._geometry,
            *self._tables,
            self._num_alpha,
            int(x.data.ptr),
            int(y.data.ptr),
            int(offset),
            int(y.size),
            float(shift),
            int(cupy.cuda.get_current_stream().ptr),
        )

    def materialize(self):
        """Return the diagonal as a new CuPy vector (for example, to find its minimum)."""
        return self._operator.diag_local_device

    def minimum(self):
        """Return the local minimum and its first index using bounded GPU scratch."""
        import cupy
        import numpy as np

        from .kernel_launch import launch_diagonal_minimum

        if not self.size:
            return float("inf"), None

        blocks = min(4096, (self.size + 255) // 256)
        minima = cupy.empty(blocks, dtype=cupy.float64)
        indices = cupy.empty(blocks, dtype=cupy.int64)
        launch_diagonal_minimum(
            self._geometry,
            *self._tables,
            self._num_alpha,
            minima.data.ptr,
            indices.data.ptr,
            blocks,
            cupy.cuda.get_current_stream().ptr,
        )

        values = minima.get()
        lowest = values.min()

        if not np.isfinite(lowest):
            raise ValueError("nonfinite Hamiltonian diagonal")

        # Break ties deterministically toward the smallest local index across blocks.
        return float(lowest), int(indices.get()[values == lowest].min())
