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

"""On-the-fly diagonal evaluation for the alpha-line layout using orbital and pair energy tables."""

import cupy
import numpy as np

from . import kernel_launch
from .workspace import upload


class LineDiagonal:
    """The diagonal ``y = diag * x`` of the determinants of the alpha-line layout, without a stored diagonal.

    The diagonal is the sum of an alpha string energy, a beta string energy and, for each beta orbital, the pair
    energy with the alpha string. The string energies are stored once for each string and the pair energies of an
    alpha string are summed in shared memory by the block of its line.

    Args:
        energies: The ``energy_tables`` of the host operator.
        num_orbitals: The number of orbitals of one spin.
        finder: The ``CliqueFinder`` of the alpha-line layout.
        strings: The alpha and the beta strings of the alpha-line layout as device arrays of shape ``(n, words)``.
        stream: The stream of the string energies.

    Raises:
        ValueError: The operator has diagonal terms on more than two orbitals.
    """

    def __init__(self, energies, num_orbitals, finder, strings, stream):
        energies = np.asarray(energies, dtype=np.float64)
        if int(energies[1]) != 0:
            raise ValueError("the diagonal has terms on more than two orbitals")
        size = 2 * num_orbitals
        self.num_orbitals = num_orbitals
        self.single = upload(energies[2 : 2 + size].copy())
        self.pair = upload(energies[2 + size : 2 + size + size * size].copy())
        self._lines = finder._arrays["alpha_lines"]
        self._strings = strings
        self.string_words = strings[0].shape[1]
        self.num_lines = strings[0].shape[0]
        if self._lines.size != self.num_lines + 1:
            raise ValueError(
                f"the alpha-line layout has {self._lines.size - 1} lines for "
                f"{self.num_lines} alpha strings"
            )
        self.alpha_energy = cupy.zeros(self.num_lines, dtype=np.float64)
        self.beta_energy = cupy.zeros(strings[1].shape[0], dtype=np.float64)
        for spin, out, constant in ((0, self.alpha_energy, float(energies[0])), (1, self.beta_energy, 0.0)):
            kernel_launch.launch_string_energies(
                strings[spin].data.ptr, strings[spin].shape[0], self.string_words, spin * num_orbitals,
                num_orbitals, self.single.data.ptr, self.pair.data.ptr, constant, out.data.ptr, stream.ptr,
            )
        stream.synchronize()

    def apply(self, x, y, stream):
        """Set ``y = diag * x`` on ``stream``."""
        kernel_launch.launch_diagonal_lines(
            x.data.ptr, y.data.ptr, self._lines.data.ptr, self._strings[0].data.ptr,
            self._strings[1].data.ptr, self.alpha_energy.data.ptr, self.beta_energy.data.ptr, self.pair.data.ptr,
            self.num_lines, self.num_orbitals, self.string_words, stream.ptr,
        )

    def device_bytes(self):
        return sum(a.nbytes for a in (self.single, self.pair, self.alpha_energy, self.beta_energy))
