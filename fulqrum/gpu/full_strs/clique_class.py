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

"""The clique classes and the mask widths that the Python code shares with the kernels."""

from enum import IntEnum


class CliqueClass(IntEnum):
    """The class of a clique; the values are those of ``src/clique_class.hpp``."""

    ALPHA_SINGLE = 0
    ALPHA_DOUBLE = 1
    BETA_SINGLE = 2
    BETA_DOUBLE = 3
    MIXED = 4


class MaskBits(IntEnum):
    """The width of the masks of a mixed batch, the same as the mask type of the kernels."""

    BITS_32 = 32
    BITS_64 = 64
    BITS_128 = 128

    @classmethod
    def _missing_(cls, value):
        raise ValueError(f"mask_bits {value!r} is not 32, 64 or 128")

    @property
    def num_bytes(self):
        """Return the size of one mask in bytes."""
        return int(self) // 8
