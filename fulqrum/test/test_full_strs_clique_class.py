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

"""The clique classes and mask widths that Python shares with the native code."""

import pytest

from fulqrum.gpu.full_strs.clique_class import CliqueClass, MaskBits

REQUIRED_FIELDS = (
    "alpha_lines beta_start beta_words string_start strings orbitals word_start cell_start beta_string_start "
    "beta_strings beta_orbitals beta_parents word_parent block_string scan_scratch counters scan_scratch_bytes "
    "first_parent num_parents num_cells num_words max_shared num_cliques parents_per_beta wide_orbitals"
).split()


def batch_values(cls, mask_bits):
    values = dict.fromkeys(REQUIRED_FIELDS, 0)
    values.update(cls=int(cls), mask_bits=mask_bits)

    return values


@pytest.mark.parametrize("module", ["host", "host_w2", "kernel_launch"])
def test_the_class_ids_equal_those_of_the_native_header(module):
    native = pytest.importorskip(f"fulqrum.gpu.full_strs.{module}")

    assert native.CLASS_IDS == {cls.name: int(cls) for cls in CliqueClass}


def test_the_mask_bytes_equal_the_size_of_the_mask_types_of_the_kernels():
    kernel_launch = pytest.importorskip("fulqrum.gpu.full_strs.kernel_launch")

    assert kernel_launch.MASK_BYTES == {int(bits): bits.num_bytes for bits in MaskBits}


@pytest.mark.parametrize("bits", [0, 16, 48, 96, 256])
def test_a_width_that_is_not_a_mask_type_is_refused(bits):
    with pytest.raises(ValueError, match=f"mask_bits {bits} is not 32, 64 or 128"):
        MaskBits(bits)

    kernel_launch = pytest.importorskip("fulqrum.gpu.full_strs.kernel_launch")
    with pytest.raises(ValueError, match=f"mask_bits {bits} is not 32, 64 or 128"):
        kernel_launch.launch_find_cliques(batch_values(CliqueClass.MIXED, bits), 0)

