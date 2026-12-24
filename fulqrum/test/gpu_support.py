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

"""The GPU availability marker of the FullStrs tests."""

import importlib

import pytest


def full_strs_gpu_available():
    """Return True when the full-string kernel launch module imports and cupy sees a device."""
    try:
        importlib.import_module("fulqrum.gpu.full_strs.kernel_launch")
        import cupy  # noqa: PLC0415

        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


requires_gpu = pytest.mark.skipif(
    not full_strs_gpu_available(),
    reason="needs the full-string GPU build and a CUDA device",
)
