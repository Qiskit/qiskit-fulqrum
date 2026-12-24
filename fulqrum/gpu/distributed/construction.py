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

"""Helpers for constructing per-axis single- and double-excitation CSR tables."""

from __future__ import annotations

import numpy as np

from .tile_discovery import _build_tile_flip_csr_pair, _empty_csr_table


def _build_axis_connection_tables(
    bra_vals: np.ndarray,
    src_vals: np.ndarray,
    masks_2: list,
    masks_4: list,
    threads: int = 1,
    gpu: bool = False,
) -> dict:
    """Build single- (``csr2``) and double-excitation (``csr4``) CSR tables along one axis."""
    n_bra = len(bra_vals)

    # Multi-word strings pass empty mask lists because they always use dense discovery;
    # only single-word (1D) arrays can short-circuit when both mask lists are empty.
    if not masks_2 and not masks_4 and np.ndim(bra_vals) == 1:
        empty = _empty_csr_table(n_bra)
        return {"csr2": empty, "csr4": empty}

    csr2, csr4 = _build_tile_flip_csr_pair(
        bra_vals, src_vals, masks_2, masks_4, threads=threads, gpu=gpu
    )
    return {"csr2": csr2, "csr4": csr4}
