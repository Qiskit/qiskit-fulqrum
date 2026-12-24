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

"""Tests verifying range-flag tile discovery scanning against per-tile reference scans."""

import itertools

import numpy as np
import pytest

from fulqrum.gpu.distributed import grid as grid_module
from fulqrum.gpu.distributed.tile_discovery import _tile_source_needed


def _strings(count, orbitals, electrons, seed):
    rng = np.random.default_rng(seed)
    pool = [
        sum(1 << bit for bit in bits)
        for bits in itertools.combinations(range(orbitals), electrons)
    ]
    chosen = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
    return np.array(sorted(pool[i] for i in chosen), dtype=np.uint64)


MASKS = {
    "alpha2": [(np.uint64(0b11), (np.uint8(0), np.uint8(1)))],
    "alpha4": [],
    "beta2": [(np.uint64(0b101), (np.uint8(0), np.uint8(2)))],
    "beta4": [],
}
NO_MASKS = {key: [] for key in MASKS}


@pytest.mark.parametrize("masks", [NO_MASKS, MASKS], ids=["dense", "masks"])
@pytest.mark.parametrize("shape", [(2, 2), (4, 2), (2, 4), (4, 4), (3, 2)])
def test_range_flag_scan_matches_the_per_tile_scan(shape, masks):
    """Cached range-flag tile scan matches exhaustive per-tile checks and row/column + mixed decomposition."""
    p_alpha, p_beta = shape
    alpha = _strings(96, 12, 4, seed=1)
    beta = _strings(72, 12, 4, seed=2)
    grid = grid_module.TileGrid.build(p_alpha, p_beta, alpha, beta)

    for rank in range(grid.size):
        scan = grid_module._ScanInput(grid, rank, alpha, beta, masks, 2)
        alpha_bra, beta_bra = scan.bra()
        items = [scan.item(source) for source in range(grid.size)]

        got = grid_module._scan(scan, items)

        want = {}
        for source, tile_class, alpha_src, beta_src, _ak, _bk in items:
            if _tile_source_needed(
                alpha_bra, beta_bra, alpha_src, beta_src, masks, threads=1
            ):
                want[source] = tile_class

        assert got == want
        again = grid_module._scan(scan, items)
        assert again == want
        assert len(scan.flags) <= p_alpha + p_beta

        fresh = grid_module._ScanInput(grid, rank, alpha, beta, masks, 2)
        axes = grid_module._row_and_column_sources(fresh)
        assert axes | grid_module._mixed_sources(fresh) == want
