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


"""2D tile grid geometry, split communicators, and collective source-tile discovery."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .dist_matvec import TileClass, _split_ranges_even
from .rank_agreement import raise_on_every_rank
from .tile_discovery import (
    _contains_rows,
    _tile_has_connection_hybrid,
    _tile_has_popcount,
)

Range = tuple[int, int]
Tile = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class TileGrid:
    p_alpha: int
    p_beta: int
    alpha_ranges: tuple[Range, ...]
    beta_ranges: tuple[Range, ...]

    @classmethod
    def build(
        cls, p_alpha: int, p_beta: int, alpha_strings, beta_strings
    ) -> "TileGrid":
        n_a, n_b = len(alpha_strings), len(beta_strings)
        return cls(
            p_alpha,
            p_beta,
            tuple(_split_ranges_even(n_a, p_alpha)),
            tuple(_split_ranges_even(n_b, p_beta)),
        )

    @property
    def size(self) -> int:
        return self.p_alpha * self.p_beta

    def coords(self, rank: int) -> tuple[int, int]:
        return rank // self.p_beta, rank % self.p_beta

    def rank_of(self, coord_alpha: int, coord_beta: int) -> int:
        return coord_alpha * self.p_beta + coord_beta

    def tile(self, rank: int) -> Tile:
        coord_alpha, coord_beta = self.coords(rank)
        a0, a1 = self.alpha_ranges[coord_alpha]
        b0, b1 = self.beta_ranges[coord_beta]
        return a0, a1, b0, b1, coord_alpha, coord_beta

    def tiles(self) -> list:
        return [self.tile(rank) for rank in range(self.size)]

    def tile_class(self, rank: int, source: int) -> TileClass:
        coord_alpha, coord_beta = self.coords(rank)
        source_alpha, source_beta = self.coords(source)
        same_alpha = source_alpha == coord_alpha
        same_beta = source_beta == coord_beta

        if same_alpha and same_beta:
            return TileClass.DIAGONAL

        if same_beta:
            return TileClass.ALPHA_ONLY

        if same_alpha:
            return TileClass.BETA_ONLY

        return TileClass.MIXED


@dataclass(frozen=True)
class GridComms:
    world: object
    alpha: object
    beta: object

    @classmethod
    def split(cls, comm, grid: TileGrid) -> "GridComms":
        coord_alpha, coord_beta = grid.coords(comm.Get_rank())
        rank = comm.Get_rank()
        return cls(
            comm,
            comm.Split(color=coord_alpha, key=rank),
            comm.Split(color=coord_beta, key=rank),
        )


@dataclass(frozen=True)
class SourceSet:
    sources: dict
    mixed_sources: list
    mixed_destinations: list
    reference: Optional[dict] = None

    def class_counts(self) -> dict:
        counts: dict = {}

        for tile_class in self.sources.values():
            counts[tile_class.name] = counts.get(tile_class.name, 0) + 1

        return counts


@dataclass(frozen=True)
class _ScanInput:
    grid: TileGrid
    rank: int
    alpha_strings: np.ndarray
    beta_strings: np.ndarray
    flip_masks: dict
    threads: int
    # Per-range connection flags, shared by every scan of this rank.
    flags: dict = field(default_factory=dict, compare=False, repr=False)

    def bra(self) -> tuple[np.ndarray, np.ndarray]:
        a0, a1, b0, b1, _coord_alpha, _coord_beta = self.grid.tile(self.rank)
        return self.alpha_strings[a0:a1], self.beta_strings[b0:b1]

    def item(self, source: int, tile_class: Optional[TileClass] = None) -> tuple:
        a0, a1, b0, b1, _coord_alpha, _coord_beta = self.grid.tile(source)

        if tile_class is None:
            tile_class = self.grid.tile_class(self.rank, source)

        return (
            source,
            tile_class,
            self.alpha_strings[a0:a1],
            self.beta_strings[b0:b1],
            (a0, a1),
            (b0, b1),
        )


def _range_flags(bra, src, masks, threads: int) -> tuple:
    """Whether a source range shares strings with, or is one or two flips from, a bra range."""
    shares = _contains_rows(bra, src)

    if masks is None:
        two = _tile_has_popcount(bra, src, (2,), threads=threads)
        four = _tile_has_popcount(bra, src, (4,), threads=threads)
    else:
        two = _tile_has_connection_hybrid(bra, src, 2, masks[0], threads=threads)
        four = _tile_has_connection_hybrid(bra, src, 4, masks[1], threads=threads)

    return shares, two, four


def _source_needed(alpha: tuple, beta: tuple) -> bool:
    """Return True if alpha/beta range flags allow any diagonal, single, or double term."""
    a0, a2, a4 = alpha
    b0, b2, b4 = beta

    if a0 and b0:
        return True

    return (b0 and (a2 or a4)) or (a0 and (b2 or b4)) or (a2 and b2)


def _scan(scan: _ScanInput, items: list) -> dict:
    """Classify the source tiles a rank needs.

    A tile's connection flags depend on one alpha range and one beta range
    only, so each distinct range is scanned once and the per-source answer is a
    boolean combination of the two.
    """
    if not items:
        return {}

    alpha_bra, beta_bra = scan.bra()
    masks = scan.flip_masks
    axes = {
        "alpha": (
            alpha_bra,
            None if masks is None else (masks["alpha2"], masks["alpha4"]),
        ),
        "beta": (
            beta_bra,
            None if masks is None else (masks["beta2"], masks["beta4"]),
        ),
    }

    wanted = {}

    for _source, _tile_class, alpha_src, beta_src, alpha_key, beta_key in items:
        wanted.setdefault(("alpha", alpha_key), alpha_src)
        wanted.setdefault(("beta", beta_key), beta_src)

    todo = [(key, src) for key, src in wanted.items() if key not in scan.flags]
    threads = max(1, int(scan.threads))
    per_check = min(threads, 4)
    workers = max(1, min(len(todo), threads // per_check))

    def compute(entry):
        (axis, _range), src = entry
        bra, axis_masks = axes[axis]
        return entry[0], _range_flags(bra, src, axis_masks, per_check)

    if workers <= 1:
        computed = [compute(entry) for entry in todo]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            computed = list(executor.map(compute, todo))

    scan.flags.update(computed)
    return {
        source: tile_class
        for source, tile_class, _a, _b, alpha_key, beta_key in items
        if _source_needed(
            scan.flags[("alpha", alpha_key)], scan.flags[("beta", beta_key)]
        )
    }


def _mixed_sources(scan: _ScanInput) -> dict:
    """Classify off-row, off-column (mixed) source tiles using the alpha/beta flags from the row/column scan."""
    grid = scan.grid
    coord_alpha, coord_beta = grid.coords(scan.rank)
    alpha = [
        (coord, scan.flags[("alpha", bounds)])
        for coord, bounds in enumerate(grid.alpha_ranges)
        if coord != coord_alpha
    ]
    beta = [
        (coord, scan.flags[("beta", bounds)])
        for coord, bounds in enumerate(grid.beta_ranges)
        if coord != coord_beta
    ]

    # When no off-diagonal range shares strings with our bra range, only
    # single-alpha + single-beta (a2 and b2) couplings can connect mixed tiles.
    if not any(flags[0] for _, flags in alpha + beta):
        alpha = [(coord, flags) for coord, flags in alpha if flags[1]]
        beta = [(coord, flags) for coord, flags in beta if flags[1]]

    return {
        grid.rank_of(ca, cb): TileClass.MIXED
        for ca, flags_a in alpha
        for cb, flags_b in beta
        if _source_needed(flags_a, flags_b)
    }


def _row_and_column_sources(scan: _ScanInput) -> dict:
    """Scan all source tiles sharing this rank's alpha row or beta column."""
    grid = scan.grid
    coord_alpha, coord_beta = grid.coords(scan.rank)
    items = [
        scan.item(grid.rank_of(source_alpha, coord_beta))
        for source_alpha in range(grid.p_alpha)
    ]
    items += [
        scan.item(grid.rank_of(coord_alpha, source_beta))
        for source_beta in range(grid.p_beta)
        if source_beta != coord_beta
    ]
    return _scan(scan, items)


def _cross_check_error(sources: dict, reference: dict) -> Optional[str]:
    """Compare fast row/column discovery against a full-grid reference scan."""
    if sources == reference:
        return None

    only_reference = sorted(set(reference) - set(sources))
    only_fast = sorted(set(sources) - set(reference))
    class_diff = {
        rank: (reference.get(rank), sources.get(rank))
        for rank in set(reference) | set(sources)
        if reference.get(rank) != sources.get(rank)
    }
    return (
        f"the full-scan reference and the row and column scan disagree: only_reference={only_reference} "
        f"only_scan={only_fast} class_diff={class_diff}"
    )


def discover_sources(
    grid: TileGrid,
    comms: GridComms,
    alpha_strings,
    beta_strings,
    flip_masks: dict,
    threads: int,
    cross_check_max_ranks: int,
) -> SourceSet:
    """Discover all source tiles needed by this rank and verify mixed-tile symmetry."""
    rank = comms.world.Get_rank()
    scan = _ScanInput(
        grid,
        rank,
        np.asarray(alpha_strings),
        np.asarray(beta_strings),
        flip_masks,
        threads,
    )
    reference = None

    if (
        grid.size <= cross_check_max_ranks
        and max(len(alpha_strings), len(beta_strings)) <= 4096
    ):
        reference = _scan(scan, [scan.item(source) for source in range(grid.size)])

    sources = _row_and_column_sources(scan)
    sources.update(_mixed_sources(scan))
    error = None if reference is None else _cross_check_error(sources, reference)
    raise_on_every_rank(comms.world, error, RuntimeError, "source-tile discovery")

    mixed_sources = sorted(
        source
        for source, tile_class in sources.items()
        if tile_class is TileClass.MIXED
    )

    # Exchange mixed-source adjacency via Alltoall to verify Hermitian symmetry.
    need_receive = np.zeros(grid.size, dtype=np.int32)
    need_receive[mixed_sources] = 1
    need_send = np.empty_like(need_receive)
    comms.world.Alltoall(need_receive, need_send)
    mixed_destinations = sorted(np.flatnonzero(need_send).tolist())

    raise_on_every_rank(
        comms.world,
        None
        if mixed_sources == mixed_destinations
        else f"MIXED edge set asymmetric: sources={mixed_sources} destinations={mixed_destinations}. Either the "
        f"operator is not Hermitian or the discovery misclassified an edge.",
        RuntimeError,
        "mixed source discovery",
    )
    return SourceSet(sources, mixed_sources, mixed_destinations, reference)
