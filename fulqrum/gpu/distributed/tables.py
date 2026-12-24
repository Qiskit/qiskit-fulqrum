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


"""Host/device CSR and SELL connection tables, HBM accounting, and pair-table builders."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Optional

import numpy as np

from ..common.wide import between_parity_w
from .construction import _build_axis_connection_tables
from .tile_tables import (
    CROSS_MAX_PAIR,
    SELL_MAX_SLOTS,
    SELL_SLICE_ROWS,
    scatter_sell,
)


@dataclass(frozen=True)
class Csr:
    ptr: Any
    j: Any
    positions: tuple


@dataclass(frozen=True)
class SinglesSell:
    off: Any
    length: Any
    pack: Any


@dataclass(frozen=True)
class DoublesSell:
    off: Any
    length: Any
    j: Any
    positions: tuple


@dataclass(frozen=True)
class AlphaTables:
    singles: Csr
    doubles: Csr
    apid: Any = None
    asign: Any = None
    singles_sell: Optional[SinglesSell] = None
    doubles_sell: Optional[DoublesSell] = None

    def cross_sector_bytes(self) -> int:
        return array_bytes((self.apid, self.asign, self.singles_sell))


@dataclass(frozen=True)
class BetaTables:
    singles: Csr
    doubles: Csr


@dataclass(frozen=True)
class ArmCacheLengths:
    aaaa: int
    bbbb: int
    aa: int
    bb: int


@dataclass(frozen=True)
class SourceTables:
    alpha: AlphaTables
    beta: BetaTables

    @cached_property
    def launch_view(self) -> dict:
        alpha, beta = self.alpha, self.beta
        view = {
            "d_alpha2_ptr": alpha.singles.ptr,
            "d_alpha2_j": alpha.singles.j,
            "d_alpha2_p0": alpha.singles.positions[0],
            "d_alpha2_p1": alpha.singles.positions[1],
            "d_alpha2_apid": alpha.apid,
            "d_alpha2_asign": alpha.asign,
            "d_alpha4_ptr": alpha.doubles.ptr,
            "d_alpha4_j": alpha.doubles.j,
            "d_beta2_ptr": beta.singles.ptr,
            "d_beta2_j": beta.singles.j,
            "d_beta2_p0": beta.singles.positions[0],
            "d_beta2_p1": beta.singles.positions[1],
            "d_beta4_ptr": beta.doubles.ptr,
            "d_beta4_j": beta.doubles.j,
        }

        for index in range(4):
            view[f"d_alpha4_p{index}"] = alpha.doubles.positions[index]
            view[f"d_beta4_p{index}"] = beta.doubles.positions[index]

        sell = alpha.singles_sell

        for name in ("off", "len", "pack"):
            field = "length" if name == "len" else name
            view[f"d_alpha2_sell_{name}"] = (
                None if sell is None else getattr(sell, field)
            )

        sell4 = alpha.doubles_sell
        view["d_alpha4_sell_off"] = None if sell4 is None else sell4.off
        view["d_alpha4_sell_len"] = None if sell4 is None else sell4.length
        view["d_alpha4_sell_j"] = None if sell4 is None else sell4.j

        for index in range(4):
            view[f"d_alpha4_sell_p{index}"] = (
                None if sell4 is None else sell4.positions[index]
            )

        return view

    def arm_cache_lengths(
        self, same_alpha: bool, same_beta: bool, doubles_sell: bool, skip_unread: bool
    ) -> ArmCacheLengths:
        doubles = self.alpha.doubles_sell.j if doubles_sell else self.alpha.doubles.j
        aaaa, aa = int(doubles.size), int(self.alpha.singles.j.size)
        bbbb, bb = int(self.beta.doubles.j.size), int(self.beta.singles.j.size)

        if skip_unread and not same_beta:
            aaaa = aa = 0

        if skip_unread and not same_alpha:
            bbbb = bb = 0

        return ArmCacheLengths(aaaa, bbbb, aa, bb)


@dataclass(frozen=True)
class TileTables:
    alpha: dict
    beta: dict
    sources: dict

    def connection_bytes(self) -> int:
        return (
            array_bytes((tuple(self.alpha.values()), tuple(self.beta.values())))
            - self.cross_sector_bytes()
        )

    def cross_sector_bytes(self) -> int:
        return sum(tables.cross_sector_bytes() for tables in self.alpha.values())


@dataclass(frozen=True)
class TableOptions:
    num_alpha: int
    factored: bool
    upload_positions: bool = True


def _to_device_csr(csr: Csr, upload_positions: bool) -> Csr:
    if upload_positions:
        positions = to_device(csr.positions)
    else:
        positions = tuple(None for _ in csr.positions)

    return Csr(to_device(csr.ptr), to_device(csr.j), positions)


def _to_device_doubles_sell(
    sell: DoublesSell | None, upload_positions: bool
) -> DoublesSell | None:
    if sell is None:
        return None

    if upload_positions:
        positions = to_device(sell.positions)
    else:
        positions = tuple(None for _ in sell.positions)

    return DoublesSell(
        to_device(sell.off), to_device(sell.length), to_device(sell.j), positions
    )


def _to_device_alpha(tables: AlphaTables, upload_positions: bool) -> AlphaTables:
    if upload_positions:
        return to_device(tables)

    return AlphaTables(
        singles=_to_device_csr(tables.singles, False),
        doubles=_to_device_csr(tables.doubles, False),
        apid=to_device(tables.apid),
        asign=to_device(tables.asign),
        singles_sell=to_device(tables.singles_sell),
        doubles_sell=_to_device_doubles_sell(tables.doubles_sell, False),
    )


def _to_device_beta(tables: BetaTables, upload_positions: bool) -> BetaTables:
    if upload_positions:
        return to_device(tables)

    # Beta singles still require orbital positions on device for cross-sector kernels.
    return BetaTables(
        singles=_to_device_csr(tables.singles, True),
        doubles=_to_device_csr(tables.doubles, False),
    )


def build_tile_tables(
    self_tables: dict,
    alpha_bra,
    beta_bra,
    coords: tuple,
    alpha_peers: dict,
    beta_peers: dict,
    source_coords: dict,
    flip_masks: dict,
    options: TableOptions,
    threads: int = 1,
    keep_host: bool = False,
) -> tuple:
    """Build host connection tables for all peer coordinates and upload them to the GPU."""
    started = time.perf_counter()
    coord_alpha, coord_beta = coords
    host_alpha = {
        coord_alpha: alpha_tables(
            self_tables["alpha2"], self_tables["alpha4"], alpha_bra, options
        )
    }

    for coord in sorted(alpha_peers):
        built = _build_axis_connection_tables(
            alpha_bra,
            alpha_peers[coord],
            flip_masks["alpha2"],
            flip_masks["alpha4"],
            threads,
            gpu=True,
        )
        host_alpha[coord] = alpha_tables(
            built["csr2"], built["csr4"], alpha_bra, options
        )

    # Alias beta tables to matching alpha tables on host and device when bra strings
    # and flip masks are identical, halving construction work and HBM usage.
    same_bra_masks = (
        np.array_equal(alpha_bra, beta_bra)
        and flip_masks["alpha2"] == flip_masks["beta2"]
        and flip_masks["alpha4"] == flip_masks["beta4"]
    )
    beta_match_alpha = {}

    if same_bra_masks:
        beta_match_alpha[coord_beta] = coord_alpha

        for cb in sorted(beta_peers):
            b_src = beta_peers[cb]

            if np.array_equal(b_src, alpha_bra):
                beta_match_alpha[cb] = coord_alpha
            else:
                for ca in sorted(alpha_peers):
                    if np.array_equal(b_src, alpha_peers[ca]):
                        beta_match_alpha[cb] = ca
                        break

    if coord_beta in beta_match_alpha:
        matched = host_alpha[beta_match_alpha[coord_beta]]
        host_beta = {coord_beta: BetaTables(matched.singles, matched.doubles)}
    else:
        host_beta = {
            coord_beta: beta_tables(self_tables["beta2"], self_tables["beta4"])
        }

    for coord in sorted(beta_peers):
        if coord in beta_match_alpha:
            matched = host_alpha[beta_match_alpha[coord]]
            host_beta[coord] = BetaTables(matched.singles, matched.doubles)
        else:
            built = _build_axis_connection_tables(
                beta_bra,
                beta_peers[coord],
                flip_masks["beta2"],
                flip_masks["beta4"],
                threads,
                gpu=True,
            )
            host_beta[coord] = beta_tables(built["csr2"], built["csr4"])

    host_seconds = time.perf_counter() - started
    started = time.perf_counter()

    alpha = {
        coord: _to_device_alpha(tables, options.upload_positions)
        for coord, tables in host_alpha.items()
    }
    beta = {}

    for coord, tables in host_beta.items():
        if coord in beta_match_alpha:
            a_dev = alpha[beta_match_alpha[coord]]

            if a_dev.singles.positions[0] is not None:
                b_pos = a_dev.singles.positions
            else:
                b_pos = to_device(tables.singles.positions)

            beta[coord] = BetaTables(
                Csr(a_dev.singles.ptr, a_dev.singles.j, b_pos),
                a_dev.doubles,
            )
        else:
            beta[coord] = _to_device_beta(tables, options.upload_positions)

    sources = {
        rank: SourceTables(alpha[ca], beta[cb])
        for rank, (ca, cb) in source_coords.items()
    }
    upload_seconds = time.perf_counter() - started

    if keep_host:
        host_sources = {
            rank: SourceTables(host_alpha[ca], host_beta[cb])
            for rank, (ca, cb) in source_coords.items()
        }
        return (
            TileTables(alpha, beta, sources),
            TileTables(host_alpha, host_beta, host_sources),
            host_seconds,
            upload_seconds,
        )

    return TileTables(alpha, beta, sources), host_seconds, upload_seconds


def alpha_tables(
    singles: tuple, doubles: tuple, row_alpha, options: TableOptions
) -> AlphaTables:
    """Build host ``AlphaTables`` (CSR + SELL layouts and optional factored metadata)."""
    a2_ptr, a2_j, a2_p0, a2_p1 = singles[:4]
    a4_ptr, a4_j, a4_p0, a4_p1, a4_p2, a4_p3 = doubles
    tables = dict(singles=_csr(singles[:4]), doubles=_csr(doubles))
    sell = _alpha4_sell(
        a4_ptr,
        a4_j,
        a4_p0,
        a4_p1,
        a4_p2,
        a4_p3,
        pack_positions=options.upload_positions,
    )
    tables["doubles_sell"] = DoublesSell(sell[0], sell[1], sell[2], tuple(sell[3:]))

    if options.factored:
        apid, asign = _alpha2_apid_asign(
            a2_ptr, a2_p0, a2_p1, row_alpha, options.num_alpha
        )
        tables["apid"], tables["asign"] = _host(apid, np.int32), _host(asign, np.int8)
        tables["singles_sell"] = SinglesSell(*_alpha2_sell(a2_ptr, a2_j, apid, asign))

    return AlphaTables(**tables)


def beta_tables(singles: tuple, doubles: tuple) -> BetaTables:
    """Build host ``BetaTables`` from single- and double-excitation CSR tuples."""
    return BetaTables(_csr(singles[:4]), _csr(doubles))


def to_device(value):
    """Recursively copy NumPy arrays inside dataclasses and tuples to CuPy device arrays."""
    import cupy  # noqa: PLC0415

    if dataclasses.is_dataclass(value):
        return dataclasses.replace(
            value,
            **{
                field.name: to_device(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        )

    if isinstance(value, tuple):
        return tuple(to_device(item) for item in value)

    if isinstance(value, np.ndarray):
        return cupy.asarray(value)

    return value


def _array_bytes(value, seen: set) -> int:
    """Recursively sum unique array byte sizes, deduplicating aliased device pointers."""
    if value is None:
        return 0

    if dataclasses.is_dataclass(value):
        return sum(
            _array_bytes(getattr(value, field.name), seen)
            for field in dataclasses.fields(value)
        )

    if isinstance(value, tuple):
        return sum(_array_bytes(item, seen) for item in value)

    if hasattr(value, "data") and hasattr(value.data, "ptr"):
        addr = int(value.data.ptr)
    else:
        addr = id(value)

    key = (type(value), addr, int(value.nbytes))

    if key in seen:
        return 0

    seen.add(key)
    return int(value.nbytes)


def array_bytes(value) -> int:
    """Return total unique bytes held by arrays nested in ``value``."""
    return _array_bytes(value, set())


def arm_cache_sizes(lengths: ArmCacheLengths, num_alpha: int, num_beta: int) -> dict:
    """Return element counts for each same-sector arm cache array."""
    return dict(
        aaaa=lengths.aaaa,
        bbbb=lengths.bbbb,
        aa_c0=lengths.aa,
        aa_cpb=lengths.aa * num_beta,
        bb_c0=lengths.bb,
        bb_cpb=lengths.bb * num_alpha,
    )


def hbm_fit_error(
    predicted: dict,
    free_bytes: int,
    total_bytes: int,
    fraction: float,
    pending: Optional[dict] = None,
) -> Optional[str]:
    """Check whether predicted (and optional pending) allocations fit in HBM."""
    if pending is None:
        total = sum(predicted.values())

        if total <= fraction * free_bytes:
            return None

        return (
            f"predicted={total} B exceeds {fraction:.0%} of free_bytes={free_bytes} B "
            f"(total={total_bytes} B). Breakdown: {predicted}."
        )

    resident = sum(predicted.values())
    later = sum(pending.values())

    if later <= fraction * free_bytes and resident + later <= total_bytes:
        return None

    return (
        f"pending={later} B (to allocate) against {fraction:.0%} of "
        f"free_bytes={free_bytes} B, resident={resident} B, "
        f"total={total_bytes} B. Pending: {pending}. Resident: {predicted}."
    )


def values_on_edges(
    gpu_ptr, gpu_columns, host_offsets, host_columns, host_values
) -> np.ndarray:
    """Map host-computed CSR edge values onto the GPU CSR edge order."""
    width = (
        int(
            max(
                int(np.max(gpu_columns, initial=0)),
                int(np.max(host_columns, initial=0)),
            )
        )
        + 1
    )
    gpu_keys = _row_keys(gpu_ptr, gpu_columns, width)
    host_keys = _row_keys(host_offsets, host_columns, width)
    order = np.argsort(host_keys, kind="stable")
    host_keys, host_values = (
        host_keys[order],
        np.asarray(host_values, dtype=np.float64)[order],
    )
    values = np.zeros(gpu_keys.size)

    if host_keys.size == 0:
        return values

    position = np.minimum(np.searchsorted(host_keys, gpu_keys), host_keys.size - 1)
    matched = host_keys[position] == gpu_keys

    if int(np.count_nonzero(matched)) != host_keys.size:
        raise ValueError("a host connection has no GPU connection")

    values[matched] = host_values[position[matched]]
    return values


def pair_table(factors: np.ndarray, orbitals: int, tolerance: float) -> np.ndarray:
    """Convert direction-symmetric core pair factors into GPU upper-triangular pair order."""
    num_pairs = orbitals * (orbitals - 1) // 2
    table = np.zeros((factors.shape[0], num_pairs))

    if num_pairs == 0 or factors.size == 0:
        return table

    forward, backward = factors[:, 0::2], factors[:, 1::2]

    if np.abs(forward - backward).max() > tolerance * max(np.abs(factors).max(), 1.0):
        raise ValueError(
            "a same-sector cross factor depends on the excitation direction"
        )

    gpu, core = _pair_ids(orbitals)
    table[:, gpu] = forward[:, core]
    return table


PAIR_TABLE_CHUNK_BYTES = 1 << 30


def pair_table_rows(num_pairs: int, chunk_bytes: int = PAIR_TABLE_CHUNK_BYTES) -> int:
    """Return the number of rows per chunk to stay within ``chunk_bytes``."""
    return max(1, int(chunk_bytes) // max(1, 8 * 2 * int(num_pairs) * 8))


def chunked_pair_table(
    factors_of,
    rows: int,
    orbitals: int,
    tolerance: float,
    chunk_rows: int,
    transpose: bool = False,
) -> np.ndarray:
    """Build a pair table in row chunks to bound peak host memory."""
    num_pairs = orbitals * (orbitals - 1) // 2
    shape = (num_pairs, rows) if transpose else (rows, num_pairs)
    table = np.zeros(shape)

    if num_pairs == 0 or rows == 0:
        return table

    gpu, core = _pair_ids(orbitals)
    largest = asymmetry = None

    for start in range(0, rows, max(1, int(chunk_rows))):
        stop = min(rows, start + max(1, int(chunk_rows)))
        factors = factors_of(start, stop)
        forward, backward = factors[:, 0::2], factors[:, 1::2]

        if factors.size and largest is None:
            largest = np.abs(factors).max()
            asymmetry = np.abs(forward - backward).max()
        elif factors.size:
            largest = np.maximum(largest, np.abs(factors).max())
            asymmetry = np.maximum(asymmetry, np.abs(forward - backward).max())

        if transpose:
            table[gpu, start:stop] = forward[:, core].T
        else:
            table[start:stop, gpu] = forward[:, core]

        del factors, forward, backward

    if largest is not None and asymmetry > tolerance * max(largest, 1.0):
        raise ValueError(
            "a same-sector cross factor depends on the excitation direction"
        )

    return table


def aabb_coefficients(
    cross_sector: np.ndarray, num_alpha: int, num_beta: int
) -> np.ndarray:
    """Reorder mixed-spin cross-sector coefficients into flattened ``(beta_pair, alpha_pair)`` order."""
    alpha_pairs = num_alpha * (num_alpha - 1) // 2
    beta_pairs = num_beta * (num_beta - 1) // 2
    coefficients = np.zeros((beta_pairs, alpha_pairs))

    if alpha_pairs == 0 or beta_pairs == 0:
        return coefficients.reshape(-1)

    alpha_gpu, alpha_core = _pair_ids(num_alpha)
    beta_gpu, beta_core = _pair_ids(num_beta)
    coefficients[np.ix_(beta_gpu, alpha_gpu)] = cross_sector[
        np.ix_(2 * beta_core, 4 * alpha_core)
    ]
    return coefficients.reshape(-1)


def _pair_ids(orbitals: int) -> tuple:
    """Return matching ``(gpu_pair_id, core_pair_id)`` index arrays for ``orbitals``."""
    high = np.array([q for q in range(orbitals) for _ in range(q)], dtype=np.int64)
    low = np.array([p for q in range(orbitals) for p in range(q)], dtype=np.int64)
    return low * (2 * orbitals - low - 1) // 2 + (high - low - 1), high * (
        high - 1
    ) // 2 + low


def _row_keys(offsets, columns, width: int) -> np.ndarray:
    offsets = np.asarray(offsets, dtype=np.int64)
    rows = np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))
    return rows * width + np.asarray(columns, dtype=np.int64)[: rows.size]


def _csr(arrays: tuple) -> Csr:
    return Csr(
        _host(arrays[0], np.int64),
        _host(arrays[1], np.int32),
        tuple(_host(position, np.uint8) for position in arrays[2:]),
    )


def _host(array, dtype) -> np.ndarray:
    host = np.ascontiguousarray(array)

    if host.dtype != np.dtype(dtype):
        host = host.astype(dtype, copy=False)

    return host


def _alpha2_apid_asign(a2_ptr, a2_p0, a2_p1, row_alpha_dets, num_alpha):
    ptr = np.ascontiguousarray(a2_ptr, dtype=np.int64)
    nnz = int(ptr[-1])
    p0 = np.asarray(a2_p0, dtype=np.int64)[:nnz]
    p1 = np.asarray(a2_p1, dtype=np.int64)[:nnz]

    if p0.size < nnz or p1.size < nnz:
        raise ValueError("alpha2 positions shorter than CSR row pointers")

    m = np.int64(num_alpha)
    apid = (p0 * (2 * m - p0 - 1) // 2 + (p1 - p0 - 1)).astype(np.int32)
    counts = np.diff(ptr)
    row = np.repeat(np.arange(len(ptr) - 1, dtype=np.int64), counts)
    a_val = np.asarray(row_alpha_dets, dtype=np.uint64)[row]
    return apid, between_parity_w(a_val, p0, p1)


def _sell_slices(ptr, warp=SELL_SLICE_ROWS):
    ptr = np.ascontiguousarray(ptr, dtype=np.int64)
    n_rows = len(ptr) - 1
    row_len = np.diff(ptr)
    n_slice = (n_rows + warp - 1) // warp
    padded = np.zeros(n_slice * warp, dtype=np.int64)
    padded[:n_rows] = row_len
    slice_w = padded.reshape(n_slice, warp).max(axis=1)
    off = np.zeros(n_slice + 1, dtype=np.int64)
    off[1:] = np.cumsum(slice_w * warp)

    if int(off[-1]) > SELL_MAX_SLOTS:
        raise OverflowError(
            f"SELL layout needs {int(off[-1])} padded entries, beyond {SELL_MAX_SLOTS}"
        )

    return off, row_len


def _sell_layout(ptr, warp=SELL_SLICE_ROWS):
    off, row_len = _sell_slices(ptr, warp)
    rows = np.repeat(np.arange(len(row_len), dtype=np.int64), row_len)
    k = np.arange(len(rows), dtype=np.int64) - np.asarray(ptr)[rows]
    return off, row_len, off[rows // warp] + k * warp + (rows % warp)


def _alpha2_sell(a2_ptr, a2_j, apid, asign, warp=SELL_SLICE_ROWS):
    ptr = np.ascontiguousarray(a2_ptr, dtype=np.int64)
    off, row_len = _sell_slices(ptr, warp)
    nnz = int(ptr[-1])
    apid = np.ascontiguousarray(apid, dtype=np.int32)[:nnz]
    asign = np.ascontiguousarray(asign, dtype=np.int8)[:nnz]

    if apid.size < nnz or asign.size < nnz:
        raise ValueError("invalid packed SELL payload")

    if apid.size and (int(apid.max()) > CROSS_MAX_PAIR or int(apid.min()) < 0):
        raise ValueError("alpha2 pair-id exceeds the 16-bit mode-10 field")

    if asign.size and not np.all((asign == -1) | (asign == 1)):
        raise ValueError("alpha2 asign not in {-1,+1}")

    pack = scatter_sell(
        ptr, off, np.ascontiguousarray(a2_j, dtype=np.int32), warp, apid, asign
    )
    return off, row_len.astype(np.int32), pack


def _alpha4_sell(
    a4_ptr,
    a4_j,
    a4_p0,
    a4_p1,
    a4_p2,
    a4_p3,
    warp=SELL_SLICE_ROWS,
    pack_positions: bool = True,
):
    ptr = np.ascontiguousarray(a4_ptr, dtype=np.int64)
    off, row_len = _sell_slices(ptr, warp)
    columns = scatter_sell(ptr, off, np.ascontiguousarray(a4_j, dtype=np.int32), warp)
    positions = (None,) * 4

    if pack_positions:
        positions = tuple(
            scatter_sell(ptr, off, np.ascontiguousarray(position, dtype=np.uint8), warp)
            for position in (a4_p0, a4_p1, a4_p2, a4_p3)
        )

    return off, row_len.astype(np.int32), columns, *positions
