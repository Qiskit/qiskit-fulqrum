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


"""Bitmap group index: finds connected determinant groups on the GPU during each matvec."""

from collections import namedtuple
from math import comb

import cupy
import numpy as np

from ..common.wide import unpack_ints
from . import kernel_launch
from .device import ChunkClassView

# GPU memory for the groups of one batch of keys. A larger key still gets what it needs.
SCRATCH_BYTES = 128 << 20
MIXED = 4
# The counters of find_groups.cu: the group count, then two values for each size bucket.
NUM_BUCKETS = 7
NUM_COUNTERS = 1 + 2 * NUM_BUCKETS
MAX_INT32 = (1 << 31) - 1
MAX_UINT32 = (1 << 32) - 1
# A mixed-group mask holds at most 64 alpha strings and counts at most 127 beta strings.
MAX_MIXED_ALPHA = 64
MAX_MIXED_BETA = 127
WORD_MASK = (1 << 64) - 1
# Relative GPU times, fitted to measured batches.
WORD_WORK = 0.4
MEMBER_WORK = 2.5
PAIR_WORK = 0.04

# Per batch: the key range, then the totals of its keys.
Batch = namedtuple("Batch", "cls first last cells words dets shared groups members")


def most_strings(index, cls):
    """Return the maximum number of strings sharing a single key in class ``cls``."""
    return int(np.diff(index.table_views(cls)["string_start"]).max(initial=0))


def unsupported_reason(index):
    """Return an error reason if ``index`` exceeds GPU mixed-group limits, else None."""
    alpha, beta = most_strings(index, 0), most_strings(index, 2)
    if alpha <= MAX_MIXED_ALPHA and beta <= MAX_MIXED_BETA:
        return None
    return (
        f"{alpha} alpha strings and {beta} beta strings share one single-change key; "
        f"the bitmap index supports at most {MAX_MIXED_ALPHA} and {MAX_MIXED_BETA}"
    )


def upload(array):
    """Return a GPU copy of a NumPy array. Unlike ``cupy.asarray``, keeps no pinned host memory."""
    out = cupy.empty(array.shape, dtype=array.dtype)
    out.set(np.ascontiguousarray(array))
    return out


class _ClassKeys:
    """Per-key metadata and GPU table pointers for one group class.

    Per-key NumPy arrays: ``cells``, ``words``, ``dets``, ``shared`` (upper bound on
    cells with >=2 determinants), ``groups``, and ``members``.
    """

    def __init__(self, views, table):
        self.table = table
        self.cells = np.diff(views["cell_start"])
        self.words = views["num_words"].copy()
        self.dets = views["num_dets"].copy()
        self.shared = np.minimum(self.cells, self.dets // 2)
        self.groups = np.zeros(self.cells.size, dtype=np.int64)
        self.members = np.zeros(self.cells.size, dtype=np.int64)

    def rank_range(self, rank, size):
        """Return ``(first, last)`` key slice balancing estimated GPU work across ``size`` ranks."""
        pairs = self.members**2 / np.maximum(self.groups, 1)
        work = WORD_WORK * self.words + MEMBER_WORK * self.members + PAIR_WORK * pairs
        total = np.concatenate(([0.0], np.cumsum(work)))
        first, last = np.searchsorted(
            total, total[-1] * np.arange(rank, rank + 2) / size
        )
        return int(first), int(last) if rank + 1 < size else work.size


class GroupFinder:
    """Finds connected determinant groups on the GPU, one key batch at a time.

    Args:
        index: ``BitmapIndex`` of all determinants.
        scratch_bytes: Target GPU scratch budget per batch.
        rank: Rank index; only this rank's key slice is yielded.
        size: Total number of ranks partitioning the keys.

    Attributes:
        kinds: ``(alpha_kind, beta_kind)`` key kinds.
        num_groups: Total groups across all classes and ranks.
        num_members: Total group members across all classes and ranks.

    Raises:
        ValueError: If key sharing exceeds GPU limits (see ``unsupported_reason``).
    """

    def __init__(self, index, scratch_bytes=SCRATCH_BYTES, rank=0, size=1):
        reason = unsupported_reason(index)
        if reason is not None:
            raise ValueError(reason)
        self.kinds = index.kinds
        self._keys_per_beta = index.keys_per_beta
        self._arrays = {
            name: self._upload(view) for name, view in index.bitmap_views().items()
        }
        self._bitmaps = {name: a.data.ptr for name, a in self._arrays.items()}
        classes = []
        largest_orbital = 0
        for cls in range(MIXED):
            views = index.table_views(cls)
            table = {}
            for name in (
                "string_start",
                "strings",
                "orbitals",
                "word_start",
                "cell_start",
            ):
                array = self._upload(views[name])
                self._arrays[cls, name] = array
                table[name] = array.data.ptr
            classes.append(_ClassKeys(views, table))
            orbitals = views["orbitals"]
            largest_orbital = max(
                largest_orbital,
                int(np.maximum(orbitals & 0xFF, orbitals >> 8 & 0x7F).max(initial=0)),
            )
        classes.append(_ClassKeys(index.table_views(0), classes[0].table))
        for name in ("string_start", "strings", "orbitals"):
            self._bitmaps["beta_" + name] = classes[2].table[name]
        self._tables = [keys.table for keys in classes]

        # A 32-bit mask holds 32 alpha strings and counts up to 31 beta strings.
        self._wide_masks = most_strings(index, 0) > 32 or most_strings(index, 2) > 31
        self._wide_orbitals = largest_orbital >= 64
        self._counters = cupy.zeros(NUM_COUNTERS, dtype=np.int32)
        self._scratch = None
        self._rows_buffer = None
        self._count_groups(classes, scratch_bytes)
        self._batches = [
            batch
            for cls, keys in enumerate(classes)
            for batch in self._split(
                cls, keys, scratch_bytes, keys.rank_range(rank, size)
            )
            if batch.groups
        ]
        self._allocate(self._batches)
        self._values = [self._launch_values(batch) for batch in self._batches]
        self._bucket_sizes = [None] * len(self._batches)

    @staticmethod
    def _upload(view):
        return upload(view) if view.size else cupy.zeros(1, dtype=view.dtype)

    def _split(self, cls, keys, scratch_bytes, key_range):
        """Partition ``key_range`` into ``Batch``es fitting within ``scratch_bytes`` of scratch."""
        if cls == MIXED:
            cost = (8 if self._wide_masks else 4) * keys.cells
            slots_per_cell = max(1, self._keys_per_beta)
        else:
            cost = keys.cells // 64 * 24 + 4 * keys.shared + 2 * keys.dets
            slots_per_cell = 1
        cost = cost + 16 * keys.groups + 8 * keys.members
        max_cells = MAX_INT32 // slots_per_cell
        totals = [
            np.concatenate(([0], np.cumsum(values, dtype=np.int64)))
            for values in (
                keys.cells,
                keys.words,
                keys.dets,
                keys.shared,
                keys.groups,
                keys.members,
            )
        ]
        cost_total = np.concatenate(([0], np.cumsum(cost, dtype=np.int64)))

        batches = []
        first, end = key_range
        while first < end:
            last = min(
                end + 1,
                np.searchsorted(cost_total, cost_total[first] + scratch_bytes, "right"),
                np.searchsorted(totals[0], totals[0][first] + max_cells, "right"),
                np.searchsorted(totals[1], totals[1][first] + MAX_UINT32, "right"),
            )
            last = max(int(last) - 1, first + 1)
            batch = Batch(cls, first, last, *(int(t[last] - t[first]) for t in totals))
            if batch.cells > max_cells or batch.words > MAX_UINT32:
                raise OverflowError(
                    "The determinants have too many strings for the bitmap index"
                )
            batches.append(batch)
            first = last
        return batches

    def _buffers(self, batch):
        """Return the scratch buffers of a batch, as bytes by name."""
        cell_words = batch.cells // 64
        sizes = {
            "word_key": 4 * cell_words,
            "block_string": 8 * ((batch.words - 1) // 64 + 2),
        }
        if batch.cls == MIXED:
            sizes["masks"] = (8 if self._wide_masks else 4) * batch.cells
        else:
            sizes["seen"] = sizes["shared"] = 8 * cell_words
            sizes["first_shared"] = 4 * (cell_words + 1)
            sizes["cell_dets"] = 4 * (batch.shared + 1)
            sizes["dets"] = 2 * batch.dets
        sizes["found"] = sizes["found_size"] = sizes["groups"] = 4 * batch.groups
        sizes["offsets"] = 4 * (batch.groups + 1)
        sizes["members"] = 8 * batch.members
        sizes["scan_scratch"] = kernel_launch.group_offsets_scratch_bytes(
            max(cell_words + 1, batch.shared + 1, batch.groups)
        )
        return {name: (size + 255) // 256 * 256 for name, size in sizes.items()}

    def _allocate(self, batches):
        self._scratch = None
        self._rows_buffer = None
        self._scratch = cupy.empty(
            max((sum(self._buffers(b).values()) for b in batches), default=0),
            dtype=np.uint8,
        )

    def _launch_values(self, batch):
        """Return the fields of the ``FsKeyBatch`` of a batch."""
        values = dict(self._bitmaps)
        values.update(self._tables[batch.cls])
        buffers = self._buffers(batch)
        address = self._scratch.data.ptr
        for name, size in buffers.items():
            values[name] = address
            address += size
        values.update(
            counters=self._counters.data.ptr,
            scan_scratch_bytes=buffers["scan_scratch"],
            first_key=batch.first,
            num_keys=batch.last - batch.first,
            num_cells=batch.cells,
            num_words=batch.words,
            max_shared=batch.shared,
            num_groups=batch.groups,
            cls=batch.cls,
            keys_per_beta=self._keys_per_beta,
            wide_masks=self._wide_masks,
            wide_orbitals=self._wide_orbitals,
        )
        return values

    def _count_groups(self, classes, scratch_bytes):
        """Populate per-key ``groups`` and ``members`` counts for each class via a count-only pass."""
        stream = cupy.cuda.get_current_stream()
        for cls, keys in enumerate(classes):
            batches = self._split(cls, keys, scratch_bytes, (0, keys.cells.size))
            if not batches:
                continue

            self._allocate(batches)
            groups = cupy.zeros(keys.cells.size, dtype=np.uint64)
            members = cupy.zeros(keys.cells.size, dtype=np.uint64)
            for batch in batches:
                values = self._launch_values(batch)
                values["key_groups"] = groups.data.ptr
                values["key_members"] = members.data.ptr
                kernel_launch.launch_find_groups(values, stream.ptr)
            keys.groups = cupy.asnumpy(groups).view(np.int64)
            keys.members = cupy.asnumpy(members).view(np.int64)

        self.num_groups = sum(int(keys.groups.sum()) for keys in classes)
        self.num_members = sum(int(keys.members.sum()) for keys in classes)

    def find(self, stream):
        """Yield ``(batch, fs_key_batch_dict, bucket_sizes)`` for each batch on ``stream``.

        Batches reuse one scratch buffer, so consume each batch on ``stream`` before advancing.
        Bucket sizes are read back once on the first call and cached.
        """
        for k, (batch, values) in enumerate(zip(self._batches, self._values)):
            kernel_launch.launch_find_groups(values, stream.ptr)
            kernel_launch.launch_write_groups(values, stream.ptr)
            if self._bucket_sizes[k] is None:
                counters = self._counters[1 : 1 + NUM_BUCKETS]
                self._bucket_sizes[k] = counters.get(stream=stream)
            yield batch, values, self._bucket_sizes[k]

    def group_views(self, stream):
        """Yield ``(class, ChunkClassView)`` for each batch; see ``find``."""
        for batch, values, bucket_sizes in self.find(stream):
            first = values["members"] - self._scratch.data.ptr
            members = self._scratch[first : first + 8 * batch.members].view(np.int32)
            with stream:
                self._rows_buffer = members[::2].copy()
            bucket_start = [0, *np.cumsum(bucket_sizes)]
            yield (
                batch.cls,
                ChunkClassView(
                    self._rows_buffer.data.ptr,
                    values["offsets"],
                    batch.members,
                    bucket_start,
                ),
            )

    def device_bytes(self):
        """Return the GPU memory of the bitmaps, the key tables and the scratch, in bytes."""
        arrays = (*self._arrays.values(), self._counters, self._scratch)
        return sum(array.nbytes for array in arrays)


class BitmapHost:
    """Host-side keys, local diagonal, and coefficient tables for one rank.

    Args:
        module: Width-specific host extension module.
        operator: QubitOperator.
        block: This rank's ``KeyBlock``.
        reference: Shared reference determinant strings across all ranks.
    """

    def __init__(self, module, operator, block, reference):
        self._keys = block.keys
        self.num_orbitals = block.num_orbitals
        self.num_rows = block.n_local
        self._values = module.OperatorValues(operator, block.keys, reference)
        self.diagonal = np.array(self._values.diagonal_view())

    def sorted_keys(self):
        return self._keys.copy()

    def table_views(self):
        return self._values.table_views()

    def release_tables(self):
        """Free the coefficient tables; ``table_views`` cannot be called after."""
        self._values = None


def sector_strings(words):
    """Unpack concatenated ``(alpha, beta)`` bitstring words into two Python ints."""
    return unpack_ints(np.array(words, dtype=np.uint64).reshape(2, -1))


def ordered_quads(num_orbitals):
    """Return the sets of four orbitals as ascending rows, in the order of their rank.

    The rank of ``a < b < c < d`` is ``C(d, 4) + C(c, 3) + C(b, 2) + a``.
    """
    rows = np.arange(num_orbitals, dtype=np.int32)[:, None]
    for size in range(2, 5):
        parts = [
            np.column_stack(
                (
                    rows[: comb(top, size - 1)],
                    np.full(comb(top, size - 1), top, np.int32),
                )
            )
            for top in range(size - 1, num_orbitals)
        ]
        rows = np.concatenate(parts) if parts else np.empty((0, size), np.int32)
    return rows


def pair_tables(tables, kinds, num_orbitals):
    """Build dense ``(singles, doubles, mixed)`` pair-element tables for ``FsPairTables``.

    ``mixed`` has 2 planes (same vs. opposite excitation direction), or 1 if they are equal.
    """
    num_pairs = num_orbitals * (num_orbitals - 1) // 2
    occupied = np.array(
        [
            [string >> k & 1 for k in range(num_orbitals)]
            for string in sector_strings(tables["reference"])
        ]
    )
    values = tables["single_value"].reshape(2, num_pairs, 2)[:, :, 0]
    deltas = tables["single_delta"].reshape(2, num_pairs, 2, 2, num_orbitals)[:, :, 0]
    singles = np.concatenate(
        (
            (values + (deltas * occupied).sum(axis=(2, 3)))[:, :, None],
            (deltas * (1 - 2 * occupied)).reshape(2, num_pairs, 2 * num_orbitals),
        ),
        axis=2,
    )
    # A union key holds both orbitals of a single change, which adds one sign.
    singles[np.array(kinds) == "union"] *= -1

    a, b, c, d = ordered_quads(num_orbitals).T
    values = tables["double_value"].reshape(2, -1, 3)
    doubles = np.zeros((2, num_pairs, num_pairs))
    for slot, (p, q, r, s) in enumerate(((a, b, c, d), (a, c, b, d), (a, d, b, c))):
        one, other = q * (q - 1) // 2 + p, s * (s - 1) // 2 + r
        doubles[:, one, other] = doubles[:, other, one] = values[:, :, slot]

    values = tables["mixed_value"].reshape(num_pairs, num_pairs, 2)
    scale = max(values.max(initial=0), -values.min(initial=0))
    difference = values[:, :, 0] - values[:, :, 1]
    equal = np.abs(difference, out=difference).max(initial=0) <= 1e-14 * scale
    del difference
    planes = [0] if equal else [0, 1]
    if kinds[0] != kinds[1]:
        planes.reverse()
    mixed = np.empty((len(planes), num_pairs, num_pairs))
    for out, plane in zip(mixed, planes):
        np.multiply(values[:, :, plane].T, 1 if kinds[0] == kinds[1] else -1, out=out)
    return singles, doubles, mixed


class BitmapLayout:
    """Device-side state and matvec driver for the bitmap group index.

    Args:
        host: This rank's ``BitmapHost``.
        finder: This rank's ``GroupFinder``.
        strings: ``(alpha_strings, beta_strings)`` as uint64 ``(n, W)`` arrays in string-id order.
        num_rows: Total vector length across all ranks (including padding, if any).
    """

    num_streamed = 0

    def __init__(self, host, finder, strings, num_rows):
        self.finder = finder
        self.key_words = strings[0].shape[1]
        self.num_rows = self.key_rows = num_rows
        self.num_own = host.num_rows
        self.kinds = [(0, num_rows, 0, num_rows, 0, num_rows)]
        self.halo_keys = cupy.empty(0, dtype=np.uint64)
        self.diagonal = upload(host.diagonal)

        tables = host.table_views()
        singles, doubles, mixed = pair_tables(tables, finder.kinds, host.num_orbitals)
        arrays = {
            "singles": singles,
            "doubles": doubles,
            "mixed": mixed,
            "alpha_strings": strings[0],
            "beta_strings": strings[1],
        }
        self._arrays = {name: upload(array) for name, array in arrays.items()}
        self._tables = {name: a.data.ptr for name, a in self._arrays.items()}
        alpha, beta = sector_strings(tables["reference"])
        self._tables.update(
            alpha_reference=(alpha & WORD_MASK, alpha >> 64),
            beta_reference=(beta & WORD_MASK, beta >> 64),
            opposite_offset=mixed[0].size if len(mixed) == 2 else 0,
            num_orbitals=host.num_orbitals,
            num_pairs=doubles.shape[1],
            string_words=self.key_words,
        )
        cupy.cuda.get_current_stream().synchronize()

    def group_views(self, stream):
        """Yield ``(class, view, row ranges)`` for each batch of groups."""
        for cls, view in self.finder.group_views(stream):
            yield cls, view, self.kinds[0][:4]

    def matvec(self, x, y, stream, binned=True, diagonal=True):
        """Launch ``y = H x`` (or ``y += H_offdiag x`` if ``diagonal=False``) on ``stream``.

        ``binned`` is accepted for interface compatibility and ignored.
        """
        if diagonal:
            kernel_launch.launch_diagonal(
                x.data.ptr,
                y.data.ptr,
                self.diagonal.data.ptr,
                self.num_own,
                stream.ptr,
            )
        for _, values, bucket_sizes in self.finder.find(stream):
            kernel_launch.launch_multiply_groups(
                values, self._tables, bucket_sizes, x.data.ptr, y.data.ptr, stream.ptr
            )

    def device_bytes(self):
        """Return the GPU memory of the layout, in bytes."""
        arrays = (self.diagonal, *self._arrays.values())
        return sum(array.nbytes for array in arrays) + self.finder.device_bytes()
