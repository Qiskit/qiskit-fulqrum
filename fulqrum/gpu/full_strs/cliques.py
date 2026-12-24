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


"""The GPU clique finder: finds the cliques of the determinants in every matvec."""

import logging
from collections import namedtuple

import cupy
import numpy as np

from . import kernel_launch
from .clique_class import CliqueClass, MaskBits
from .workspace import upload

logger = logging.getLogger(__name__)

# GPU memory for the cliques of one batch of parents. A larger parent still gets what it
# needs.
SCRATCH_BYTES = 128 << 20
# The mixed write uses one warp for each clique from this many members per clique on, fewer: one thread. This is the
# choice for batches too small to time; larger ones time both kernels once per bucket of members per clique.
WARP_WRITE_MEMBERS_PER_CLIQUE = 6.2
MIN_TIMED_MEMBERS = 1 << 16
WRITE_TIMING_REPEATS = 2
WRITE_KERNELS = ("auto", "timed", "thread", "warp")
ALPHA_SINGLE = CliqueClass.ALPHA_SINGLE
BETA_SINGLE = CliqueClass.BETA_SINGLE
MIXED = CliqueClass.MIXED
# The counters of find_cliques.cu: the clique count, then two values for each size
# bucket.
NUM_BUCKETS = 7
NUM_COUNTERS = 1 + 2 * NUM_BUCKETS
MAX_INT32 = (1 << 31) - 1
# A mixed-clique mask holds at most 128 alpha strings and counts at most 255 beta strings.
MAX_MIXED_ALPHA = 128
MAX_MIXED_BETA = 255
WORD_MASK = (1 << 64) - 1
# Relative GPU times, fitted to measured batches.
WORD_WORK = 0.4
MEMBER_WORK = 2.5
PAIR_WORK = 0.04

# Per batch: the parent range, then the totals of its parents.
Batch = namedtuple("Batch", "cls first last cells words dets shared cliques members")


class CliqueView:
    """The device cliques of one class of a batch: member rows, clique offsets and the bucket starts of the sizes."""

    def __init__(self, members, offsets, num_members, bucket_start):
        self.members = members
        self.offsets = offsets
        self.num_members = int(num_members)
        self.bucket_start = [int(value) for value in bucket_start]

    @property
    def num_cliques(self):
        return self.bucket_start[-1]


def most_strings(index, cls):
    """Return the most strings that share one parent of clique class ``cls``."""
    return int(np.diff(index.parent_views(cls)["string_start"]).max(initial=0))


def unsupported_reason(index, mixed=True, most_beta=None):
    """Return why the GPU cannot find the cliques of a ``BitmapIndex``, or None if it can.

    ``mixed=False`` skips the limits of the mixed class. ``most_beta`` gives the most beta strings that share a
    parent, if the index does not have the beta tables.
    """
    if not mixed:
        return None
    alpha = most_strings(index, ALPHA_SINGLE)
    beta = most_strings(index, BETA_SINGLE) if most_beta is None else most_beta
    if alpha <= MAX_MIXED_ALPHA and beta <= MAX_MIXED_BETA:
        return None
    return (
        f"{alpha} alpha strings and {beta} beta strings share one single-change "
        "parent; "
        f"the bitmap index supports at most {MAX_MIXED_ALPHA} and {MAX_MIXED_BETA}"
    )


class _ClassParents:
    """The parents of one clique class.

    ``table`` holds the GPU addresses of the parent table. ``cells``, ``words``,
    ``dets``, ``shared``, ``cliques`` and ``members`` are NumPy arrays with one value
    for each parent. ``shared`` is an upper bound of the cells with at least two
    determinants.
    """

    def __init__(self, views, table):
        self.table = table
        self.cells = np.diff(views["cell_start"])
        self.words = views["num_words"].copy()
        self.dets = views["num_dets"].copy()
        self.shared = np.minimum(self.cells, self.dets // 2)
        self.cliques = np.zeros(self.cells.size, dtype=np.int64)
        self.members = np.zeros(self.cells.size, dtype=np.int64)
        self.pairs = np.zeros(self.cells.size, dtype=np.int64)

    def rank_range(self, rank, size):
        """Return the first and the last parent of a rank. All ranks get about the same work."""
        pairs = self.members**2 / np.maximum(self.cliques, 1)
        work = WORD_WORK * self.words + MEMBER_WORK * self.members + PAIR_WORK * pairs
        total = np.concatenate(([0.0], np.cumsum(work)))
        first, last = np.searchsorted(
            total, total[-1] * np.arange(rank, rank + 2) / size
        )
        return int(first), int(last) if rank + 1 < size else work.size


class Scratch:
    """One GPU byte buffer that several ``CliqueFinder`` objects of a rank share.

    The buffer grows to the largest request. Call ``CliqueFinder.rebind`` on every finder after the last
    one is built, because a growing buffer moves.

    It also holds the choice of the mixed write kernel of the build. ``write_kernel`` is
    ``"auto"`` (the rule for small batches, a timed choice per bucket for large ones),
    ``"timed"`` (a timed choice at any size), ``"thread"`` or ``"warp"`` (that kernel
    for every mixed batch). ``write_choices`` maps (mask bits, bucket of members per
    clique) to the figures of the timed choice. With ``verbose`` the finder logs each
    new choice.
    """

    def __init__(self, write_kernel="auto", verbose=False):
        if write_kernel not in WRITE_KERNELS:
            raise ValueError(
                f"write_kernel must be one of {WRITE_KERNELS}, got {write_kernel!r}"
            )
        self.array = cupy.empty(0, dtype=np.uint8)
        self.write_kernel = write_kernel
        self.verbose = bool(verbose)
        self.write_choices = {}

    def ensure(self, nbytes):
        """Make the buffer at least ``nbytes`` long."""
        if nbytes > self.array.size:
            self.array = None
            self.array = cupy.empty(nbytes, dtype=np.uint8)

    @property
    def nbytes(self):
        return 0 if self.array is None else self.array.nbytes


class CliqueFinder:
    """Finds the cliques of every class on the GPU, one batch of parents at a time.

    Args:
        index: The ``BitmapIndex`` of the determinants.
        scratch_bytes: The GPU memory for the cliques of one batch.
        rank: The finder yields the cliques of this rank only.
        size: The number of ranks that share the cliques.
        classes: The ``CliqueClass`` values to find, or their integers. ``None`` finds all five.
        scratch: A ``Scratch`` shared with other finders; ``None`` makes one of its own.
        shared: For ``classes=(CliqueClass.MIXED,)`` only: a finder that holds
            ``CliqueClass.BETA_SINGLE``. The mixed finder then borrows its beta tables
            and ``beta_parents``, uploads no bitmaps, finds no cliques, and gets its
            cliques per chunk from ``attach``.

    Attributes:
        kinds: The kinds of the alpha and the beta parents.
        num_cliques: The number of cliques of all classes and ranks.
        num_members: The number of clique members of all classes and ranks.

    Raises:
        ValueError: Too many strings share one parent; see ``unsupported_reason``.
    """

    def __init__(
        self, index, scratch_bytes=SCRATCH_BYTES, rank=0, size=1, classes=None, scratch=None, shared=None
    ):
        selected = tuple(range(MIXED + 1)) if classes is None else tuple(sorted(set(classes)))
        if not selected or selected[0] < 0 or selected[-1] > MIXED:
            raise ValueError(f"classes must be indices from 0 to {MIXED}, got {classes!r}")
        if shared is not None and selected != (MIXED,):
            raise ValueError("a shared finder serves the mixed class only")
        if shared is not None and shared._class_parents[BETA_SINGLE] is None:
            raise ValueError("the shared finder must hold CliqueClass.BETA_SINGLE")
        # The mixed class reads the alpha single and the beta single tables.
        loaded = set(selected)
        if MIXED in selected:
            loaded |= {ALPHA_SINGLE, BETA_SINGLE}
        if shared is not None:
            loaded.discard(BETA_SINGLE)
        if shared is not None:
            self._most_beta = shared._most_beta
        else:
            self._most_beta = (
                most_strings(index, BETA_SINGLE) if BETA_SINGLE in loaded else 0
            )
        reason = unsupported_reason(index, MIXED in selected, self._most_beta)
        if reason is not None:
            raise ValueError(reason)
        self.kinds = index.kinds
        self._parents_per_beta = shared._parents_per_beta if shared is not None else index.parents_per_beta
        views = {} if shared is not None else index.bitmap_views()
        self._arrays = {name: self._upload(view) for name, view in views.items()}
        if "alpha_start" in self._arrays:
            lines = self._arrays.pop("alpha_start")
            lines *= 8
            lines += self._arrays["alpha_words"].data.ptr
            self._arrays["alpha_lines"] = lines
        self._bitmaps = {name: a.data.ptr for name, a in self._arrays.items()}
        if shared is not None:
            self._bitmaps.update(alpha_lines=0, beta_start=0, beta_words=0)
            self._bitmaps["beta_parents"] = shared._bitmaps["beta_parents"]
        classes = []
        largest_orbital = 0
        for cls in range(MIXED):
            if cls not in loaded:
                classes.append(None)
                continue
            views = index.parent_views(cls)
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
            classes.append(_ClassParents(views, table))
            orbitals = views["orbitals"]
            largest_orbital = max(
                largest_orbital,
                int(np.maximum(orbitals & 0xFF, orbitals >> 8 & 0x7F).max(initial=0)),
            )
        if shared is not None:
            largest_orbital = max(largest_orbital, shared._largest_orbital)
        self._largest_orbital = largest_orbital
        if MIXED in selected:
            alpha_single = classes[ALPHA_SINGLE]
            parents = index.parent_views(ALPHA_SINGLE)
            classes.append(_ClassParents(parents, alpha_single.table))
            source = (
                shared._tables[BETA_SINGLE]
                if shared is not None
                else classes[BETA_SINGLE].table
            )
            for name in ("string_start", "strings", "orbitals"):
                self._bitmaps["beta_" + name] = source[name]
        else:
            classes.append(None)
            for name in ("string_start", "strings", "orbitals"):
                self._bitmaps["beta_" + name] = 0
        classes = [parents if cls in selected else None for cls, parents in enumerate(classes)]
        self._tables = [{} if parents is None else parents.table for parents in classes]

        # A 32-bit mask holds 32 alpha strings and counts up to 31 beta strings; a 64-bit mask 64 and 127.
        most_alpha = most_strings(index, ALPHA_SINGLE) if ALPHA_SINGLE in loaded else 0
        if MIXED not in selected or (most_alpha <= 32 and self._most_beta <= 31):
            self._mask_bits = MaskBits.BITS_32
        elif most_alpha <= 64 and self._most_beta <= 127:
            self._mask_bits = MaskBits.BITS_64
        else:
            self._mask_bits = MaskBits.BITS_128
        self._wide_orbitals = largest_orbital >= 64
        self._counters = cupy.zeros(NUM_COUNTERS, dtype=np.int32)
        self._pool = Scratch() if scratch is None else scratch
        self._scratch_bytes = scratch_bytes
        self._selected = selected
        if shared is not None:
            self._class_parents = classes
            self._tables = [
                {} if parents is None else parents.table for parents in classes
            ]
            self.num_cliques = self.num_members = 0
            self._batches, self._values, self._bucket_sizes = [], [], []
            return
        self._count_cliques(classes, scratch_bytes)
        self._batches = [
            batch
            for cls, parents in enumerate(classes)
            if parents is not None
            for batch in self._split(
                cls, parents, scratch_bytes, parents.rank_range(rank, size)
            )
            if batch.cliques
        ]
        self._allocate(self._batches)
        self._values = [self._launch_values(batch) for batch in self._batches]
        self._bucket_sizes = [None] * len(self._batches)

    @staticmethod
    def upload_bytes(index, classes=None):
        """Return the device bytes the constructor uploads from ``index``, by name,
        without cliques and scratch.

        The keys are ``"bitmaps"`` and the class numbers whose parent tables the classes
        read; an empty view takes one element. ``classes`` is as for the constructor.
        """
        selected = set(
            range(MIXED + 1) if classes is None else (int(cls) for cls in classes)
        )
        loaded = set(selected)
        if MIXED in selected:
            loaded |= {ALPHA_SINGLE, BETA_SINGLE}

        def size(views):
            return sum(max(view.size, 1) * view.dtype.itemsize for view in views)

        parts = {"bitmaps": size(index.bitmap_views().values())}
        for cls in sorted(loaded - {MIXED}):
            table = index.parent_views(cls)
            parts[cls] = size(
                table[name]
                for name in (
                    "string_start",
                    "strings",
                    "orbitals",
                    "word_start",
                    "cell_start",
                )
            )

        return parts

    @staticmethod
    def count_bytes(index, classes=None):
        """Return the most device bytes the constructor holds for counting cliques, on
        top of the uploads.

        The count walks the classes in order and makes three arrays of 8 bytes per
        parent of each; the arrays of the class before stay alive until each is
        replaced. ``classes`` is as for the constructor.
        """
        selected = set(
            range(MIXED + 1) if classes is None else (int(cls) for cls in classes)
        )
        sizes = [
            index.parent_views(cls)["cell_start"].size - 1
            for cls in range(MIXED)
            if cls in selected
        ]
        if MIXED in selected:
            sizes.append(index.parent_views(ALPHA_SINGLE)["cell_start"].size - 1)
        most, before = 0, 0
        for size in sizes:
            most = max(
                most,
                8 * size + 24 * before,
                16 * (size + before),
                24 * size + 8 * before,
            )
            before = size

        return most

    @property
    def _scratch(self):
        return self._pool.array

    @property
    def mask_bits(self):
        """The width in bits of the masks of the mixed batches: 32, 64 or 128."""
        return int(self._mask_bits)

    def rebind(self):
        """Point the launch fields at the current ``Scratch`` buffer, after another finder has grown it."""
        self._values = [self._launch_values(batch) for batch in self._batches]

    @staticmethod
    def _upload(view):
        return upload(view) if view.size else cupy.zeros(1, dtype=view.dtype)

    def _split(self, cls, parents, scratch_bytes, parent_range):
        """Return the batches of a parent range of ``_ClassParents``, each with about ``scratch_bytes``
        of scratch."""
        if cls == MIXED:
            cost = self._mask_bits.num_bytes * parents.cells
            slots_per_cell = max(1, self._parents_per_beta)
        else:
            cost = parents.cells // 64 * 24 + 4 * parents.shared + 2 * parents.dets
            slots_per_cell = 1
        cost = cost + 16 * parents.cliques + 8 * parents.members
        max_cells = MAX_INT32 // slots_per_cell
        totals = [
            np.concatenate(([0], np.cumsum(values, dtype=np.int64)))
            for values in (
                parents.cells,
                parents.words,
                parents.dets,
                parents.shared,
                parents.cliques,
                parents.members,
            )
        ]
        cost_total = np.concatenate(([0], np.cumsum(cost, dtype=np.int64)))

        batches = []
        first, end = parent_range
        while first < end:
            last = min(
                end + 1,
                np.searchsorted(cost_total, cost_total[first] + scratch_bytes, "right"),
                np.searchsorted(totals[0], totals[0][first] + max_cells, "right"),
            )
            last = max(int(last) - 1, first + 1)
            batch = Batch(cls, first, last, *(int(t[last] - t[first]) for t in totals))
            if batch.cells > max_cells:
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
            "word_parent": 4 * cell_words,
            "block_string": 8 * ((batch.words - 1) // 64 + 2),
        }
        if batch.cls == MIXED:
            sizes["masks"] = self._mask_bits.num_bytes * batch.cells
        else:
            sizes["seen"] = sizes["shared"] = 8 * cell_words
            sizes["first_shared"] = 4 * (cell_words + 1)
            sizes["cell_dets"] = 4 * (batch.shared + 1)
            sizes["dets"] = 2 * batch.dets
        sizes["found"] = sizes["found_size"] = sizes["cliques"] = 4 * batch.cliques
        sizes["offsets"] = 4 * (batch.cliques + 1)
        sizes["members"] = 8 * batch.members
        sizes["scan_scratch"] = kernel_launch.clique_offsets_scratch_bytes(
            max(cell_words + 1, batch.shared + 1, batch.cliques)
        )
        return {name: (size + 255) // 256 * 256 for name, size in sizes.items()}

    def _allocate(self, batches):
        self._pool.ensure(max((sum(self._buffers(b).values()) for b in batches), default=0))

    def _launch_values(self, batch, bitmaps=None):
        """Return the fields of the ``FsParentBatch`` of a batch; ``bitmaps`` replaces the bitmap addresses."""
        values = dict(self._bitmaps if bitmaps is None else bitmaps)
        values.update(self._tables[batch.cls])
        buffers = self._buffers(batch)
        address = self._scratch.data.ptr
        for name, size in buffers.items():
            values[name] = address
            address += size
        values.update(
            counters=self._counters.data.ptr,
            scan_scratch_bytes=buffers["scan_scratch"],
            first_parent=batch.first,
            num_parents=batch.last - batch.first,
            num_cells=batch.cells,
            num_words=batch.words,
            max_shared=batch.shared,
            num_cliques=batch.cliques,
            cls=batch.cls,
            parents_per_beta=self._parents_per_beta,
            mask_bits=int(self._mask_bits),
            wide_orbitals=self._wide_orbitals,
            write_warp=int(batch.cliques > 0 and batch.members >= WARP_WRITE_MEMBERS_PER_CLIQUE * batch.cliques),
        )
        return values

    def _count_cliques(self, classes, scratch_bytes, parent_range=None, bitmaps=None):
        """Set the clique and the member count of each parent of ``classes``, or only of the parents in
        ``parent_range``.

        Runs while the counts of the parents are zero, so the batches have no buffers for cliques.
        """
        stream = cupy.cuda.get_current_stream()
        for cls, parents in enumerate(classes):
            if parents is None:
                continue
            first, last = (
                (0, parents.cells.size) if parent_range is None else parent_range
            )
            batches = self._split(cls, parents, scratch_bytes, (first, last))
            if not batches:
                continue

            self._allocate(batches)
            cliques = cupy.zeros(parents.cells.size, dtype=np.uint64)
            members = cupy.zeros(parents.cells.size, dtype=np.uint64)
            pairs = cupy.zeros(parents.cells.size, dtype=np.uint64)
            for batch in batches:
                values = self._launch_values(batch, bitmaps)
                values["parent_cliques"] = cliques.data.ptr
                values["parent_members"] = members.data.ptr
                values["parent_pairs"] = pairs.data.ptr
                kernel_launch.launch_find_cliques(values, stream.ptr)
            for name, device in (("cliques", cliques), ("members", members), ("pairs", pairs)):
                getattr(parents, name)[first:last] = cupy.asnumpy(device).view(np.int64)[first:last]

        found = [parents for parents in classes if parents is not None]
        self._class_parents = classes
        self.num_cliques = sum(int(parents.cliques.sum()) for parents in found)
        self.num_members = sum(int(parents.members.sum()) for parents in found)

    def release_build_arrays(self):
        """Free the per-parent host arrays that only the build reads.

        Call after the last ``attach``. ``members`` and ``pairs`` stay, and
        ``parent_counts`` returns an empty ``cliques`` afterwards.
        """
        empty = np.empty(0, dtype=np.int64)
        for parents in self._class_parents:
            if parents is not None:
                parents.cells = parents.words = parents.dets = empty
                parents.shared = parents.cliques = empty

    def parent_counts(self, cls):
        """Return the ``(cliques, members, pairs)`` of each parent of class ``cls`` as int64 arrays.

        ``pairs`` is the number of ordered pairs of members that the multiplication uses: for the mixed class
        the pairs with another alpha and another beta string, for the other classes ``size * (size - 1)`` of
        each clique.
        """
        parents = self._class_parents[cls]
        if parents is None:
            raise ValueError(f"class {cls} was not selected")

        return parents.cliques, parents.members, parents.pairs

    def find(self, stream):
        """Yield ``(batch, FsParentBatch fields, bucket sizes)`` for each batch, with its cliques.

        Launch the work on a batch on ``stream`` before the next one: all batches share memory.
        Only the first call reads the bucket sizes from the GPU; they do not change.
        """
        yield from self._find(self._batches, self._values, self._bucket_sizes, stream)

    def _find(self, batches, values_list, bucket_sizes, stream):
        for k, (batch, values) in enumerate(zip(batches, values_list)):
            kernel_launch.launch_find_cliques(values, stream.ptr)
            self._write(batch, values, stream)
            if bucket_sizes[k] is None:
                counters = self._counters[1 : 1 + NUM_BUCKETS]
                bucket_sizes[k] = counters.get(stream=stream)
            yield batch, values, bucket_sizes[k]

    def _write(self, batch, values, stream):
        """Write the members of a batch with the kernel of ``Scratch.write_kernel``.

        With a timed choice, a mixed batch of a new bucket times the thread and the warp
        kernel and keeps the faster.
        """
        pool = self._pool
        if batch.cls == MIXED and pool.write_kernel in ("thread", "warp"):
            values["write_warp"] = int(pool.write_kernel == "warp")
            kernel_launch.launch_write_cliques(values, stream.ptr)

            return
        smallest = 1 if pool.write_kernel == "timed" else MIN_TIMED_MEMBERS
        if batch.cls == MIXED and batch.members >= smallest and batch.cliques > 0:
            bucket = (int(self._mask_bits), min(int(2 * batch.members // batch.cliques), 40))
            choice = pool.write_choices.get(bucket)
            values["write_warp"] = int(choice["warp"]) if choice is not None else values["write_warp"]
            kernel_launch.launch_write_cliques(values, stream.ptr)
            if choice is None:
                choice = pool.write_choices[bucket] = self._time_write(
                    batch, values, stream
                )
                values["write_warp"] = choice["warp"]
                if pool.verbose:
                    logger.info(
                        "Mixed write kernel: %d-bit masks, bucket %d: "
                        "thread %.3f ms, warp %.3f ms, chosen %s",
                        bucket[0],
                        bucket[1],
                        choice["thread_ms"],
                        choice["warp_ms"],
                        "warp" if choice["warp"] else "thread",
                        extra={"gpu_rank": 0},
                    )
                kernel_launch.launch_write_members(values, stream.ptr)

            return
        kernel_launch.launch_write_cliques(values, stream.ptr)

    def _time_write(self, batch, values, stream):
        """Return the choice for the bucket of ``batch``: both kernels write the same members, so the batch is written again."""
        spans = {0: [], 1: []}
        for _ in range(WRITE_TIMING_REPEATS):
            for warp in (0, 1):
                values["write_warp"] = warp
                start, end = cupy.cuda.Event(), cupy.cuda.Event()
                start.record(stream)
                kernel_launch.launch_write_members(values, stream.ptr)
                end.record(stream)
                spans[warp].append((start, end))
        stream.synchronize()
        millis = {warp: min(cupy.cuda.get_elapsed_time(a, b) for a, b in pairs) for warp, pairs in spans.items()}

        return {
            "warp": int(millis[1] < 0.95 * millis[0]),
            "thread_ms": millis[0],
            "warp_ms": millis[1],
            "cliques": int(batch.cliques),
            "members": int(batch.members),
        }

    def attach(self, alpha_lines, parent_range):
        """Count the mixed cliques of the parents in ``parent_range`` over the given alpha bitmaps; return their
        ``ChunkCliques``.

        Needs a finder with ``shared``. ``alpha_lines`` is a device array with the address of the first bitmap word
        of each string of the parent table; the words are device arrays that the caller keeps alive. The parent
        ranges of the calls must not overlap, because the counts of the parents stay in the finder.
        """
        bitmaps = dict(self._bitmaps, alpha_lines=alpha_lines.data.ptr)
        parents = self._class_parents[MIXED]
        self._count_cliques(
            self._class_parents, self._scratch_bytes, parent_range, bitmaps
        )
        batches = [
            batch
            for batch in self._split(MIXED, parents, self._scratch_bytes, parent_range)
            if batch.cliques
        ]
        self._allocate(batches)

        return ChunkCliques(self, batches, bitmaps)

    def clique_views(self, stream):
        """Yield ``(class, CliqueView)`` for each batch; see ``find``."""
        yield from self._views(self.find(stream), stream)

    def _views(self, found, stream):
        """Yield ``(class, CliqueView)`` for the ``(batch, values, bucket sizes)`` that ``found`` yields."""
        for batch, values, bucket_sizes in found:
            first = values["members"] - self._scratch.data.ptr
            members = self._scratch[first : first + 8 * batch.members].view(np.int32)
            with stream:
                rows = members[::2].copy()
            bucket_start = [0, *np.cumsum(bucket_sizes)]
            yield (
                batch.cls,
                CliqueView(
                    rows.data.ptr, values["offsets"], batch.members, bucket_start
                ),
            )

    def device_bytes(self):
        """Return the GPU memory of the bitmaps, the parent tables and the scratch, in bytes."""
        parts = self.device_breakdown()

        return parts["bitmaps"] + sum(parts["parent_tables"].values()) + parts["counters"] + parts["scratch"]

    def device_breakdown(self):
        """Return the GPU memory by owner: ``bitmaps``, ``parent_tables`` (by class), ``counters`` and ``scratch`` (the
        shared buffer, which other finders count as well)."""
        tables = {}
        bitmaps = 0
        for key, array in self._arrays.items():
            if isinstance(key, tuple):
                tables[key[0]] = tables.get(key[0], 0) + array.nbytes
            else:
                bitmaps += array.nbytes

        return {
            "bitmaps": bitmaps,
            "parent_tables": tables,
            "counters": self._counters.nbytes,
            "scratch": self._pool.nbytes,
        }


class ChunkCliques:
    """The mixed batches of one chunk of parents, over the bitmaps of the chunk. Made by ``CliqueFinder.attach``."""

    def __init__(self, finder, batches, bitmaps):
        self._finder = finder
        self._batches = batches
        self._bitmaps = bitmaps
        self._bucket_sizes = [None] * len(batches)
        self.rebind()

    def rebind(self):
        """Point the launch fields at the current ``Scratch`` buffer."""
        self._values = [self._finder._launch_values(batch, self._bitmaps) for batch in self._batches]

    def find(self, stream):
        """Yield ``(batch, FsParentBatch fields, bucket sizes)`` for each batch; see ``CliqueFinder.find``."""
        yield from self._finder._find(self._batches, self._values, self._bucket_sizes, stream)

    def clique_views(self, stream):
        """Yield ``(class, CliqueView)`` for each batch; see ``CliqueFinder.clique_views``."""
        yield from self._finder._views(self.find(stream), stream)
