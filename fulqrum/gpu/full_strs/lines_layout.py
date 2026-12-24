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


"""The line layouts on the GPU: same-spin classes of whole lines in two layouts, joined by transposes."""

import dataclasses
import logging
import resource
import time

import cupy
import numpy as np

from . import kernel_launch
from .clique_class import CliqueClass
from .cliques import WORD_MASK, CliqueFinder, Scratch
from .distribute import KeyBlock
from .host_build import default_build_bytes
from .host_words import host_module
from .lines import local_index, row_keys, row_keys_device
from .memory_estimate import check_index_memory
from .operator_tables import BitmapHost, pair_tables, sector_strings
from .mixed_chunks import MixedChunks
from .transposes import ROUND_BYTES, Transposes
from .diagonal import LineDiagonal
from .workspace import Workspace, upload

CLASSES = {
    "alpha": (CliqueClass.ALPHA_SINGLE, CliqueClass.ALPHA_DOUBLE),
    "beta": (CliqueClass.BETA_SINGLE, CliqueClass.BETA_DOUBLE),
}
CHUNK_BYTES = 256 << 20


logger = logging.getLogger(__name__)


def _pool_reference(transpose_bytes, chunk_bytes, planned):
    """Return the pinned bytes that the buffer sizes alone would give, or 0 if nothing
    is staged."""
    if not planned:
        return 0

    from ..distributed.backends.host_mpi import SLOTS  # noqa: PLC0415

    return SLOTS * (int(transpose_bytes) + int(chunk_bytes))


def _pinned_held():
    """Return the pinned bytes that the staging pool holds now."""
    from ..distributed.backends.host_mpi import pinned_bytes  # noqa: PLC0415

    return int(pinned_bytes())


def _free_bytes():
    return int(cupy.cuda.runtime.memGetInfo()[0])


def _peak_rss_bytes():
    return 1024 * int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _without_row_ids(rows):
    """Return ``rows`` with an empty ``row``, or ``None``; the layout never reads the
    row ids."""
    if rows is None:
        return None

    return dataclasses.replace(rows, row=np.empty(0, dtype=np.int32))


class LinesLayout:
    """The GPU data and the matvec of the line layouts of one rank.

    The alpha-line layout holds the determinants of the alpha strings of the rank and runs the beta classes and the
    diagonal; the beta-line layout holds those of its beta strings and runs the alpha classes. Both classes are complete
    inside one line.

    Args:
        comm: The communicator.
        operator: The operator.
        placement: The ``Placement`` of the rank.
        num_orbitals: The number of orbitals of one spin.
        alpha_kind, beta_kind: The parent kinds. The alpha kind is always ``"union"``; ``None`` and ``"union"`` are
            accepted. For the beta kind ``None`` selects the default.
        classes: The class names to run: any of ``"alpha"``, ``"beta"`` and ``"mixed"``. The mixed class needs
            a placement made with ``hold_all_betas=True``.
        overlap: If True, the transposes run on a second stream.
        scratch_bytes: The budget of the finder scratch of the rank; ``None`` takes the finder default.
        chunk_bytes: The most remote x bytes of a chunk of the mixed class.
        send_budget: The soft limit of the bytes a rank sends in one round of the mixed class.
        balance_parents: If True, the mixed parents are assigned by counted work; otherwise to the rank with most
            determinants.
        own_in_place: If True, the mixed class reads and adds the own lines in ``x_alpha_line`` and ``y_alpha_line``;
            otherwise it copies them.
        parent_cap: The most determinants of other ranks that a rank pulls for its mixed parents, as a factor of the
            mean of the plain rule; ``None`` is 1.2 from 4 ranks and no cap below, 0 or False no cap.
        chunk_plan: ``"bytes"`` fills each chunk up to the byte budget; ``"cap"``
            (default) also limits the predicted seconds of a chunk; ``"equal"`` cuts the
            parents of each rank into the same number of chunks of equal predicted
            seconds, so that the global rounds wait little for the slowest rank.
        stored_diagonal: If True, the diagonal is stored for each determinant; otherwise it is computed from the energies
            of the strings, unless the operator has diagonal terms on more than two orbitals.
        transpose_bytes: The most bytes of the transpose buffers together; the transposes run in as many rounds as that needs.
        mixed_weights: Three seconds per pair, member and batch that replace the
            measured weights of the mixed class.
        write_kernel: ``"auto"``, ``"timed"``, ``"thread"`` or ``"warp"``; see
            ``Scratch``.
        prepared: The ``PreparedTables`` of the rank. The layout uploads its tables,
            with the agreed numbers of planes, and then frees them.
    """

    def __init__(
        self,
        comm,
        operator,
        placement,
        num_orbitals,
        alpha_kind,
        beta_kind,
        classes,
        overlap,
        scratch_bytes=None,
        chunk_bytes=CHUNK_BYTES,
        send_budget=None,
        balance_parents=True,
        own_in_place=True,
        transpose_bytes=ROUND_BYTES,
        stored_diagonal=False,
        parent_cap=None,
        chunk_plan="cap",
        mixed_weights=None,
        write_kernel="auto",
        host_build_bytes=None,
        host_build_partition=True,
        buffer_budget_bytes=None,
        *,
        prepared,
    ):
        self._min_free = _free_bytes()
        self.doubles_planes, self.mixed_planes = prepared.plane_counts
        self.classes = tuple(classes)
        self.mixed = None
        self.num_alpha_line = len(placement.rows_alpha_line.dets)
        self.num_beta_line = len(placement.rows_beta_line.dets)
        self.num_orbitals = num_orbitals
        strings = placement.strings
        if alpha_kind not in (None, "union"):
            raise ValueError(f"the line layouts use the alpha kind 'union', got {alpha_kind!r}")
        kinds = ("union", beta_kind)
        stream = cupy.cuda.get_current_stream()
        copy = cupy.cuda.Stream(non_blocking=True) if overlap else stream
        self.copy_stream = copy
        self.build_seconds = {}
        lap_start = [time.perf_counter()]

        def lap(name):
            now = time.perf_counter()
            self.build_seconds[name] = now - lap_start[0]
            lap_start[0] = now

        self._rows = _without_row_ids(placement.rows_alpha_line)
        self._blocks_beta_line = [
            _without_row_ids(block) for block in placement.blocks_beta_line
        ]
        self._strings = strings
        self._held = {
            name: {"alpha": len(rows.alpha_strings), "beta": len(rows.beta_strings)}
            for name, rows in (
                ("alpha_line", placement.rows_alpha_line),
                ("beta_line", placement.rows_beta_line),
            )
        }
        module = host_module(strings[0].shape[1])
        reference = np.array([spin[0] for spin in strings])
        if stored_diagonal:
            keys = row_keys(strings, placement.rows_alpha_line)
            host = BitmapHost(
                module,
                operator,
                KeyBlock(
                    keys,
                    0,
                    self.num_alpha_line,
                    np.array([0, self.num_alpha_line]),
                    num_orbitals,
                ),
                reference,
            )
        else:
            keys = None
            host = prepared.host
        self.diagonal = None
        has_alpha_line = "beta" in self.classes or "mixed" in self.classes
        if stored_diagonal:
            self.diagonal = upload(host.diagonal)
        elif int(host.energies[1]) != 0 or not has_alpha_line:
            keys = row_keys(strings, placement.rows_alpha_line)
            host = BitmapHost(
                module,
                operator,
                KeyBlock(
                    keys,
                    0,
                    self.num_alpha_line,
                    np.array([0, self.num_alpha_line]),
                    num_orbitals,
                ),
                reference,
            )
            self.diagonal = upload(host.diagonal)
        if host is not prepared.host:
            host.release_tables()
        host.release_keys()
        del keys
        lap("host_tables")
        self._energies = host.energies
        self.finder_alpha_line, self.arrays_alpha_line = None, None
        self.finders_beta_line = [None] * len(placement.blocks_beta_line)
        self.arrays_beta_line = [None] * len(placement.blocks_beta_line)
        self._scratch = Scratch(write_kernel, verbose=comm.Get_rank() == 0)
        self.workspace = Workspace()
        budget = {} if scratch_bytes is None else {"scratch_bytes": int(scratch_bytes)}
        self.num_blocks = placement.plan.num_blocks
        self._block_rows = [0 if rows is None else len(rows.dets) for rows in placement.blocks_beta_line]
        sides = [(None, placement.rows_alpha_line, "beta")]
        sides += [(j, rows, "alpha") for j, rows in enumerate(placement.blocks_beta_line) if rows is not None]
        if not host_build_partition:
            build_bytes = 0
        elif host_build_bytes is None:
            build_bytes = default_build_bytes(comm)
        else:
            build_bytes = int(host_build_bytes)
        built = []
        for block, rows, held_classes in sides:
            if held_classes not in self.classes and not (block is None and "mixed" in self.classes):
                continue
            index, held = local_index(
                strings,
                rows,
                num_orbitals,
                *kinds,
                classes=CLASSES[held_classes],
                build_bytes=build_bytes,
            )
            built.append((block, held_classes, index, held))
        if comm.Get_rank() == 0 and build_bytes > 0:
            logger.info(
                "Host table build: budget %d bytes, parent ranges and entries "
                "of the largest range per table: %s",
                build_bytes,
                [(block, index.build_ranges) for block, _, index, _ in built],
                extra={"gpu_rank": 0},
            )
        check_index_memory(
            comm,
            placement,
            num_orbitals,
            self.classes,
            scratch_bytes,
            transpose_bytes,
            [
                CliqueFinder.upload_bytes(index, CLASSES[held_classes])
                for _, held_classes, index, _ in built
            ],
            [
                CliqueFinder.count_bytes(index, CLASSES[held_classes])
                for _, held_classes, index, _ in built
            ],
            buffer_budget_bytes,
            prepared.plane_counts,
        )
        while built:
            block, held_classes, index, held = built.pop(0)
            finder = CliqueFinder(index, classes=CLASSES[held_classes], scratch=self._scratch, **budget)
            del index
            arrays = [upload(held[0]), upload(held[1])]
            if block is None:
                self.finder_alpha_line, self.arrays_alpha_line = finder, arrays
            else:
                self.finders_beta_line[block], self.arrays_beta_line[block] = (
                    finder,
                    arrays,
                )
            self._min_free = min(self._min_free, _free_bytes())
        finders = self._finders()
        for finder in finders:
            finder.rebind()
        lap("cliques")
        self.line_diagonal = None
        if self.diagonal is None:
            self.line_diagonal = LineDiagonal(
                self._energies, num_orbitals, self.finder_alpha_line, self.arrays_alpha_line, stream
            )
        if not finders:
            raise ValueError(f"classes must contain 'alpha' or 'beta', got {classes!r}")

        lap("diagonal")

        finder = finders[0]
        tables = prepared.host.table_views()
        singles, doubles, mixed = pair_tables(
            tables, finder.kinds, num_orbitals, *prepared.plane_counts
        )
        real_mixed = "mixed" in self.classes
        if not real_mixed:
            mixed = np.zeros((1, 1, 1))
        num_pairs = doubles.shape[1]
        doubles_beta_offset = doubles[0].size if len(doubles) == 2 else 0
        opposite_offset = mixed[0].size if len(mixed) == 2 and real_mixed else 0
        self._shared = {"singles": upload(singles), "doubles": upload(doubles), "mixed": upload(mixed)}
        del singles, doubles, mixed
        alpha, beta = sector_strings(tables["reference"])
        shared = {name: array.data.ptr for name, array in self._shared.items()}
        shared.update(
            alpha_reference=(alpha & WORD_MASK, alpha >> 64),
            beta_reference=(beta & WORD_MASK, beta >> 64),
            opposite_offset=opposite_offset,
            doubles_beta_offset=doubles_beta_offset,
            num_orbitals=num_orbitals,
            num_pairs=num_pairs,
            string_words=strings[0].shape[1],
        )
        self._tables_alpha_line = self._tables_of(shared, self.arrays_alpha_line)
        self._tables_beta_line = [
            self._tables_of(shared, arrays) for arrays in self.arrays_beta_line
        ]
        prepared.host.release_tables()
        del host, prepared, tables
        lap("pair_tables")

        self._x_region = self.workspace.reserve("vectors", max(self._block_rows))
        self._y_region = self.workspace.reserve("vectors", max(self._block_rows))
        self.transposes = None
        if "alpha" in self.classes:
            self.transposes = Transposes(
                comm, placement.plan, self.num_alpha_line, self.num_beta_line, copy, transpose_bytes, self.workspace
            )
        self.workspace.allocate()
        lap("transposes")
        if "mixed" in self.classes:
            self.mixed = MixedChunks(
                comm,
                placement,
                num_orbitals,
                finder.kinds,
                self.finder_alpha_line,
                self._tables_alpha_line,
                self._scratch,
                cupy.cuda.Stream(non_blocking=True),
                stream,
                chunk_bytes,
                send_budget,
                scratch_bytes,
                balance_parents,
                own_in_place=own_in_place,
                workspace=self.workspace,
                parent_cap=parent_cap,
                chunk_plan=chunk_plan,
                mixed_weights=mixed_weights,
                buffer_budget_bytes=buffer_budget_bytes,
            )
            for each in finders:
                each.rebind()
        stream.synchronize()
        lap("mixed")
        for each in self._finders():
            each.release_build_arrays()
        parts = {
            "transposes": self.transposes,
            "mixed": None if self.mixed is None else self.mixed.exchange,
        }
        self.pinned_pool_parts = {
            name: part.pool_cap for name, part in parts.items() if part is not None
        }
        self.pinned_pool_bytes = max(self.pinned_pool_parts.values(), default=0)
        self.buffer_budget_bytes = buffer_budget_bytes
        self.pinned_pool_reference_bytes = _pool_reference(
            transpose_bytes, chunk_bytes, self.pinned_pool_bytes
        )
        self._min_free = min(self._min_free, _free_bytes())
        self._build_rss = _peak_rss_bytes()

    @property
    def scratch_realized_bytes(self):
        """The bytes of the finder scratch after the build: a batch above the target
        grows it."""
        return self._scratch.nbytes

    @property
    def x_beta_line(self):
        return self._x_region.array

    @property
    def y_beta_line(self):
        return self._y_region.array

    def _finders(self):
        """Return the finders of the alpha-line layout and of the beta-line blocks that
        exist, in that order."""
        return [
            f
            for f in (self.finder_alpha_line, *self.finders_beta_line)
            if f is not None
        ]

    @staticmethod
    def _tables_of(shared, arrays):
        if arrays is None:
            return None
        return dict(
            shared, alpha_strings=arrays[0].data.ptr, beta_strings=arrays[1].data.ptr
        )

    def _run(self, finder, tables, x, y, stream):
        for _, values, bucket_sizes in finder.find(stream):
            kernel_launch.launch_multiply_cliques(
                values, tables, bucket_sizes, x.data.ptr, y.data.ptr, stream.ptr
            )

    def matvec(self, x, y, stream):
        """Launch ``y = H x`` on ``stream`` for the selected classes; ``x`` and ``y`` are the alpha-line layout
        vectors."""
        copy = self.copy_stream
        alpha = "alpha" in self.classes
        if alpha:
            if copy is not stream:
                copy.wait_event(stream.record())
            self.transposes.to_beta_line(x, self.x_beta_line, 0)
        if self.line_diagonal is not None:
            self.line_diagonal.apply(x, y, stream)
        else:
            kernel_launch.launch_diagonal(
                x.data.ptr,
                y.data.ptr,
                self.diagonal.data.ptr,
                self.num_alpha_line,
                stream.ptr,
            )
        if "beta" in self.classes:
            self._run(self.finder_alpha_line, self._tables_alpha_line, x, y, stream)
        if alpha:
            self._finish_alpha(x, y, stream, copy)
        if self.mixed is not None:
            self.mixed.run(x, y, stream)
        self._min_free = min(self._min_free, _free_bytes())

    def _finish_alpha(self, x, y, stream, copy):
        """Run the alpha classes block by block: transpose in, multiply, transpose back and add."""
        for block in range(self.num_blocks):
            if block:
                if copy is not stream:
                    copy.wait_event(stream.record())
                self.transposes.to_beta_line(x, self.x_beta_line, block)
            if copy is not stream:
                stream.wait_event(copy.record())
            with stream:
                self.y_beta_line.fill(0.0)
            if self.finders_beta_line[block] is not None:
                self._run(
                    self.finders_beta_line[block],
                    self._tables_beta_line[block],
                    self.x_beta_line,
                    self.y_beta_line,
                    stream,
                )
            if copy is not stream:
                copy.wait_event(stream.record())
            self.transposes.to_alpha_line(self.y_beta_line, y, stream, block)

    def rdm_visits(self, x, visit, stream):
        """Call ``visit(finder, keys, x, num_rows)`` once per layout of the same-spin classes, on ``stream``.

        The beta classes run on the alpha-line layout with ``x``; each alpha block runs
        on the beta-line layout with its transposed ``x``. ``keys`` is the device key
        table of the layout, valid during the call.
        """
        if "alpha" not in self.classes or "beta" not in self.classes:
            raise ValueError(f"the RDMs need the alpha and the beta classes, got {self.classes!r}")
        copy = self.copy_stream
        if copy is not stream:
            copy.wait_event(stream.record())
        self.transposes.to_beta_line(x, self.x_beta_line, 0)
        with stream:
            keys = row_keys_device(self._strings, self._rows)
        visit(self.finder_alpha_line, keys, x, self.num_alpha_line)
        stream.synchronize()
        del keys
        for block in range(self.num_blocks):
            if block:
                if copy is not stream:
                    copy.wait_event(stream.record())
                self.transposes.to_beta_line(x, self.x_beta_line, block)
            if copy is not stream:
                stream.wait_event(copy.record())
            rows = self._blocks_beta_line[block]
            if rows is None:
                continue
            with stream:
                keys = row_keys_device(self._strings, rows)
            visit(self.finders_beta_line[block], keys, self.x_beta_line, len(rows.dets))
            stream.synchronize()
            del keys

    @property
    def keys(self):
        """The ``(num_alpha_line, 2W)`` uint64 keys of the rank in row order of the
        alpha-line layout.

        Each access builds a new array of 16 bytes per determinant, so the caller keeps the result instead of reading it again.
        """
        return row_keys(self._strings, self._rows)

    def accounting(self):
        """Return the counted figures of the rank: bytes by owner, exchange bytes, peers, strings and rows."""
        figures = {
            "device_bytes": self.device_bytes(),
            "doubles_planes": self.doubles_planes,
            "mixed_planes": self.mixed_planes,
            "min_free_device_bytes": self._min_free,
            "peak_host_rss_bytes": self._build_rss,
            "own_rows": {
                "alpha_line": self.num_alpha_line,
                "beta_line": self.num_beta_line,
            },
            "strings_held": self._held,
            "partner_strings_held": {
                "alpha_line": self._held["alpha_line"]["beta"],
                "beta_line": self._held["beta_line"]["alpha"],
            },
            "blocks": self.num_blocks,
            "build_seconds": dict(self.build_seconds),
            "pinned_pool_bytes": self.pinned_pool_bytes,
            "pinned_pool_planned_bytes": self.pinned_pool_bytes,
            "pinned_pool_reference_bytes": self.pinned_pool_reference_bytes,
            "pinned_pool_bytes_held": _pinned_held(),
            "buffer_budget_bytes": self.buffer_budget_bytes,
        }
        if self.mixed is not None:
            figures["mixed"] = {**self.mixed.accounting(), "provisional": self.mixed.provisional}
        if self.transposes is not None:
            t = self.transposes
            figures["transpose_rounds"] = t.rounds
            figures["exchange_bytes"] = {
                "alpha_to_beta": {"sent": t.sent_bytes, "received": t.received_bytes},
                "beta_to_alpha": {"sent": t.received_bytes, "received": t.sent_bytes},
            }
            figures["peers"] = {
                "alpha_to_beta": {"out": len(t.peers_out), "in": len(t.peers_in)},
                "beta_to_alpha": {"out": len(t.peers_in), "in": len(t.peers_out)},
            }

        return figures

    def diagonal_device(self):
        """Return the diagonal of the alpha-line layout as a device array, in row order.

        With a stored diagonal this is the buffer the matvec reads: read it only.
        Otherwise each call computes the diagonal and returns a new array.
        """
        if self.diagonal is not None:
            return self.diagonal
        stream = cupy.cuda.get_current_stream()
        x, y = cupy.ones(self.num_alpha_line), cupy.zeros(self.num_alpha_line)
        self.line_diagonal.apply(x, y, stream)
        stream.synchronize()

        return y

    def device_bytes(self):
        """Return the GPU memory of the layout, in bytes, by owner.

        ``scratch`` is the one buffer the finders share; ``bitmaps`` and ``counters`` are summed over the
        finders; ``parent_tables`` maps each clique class to the bytes of its parent tables; ``index`` is their sum.
        """
        parts = [f.device_breakdown() for f in self._finders()]
        tables = {}
        for part in parts:
            for cls, nbytes in part["parent_tables"].items():
                tables[cls] = tables.get(cls, 0) + nbytes
        bitmaps = sum(p["bitmaps"] for p in parts)
        counters = sum(p["counters"] for p in parts)
        scratch = self._scratch.nbytes
        arrays = [self.arrays_alpha_line, *self.arrays_beta_line]
        strings = sum(a.nbytes for each in arrays if each is not None for a in each)
        workspace = self.workspace.nbytes
        diagonal = (
            self.diagonal.nbytes if self.line_diagonal is None else self.line_diagonal.device_bytes()
        )
        shared = sum(a.nbytes for a in self._shared.values()) + diagonal
        plan = 0 if self.transposes is None else self.transposes.device_bytes()

        mixed = {} if self.mixed is None else self.mixed.device_bytes()

        return {
            "mixed": mixed,
            "index": bitmaps + sum(tables.values()) + counters + scratch,
            "scratch": scratch,
            "bitmaps": bitmaps,
            "parent_tables": tables,
            "counters": counters,
            "strings": strings,
            "workspace": workspace,
            "tables_and_diagonal": shared,
            "transposes": plan,
        }
