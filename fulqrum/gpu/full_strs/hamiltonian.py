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


import logging
import time

import cupy
import numpy as np

from ..common.wide import check_width, popcount_w
from ..distributed.rank_agreement import raise_on_every_rank, run_on_every_rank
from .buffer_budget import derived_sizes, resolve_budget
from .host_words import key_rows
from .lines import rank_imbalance
from .tile_dispatch import ENGINES

MAX_KEY_WORDS = 2

logger = logging.getLogger(__name__)


class FullStrsGPUHamiltonian:
    """GPU-backed real type-2 Hamiltonian on an explicit set of full determinants.

    Use with ``distributed_primme_eigsh`` to solve eigenvalue problems on one or
    more ranks. Full determinants must use block spin ordering, with alpha in the
    low bits and beta in the high bits, equal sector widths of 1–128 orbitals,
    fixed sector electron counts and supported spin-conserving terms.
    Unsupported operator groups are rejected.

    ``keys`` is a uint64 array of shape ``(n, 2W)``. W is 1 for up to 64
    orbitals per spin sector and 2 for 65 to 128. Each key holds the W alpha
    words, then the W beta words, low word first. Bit k of word w is set when
    orbital 64w + k is occupied. The determinants need not form a complete
    tensor-product subspace.

    The keys can be unsorted and can contain duplicates. The constructor removes
    duplicates, sorts the keys and distributes them for the selected layout. After
    construction, ``keys`` holds this rank's keys in their final order, ``n_local`` is
    the number of determinants this rank owns, and ``row_start`` is the global index of
    its first determinant. Local vectors, ``diag_local`` and ``diag_local_device`` use
    the same order: entry i belongs to ``keys[i]``.

    Args:
        operator: Real type-2 ``QubitOperator`` in the block layout above.
        keys: This rank's input determinants, uint64 shape ``(n, 2W)``.
            Input assignment and order may change during construction.
        comm: MPI or ``LocalComm`` communicator for all participating ranks.
            ``None`` uses ``MPI.COMM_SELF``.
        engine: ``"auto"`` (default), ``"tile"`` or ``"general"``.
            ``"tile"`` uses the faster ``TileGPUResidentHamiltonian`` and
            requires a full Cartesian-product subspace (every alpha string
            paired with every beta string). ``"general"`` works for any set of
            keys using whole-line placement (whole alpha and beta lines per
            rank). ``"auto"`` picks ``"tile"`` when eligible and ``"general"``
            otherwise; ``"tile"`` raises ``ValueError`` if ineligible. See the
            ``engine`` attribute for the selected engine.
        buffer_budget_bytes: Per-rank GPU byte budget for general-engine matvec
            buffers: mixed chunk regions (1/3), clique-finder scratch (1/6),
            and transpose rounds (1/12). ``None`` defaults to 768 MiB; minimum
            is 12 MiB (1 MiB per buffer). Smaller budgets use smaller buffers
            and more rounds. Does not bound mixed round messages, and a single
            oversized clique batch can grow scratch past the target. Rejected
            by ``engine="tile"``; ignored (with a rank-0 warning) if
            ``engine="auto"`` selects the tile engine.

    Raises:
        ValueError: Keys, operator terms or the engine are unsupported.
        ImportError: CuPy or required native components are unavailable.
        MemoryError: GPU allocations cannot fit in available device memory.
        RuntimeError: Device or communication setup fails.
    """

    _DEFAULT_OPTIONS = {
        "alpha_kind": None,
        "beta_kind": None,
        "overlap_transposes": True,
        "scratch_bytes": None,
        "buffer_budget_bytes": None,
        "lines_classes": None,
        "lines_chunk_bytes": None,
        "lines_send_budget": None,
        "lines_balance_parents": True,
        "lines_own_in_place": True,
        "lines_transpose_bytes": None,
        "lines_blocks": None,
        "lines_stored_diagonal": False,
        "lines_parent_cap": None,
        "lines_chunk_plan": "cap",
        "lines_mixed_weights": None,
        "lines_write_kernel": "auto",
        "lines_plane_counts_hook": None,
        "lines_host_build_bytes": None,
        "lines_host_build_partition": True,
    }

    def __init__(
        self,
        operator,
        keys,
        *,
        comm=None,
        engine="auto",
        buffer_budget_bytes=None,
        _options=None,
    ):
        started = time.perf_counter()
        options = dict(self._DEFAULT_OPTIONS)
        unknown = sorted(set(_options or {}) - set(options))
        if unknown:
            raise ValueError(f"unknown options: {', '.join(unknown)}")
        options.update(_options or {})
        if buffer_budget_bytes is not None:
            options["buffer_budget_bytes"] = buffer_budget_bytes

        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
        if comm is None:
            from mpi4py import MPI  # noqa: PLC0415

            comm = MPI.COMM_SELF
        self._comm = comm
        self._buffer_budget = run_on_every_rank(
            comm,
            "buffer budget",
            lambda: resolve_budget(options["buffer_budget_bytes"]),
        )
        num_orbitals, electrons = run_on_every_rank(
            comm, "operator width", lambda: _orbitals_and_electrons(operator, keys)
        )
        check_width(
            comm,
            (num_orbitals, num_orbitals),
            "FullStrsGPUHamiltonian",
            electrons,
            max_words=MAX_KEY_WORDS,
        )
        keys = run_on_every_rank(
            comm, "input keys", lambda: key_rows(keys, num_orbitals)
        )
        self._key_words = np.shape(keys)[1] // 2
        self._num_orbitals = int(num_orbitals)
        self._tile = None
        self._keys = None
        self._layout = None
        self.engine = "general"

        budget_given = options["buffer_budget_bytes"] is not None
        defaults = all(
            options[name] == self._DEFAULT_OPTIONS[name]
            for name in options
            if name != "buffer_budget_bytes"
        )
        if engine == "tile" and not (defaults and not budget_given):
            raise ValueError(
                "engine='tile' takes no general-engine options; leave them at their defaults"
            )
        if (
            engine != "general"
            and defaults
            and self._init_tile(operator, keys, num_orbitals, engine, started)
        ):
            if budget_given and comm.Get_rank() == 0:
                logger.warning(
                    "buffer_budget_bytes applies to the general engine only; "
                    "the tile engine was chosen and ignores it"
                )
            return
        self._init_lines(operator, keys, num_orbitals, options)
        cupy.cuda.Device().synchronize()
        self._log_ready(started)

    def _init_lines(self, operator, keys, num_orbitals, options):
        """Initialize the general-engine line layouts (whole alpha/beta lines per rank).

        Internal options used by tests and tuning:
        - ``lines_classes``: Subset of ``("alpha", "beta", "mixed")``; ``None`` runs all.
        - ``lines_mixed_weights``: Explicit ``(pair, member, batch)`` timing weights (s)
          to reproduce a mixed chunk plan without rank-0 benchmarking.
        - ``lines_write_kernel``: ``"auto"``, ``"timed"``, ``"thread"``, or ``"warp"``.
        - ``lines_host_build_bytes`` / ``lines_host_build_partition``: Host memory budget
          and range partitioning for parent-table builds.
        """
        from .cliques import WRITE_KERNELS  # noqa: PLC0415
        from .lines import place  # noqa: PLC0415
        from .lines_layout import LinesLayout  # noqa: PLC0415
        from .memory_estimate import check_layout_memory  # noqa: PLC0415
        from .operator_tables import prepare_tables  # noqa: PLC0415

        if options["lines_write_kernel"] not in WRITE_KERNELS:
            raise ValueError(
                f"lines_write_kernel must be one of {WRITE_KERNELS}, "
                f"got {options['lines_write_kernel']!r}"
            )

        comm = self._comm
        rank = comm.Get_rank()
        classes = options["lines_classes"]
        classes = ("alpha", "beta", "mixed") if classes is None else tuple(classes)
        sizes = derived_sizes(self._buffer_budget)
        chunk_bytes = options["lines_chunk_bytes"]
        chunk_bytes = sizes["chunk_bytes"] if chunk_bytes is None else int(chunk_bytes)
        transpose_bytes = options["lines_transpose_bytes"]
        transpose_bytes = (
            sizes["transpose_bytes"]
            if transpose_bytes is None
            else int(transpose_bytes)
        )
        scratch_bytes = options["scratch_bytes"]
        scratch_bytes = (
            sizes["scratch_bytes"] if scratch_bytes is None else int(scratch_bytes)
        )
        send_budget = options["lines_send_budget"]
        blocks = options["lines_blocks"]
        extra = {
            "balance_parents": bool(options["lines_balance_parents"]),
            "own_in_place": bool(options["lines_own_in_place"]),
            "stored_diagonal": bool(options["lines_stored_diagonal"]),
            "parent_cap": options["lines_parent_cap"],
            "chunk_plan": options["lines_chunk_plan"],
            "mixed_weights": options["lines_mixed_weights"],
            "write_kernel": options["lines_write_kernel"],
            "host_build_bytes": options["lines_host_build_bytes"],
            "host_build_partition": bool(options["lines_host_build_partition"]),
        }
        extra["transpose_bytes"] = transpose_bytes
        extra["chunk_bytes"] = chunk_bytes
        if send_budget is not None:
            extra["send_budget"] = int(send_budget)
        extra["buffer_budget_bytes"] = self._buffer_budget

        def rescale(budget):
            given = derived_sizes(budget)
            scratch = options["scratch_bytes"]
            transpose = options["lines_transpose_bytes"]

            return (
                given["scratch_bytes"] if scratch is None else int(scratch),
                given["transpose_bytes"] if transpose is None else int(transpose),
            )

        place_options = {}
        if blocks is not None:
            place_options["blocks"] = int(blocks)
        elif "mixed" in classes and "alpha" in classes:
            # The beta-line layout holds x and y of one block at a time, so the blocks are as large as the buffers of
            # the mixed class, which share their memory.
            room = 3 * chunk_bytes - transpose_bytes
            place_options["block_rows"] = max(room // 16, 1 << 20)
        place_started = time.perf_counter()
        placement = place(comm, keys, num_orbitals, hold_all_betas="mixed" in classes, **place_options)
        place_seconds = time.perf_counter() - place_started
        del keys
        prepared = prepare_tables(
            comm, operator, placement, num_orbitals, options["lines_plane_counts_hook"]
        )
        check_layout_memory(
            comm,
            placement,
            num_orbitals,
            classes,
            scratch_bytes,
            transpose_bytes,
            self._buffer_budget,
            rescale,
            prepared.plane_counts,
        )
        layout_started = time.perf_counter()
        self._lines_classes = classes
        self._layout = run_on_every_rank(
            comm,
            "line layouts",
            lambda: LinesLayout(
                comm,
                operator,
                placement,
                num_orbitals,
                options["alpha_kind"],
                options["beta_kind"],
                classes,
                bool(options["overlap_transposes"]),
                scratch_bytes,
                prepared=prepared,
                **extra,
            ),
            abort_on_error=True,
        )
        layout_seconds = time.perf_counter() - layout_started
        self._stream = cupy.cuda.Stream(non_blocking=True)
        own = self._layout.num_alpha_line
        starts = np.concatenate(([0], np.cumsum(comm.allgather(own)))).astype(np.int64)
        self._is_primary = True
        self.n_local = own
        self.row_start = int(starts[rank])
        self.share_starts = [int(row) for row in starts]
        self.shape = (int(starts[-1]), int(starts[-1]))
        self.dtype = np.dtype(np.float64)
        self.supports_device_matvec = True
        if rank == 0:
            stages = {"place": place_seconds, **self._layout.build_seconds}
            logger.info(
                "Full-string lines build stages: %s, layout=%.3f s",
                ", ".join(f"{name}={seconds:.3f} s" for name, seconds in stages.items()),
                layout_seconds,
                extra={"gpu_rank": 0},
            )
            logger.info(
                "Full-string lines placement: busiest rank holds %.2f x the mean determinants in the alpha-line layout "
                "and %.2f x in the beta-line layout (%d ranks); rank 0 has %d empty beta-line blocks of %d",
                rank_imbalance(placement.counts[0], placement.owners[0], comm.Get_size()),
                rank_imbalance(placement.counts[1], placement.owners[1], comm.Get_size()),
                comm.Get_size(),
                sum(rows is None for rows in placement.blocks_beta_line),
                len(placement.blocks_beta_line),
                extra={"gpu_rank": 0},
            )
            mixed = self._layout.mixed
            if mixed is not None and logger.isEnabledFor(logging.INFO):
                figures = mixed.accounting()
                weights = tuple(float(w) for w in figures["weights_seconds"])
                logger.info(
                    "Full-string lines mixed plan: weights=%s s per pair, member and "
                    "batch (the value of lines_mixed_weights that reproduces the "
                    "plan), chunks=%d, chunk_plan=%s, cap=%s s, equal_chunks=%s, "
                    "owned parents per rank=%s",
                    repr(weights) if any(weights) else "count fallback",
                    figures["chunks"],
                    figures["chunk_plan"],
                    figures["cap_seconds"],
                    figures["equal_chunks"],
                    np.bincount(
                        mixed.owners[mixed.owners >= 0], minlength=comm.Get_size()
                    ).tolist(),
                    extra={"gpu_rank": 0},
                )
            from ..distributed.backends.host_mpi import POOL_CAP_BYTES  # noqa: PLC0415

            layout = self._layout
            logger.info(
                "Buffer budget %.1f MiB (finder scratch target %.1f MiB, "
                "realized %.1f MiB); pinned staging pool: planned %.1f MiB (%s), "
                "reference from the budget %.1f MiB, cap %.1f MiB",
                self._buffer_budget / (1 << 20),
                scratch_bytes / (1 << 20),
                layout.scratch_realized_bytes / (1 << 20),
                layout.pinned_pool_bytes / (1 << 20),
                ", ".join(
                    f"{name} {size / (1 << 20):.1f}"
                    for name, size in layout.pinned_pool_parts.items()
                )
                if layout.pinned_pool_bytes
                else "device-direct exchange, no pinned staging",
                layout.pinned_pool_reference_bytes / (1 << 20),
                POOL_CAP_BYTES / (1 << 20),
                extra={"gpu_rank": 0},
            )

    def _init_tile(self, operator, keys, num_orbitals, engine, started):
        from ..distributed.dist_matvec_tile_resident import (  # noqa: PLC0415
            TileGPUResidentHamiltonian,
        )
        from .distribute import distribute_keys, redistribute  # noqa: PLC0415
        from .tile_dispatch import beta_cuts, may_be_product, prepare  # noqa: PLC0415

        comm = self._comm
        if engine == "auto" and not may_be_product(comm, keys, self._key_words):
            return False
        block = distribute_keys(comm, keys, num_orbitals)
        prepared, reason = prepare(comm, operator, block, self._key_words, num_orbitals)
        if prepared is None:
            if engine == "tile":
                raise ValueError(f"engine='tile' cannot run: {reason}")
            if comm.Get_rank() == 0:
                logger.debug(
                    "Full-string GPU Hamiltonian uses the general engine: %s",
                    reason,
                    extra={"gpu_rank": 0},
                )
            return False
        hsub, alpha, beta = prepared
        block = redistribute(
            comm, block, beta_cuts(len(alpha), len(beta), comm.Get_size())
        )
        self._tile = TileGPUResidentHamiltonian(
            hsub,
            alpha,
            beta,
            comm=comm,
            process_grid=(1, comm.Get_size()),
            gpu_ids=(int(cupy.cuda.runtime.getDevice()),),
        )
        tile = self._tile
        raise_on_every_rank(
            comm,
            None
            if tile.n_local == block.n_local
            else f"the tile holds {tile.n_local} rows, the key block {block.n_local}",
            RuntimeError,
            "tile engine layout",
        )
        self.engine = "tile"
        self._is_primary = True
        self._keys = block.keys
        self.n_local = block.n_local
        self.row_start = block.row_start
        self.shape = (block.num_rows, block.num_rows)
        self.dtype = np.dtype(np.float64)
        self.supports_device_matvec = True
        self.share_starts = [int(v) for v in block.block_starts]
        if comm.Get_rank() == 0:
            logger.debug(
                "Full-string GPU Hamiltonian uses the tile engine: grid=1x%d alpha=%d beta=%d",
                comm.Get_size(),
                len(alpha),
                len(beta),
                extra={"gpu_rank": 0},
            )
        self._log_ready(started)
        return True

    def _log_ready(self, started):

        if self._comm.Get_rank() == 0:
            logger.info(
                "Full-string GPU Hamiltonian ready: ranks=%d, rank0_vector_elements=%d, construction=%.3f s",
                self._comm.Get_size(),
                self.n_local,
                time.perf_counter() - started,
                extra={"gpu_rank": 0},
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Full-string GPU layout: row starts %s; device storage (bytes): %s",
                    self.share_starts,
                    self.device_bytes,
                    extra={"gpu_rank": 0},
                )

    @property
    def keys(self):
        """Return this rank's post-distribution keys as a new uint64 ``(n_local, 2W)`` array, alpha
        words then beta words, in the row order of the local vectors.

        The general engine builds the array on each access, 16 bytes per determinant (32
        for two words per spin): keep the result.
        """
        if self._tile is not None:
            return self._keys.copy()

        return self._layout.keys

    @property
    def diag_local(self):
        """Return this rank's diagonal as a host float64 array of length ``n_local``, in
        the order of ``keys``.

        The general engine computes the diagonal on each access and returns a new array;
        keep the result.
        """
        if self._tile is not None:
            return self._tile.diag_local

        return cupy.asnumpy(self._layout.diagonal_device())

    @property
    def diag_local_device(self):
        """Return this rank's diagonal as a device float64 array of length ``n_local``,
        in the order of ``keys``.

        Pass it as ``precond_diag_local`` to ``distributed_primme_eigsh`` to keep no
        host copy. The general engine with a stored diagonal returns the buffer the
        matvec reads: do not write to it. Otherwise it computes the diagonal on each
        access; keep the result.
        """
        if self._tile is not None:
            return self._tile.diag_local_device

        return self._layout.diagonal_device()

    @property
    def num_orbitals(self):
        """The number of orbitals per spin sector."""
        return self._num_orbitals

    @property
    def accounting(self):
        """The counted figures of this rank for the general engine: device bytes by owner, the minimum of the
        free device memory, bytes and peers of each exchange per matvec, host peak RSS, rows and strings held."""
        if self._tile is not None:
            raise NotImplementedError("accounting needs engine='general'")
        return self._layout.accounting()

    @property
    def device_bytes(self):
        """The device memory of the clique index, tables, diagonal, matvec buffers and any keys, in bytes."""
        if self._tile is not None:
            return dict(self._tile.predicted_hbm_bytes)
        return self._layout.device_bytes()

    def _matvec(self, x, out=None):
        if self._tile is not None:
            return self._tile._matvec(x, out=out)
        if out is None:
            out = cupy.empty(self.n_local, dtype=np.float64)
        caller = cupy.cuda.get_current_stream()
        self._stream.wait_event(caller.record())
        self._layout.matvec(x, out, self._stream)
        caller.wait_event(self._stream.record())
        return out

    def compute_rdms(self, x, *, rank=1, spin_summed=False):
        """Collectively compute RDMs from this rank's NumPy or CuPy state slice, shape
        ``(n_local,)`` in ``keys`` order. Every rank receives full host NumPy arrays after
        device work and collectives complete; ``rank`` selects the RDM order (1 or 2), and no
        normalization is applied. Spin blocks, spin-summed forms, and conventions follow PySCF
        ``make_rdm12s(reorder=True)``."""
        if self._tile is not None:
            return self._tile.compute_rdms(x, rank=rank, spin_summed=spin_summed)
        from .rdm import compute_lines_rdm1, compute_lines_rdm2  # noqa: PLC0415

        if rank == 2:
            return compute_lines_rdm2(self, x, spin_summed=spin_summed)
        if rank != 1:
            raise ValueError(f"rank must be 1 or 2, got {rank!r}")

        return compute_lines_rdm1(self, x, spin_summed=spin_summed)

    def matvec(self, x):
        """Collectively apply the operator to this rank's local vector of shape ``(n_local,)`` in
        ``keys`` order. NumPy input returns NumPy output; CuPy input returns CuPy output.

        A CuPy ``x`` must be ready on the current stream: the product runs on the stream of the operator after
        waiting for that stream.
        """
        if tuple(x.shape) != (self.n_local,):
            raise ValueError(
                f"x must have shape ({self.n_local},); got {tuple(x.shape)}"
            )
        if isinstance(x, cupy.ndarray):
            return self._matvec(cupy.ascontiguousarray(x, dtype=np.float64))
        d_x = cupy.asarray(np.ascontiguousarray(x, dtype=np.float64))
        y = self._matvec(d_x)
        return cupy.asnumpy(y)


def _key_electrons(keys):

    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.shape[0] == 0 or keys.shape[1] % 2:
        return (None, None)
    half = keys.shape[1] // 2
    words = np.ascontiguousarray(keys, dtype=np.uint64)
    return (
        int(popcount_w(words[:, :half]).max()),
        int(popcount_w(words[:, half:]).max()),
    )


def _orbitals_and_electrons(operator, keys):

    return _orbitals(operator), _key_electrons(keys)


def _orbitals(operator):

    width = int(operator.width)
    if width <= 0 or width % 2:
        raise ValueError(
            f"the operator must have an even, positive qubit count, got {width}"
        )
    return width // 2

