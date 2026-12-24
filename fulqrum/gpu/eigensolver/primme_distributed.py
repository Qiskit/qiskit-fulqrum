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


from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from .. import config
from ..distributed.factored_diagonal import SingleEntryStart
from ..distributed.rank_agreement import run_on_every_rank

logger = logging.getLogger(__name__)
__all__ = [
    "distributed_primme_eigsh",
    "is_primme_mpi_available",
]


def _load_backend():

    alt = os.environ.get("FQ_PRIMME_MPI_SO", "").strip()
    if alt:
        import importlib.util  # noqa: PLC0415
        import sys  # noqa: PLC0415

        name = f"{__package__}._primme_mpi"
        mod = sys.modules.get(name)
        if mod is None or getattr(mod, "__file__", None) != alt:
            spec = importlib.util.spec_from_file_location(name, alt)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[name] = mod
        return mod
    try:
        from . import _primme_mpi
    except ImportError as exc:
        raise ImportError(
            "distributed_primme_eigsh requires the `_primme_mpi` Cython "
            "extension. GPU builds include it automatically, from the patched PRIMME "
            "submodule at `third-party/primme/` (pinned to v3.2.3).\n"
            "To build it:\n"
            "  1. Initialize the submodule: `git submodule update --init --recursive`\n"
            '  2. Rebuild fulqrum: `FQ_BUILD_GPU=1 python -m pip install -e ".[gpu]"`\n'
            f"Original import error: {exc}"
        ) from exc
    return _primme_mpi


def is_primme_mpi_available() -> bool:
    """Return whether the optional native PRIMME MPI extension imports. This checks import
    availability only; it does not verify CUDA hardware or execution."""

    try:
        _load_backend()
    except ImportError:
        return False
    return True


def distributed_primme_eigsh(
    H,
    k: int,
    tol: float = 1e-3,
    maxiter: int | None = None,
    ncv: int | None = None,
    which: str = "SA",
    method: str = "PRIMME_GD_Olsen_plusK",
    conv: str = "abs",
    precond_diag_local: np.ndarray | None = None,
    v0_local: np.ndarray | SingleEntryStart | None = None,
    return_eigenvectors: bool = True,
    return_stats: bool = False,
    return_unconverged: bool = False,
    maxBlockSize: int | None = None,
    minRestartSize: int | None = None,
    maxPrevRetain: int | None = None,
    printLevel: int = 0,
    monitor=None,
    gpu: bool | str = "auto",
    initBasisMode: str | None = None,
    energy_tol: float = 1e-6,
    energy_window: int = 3,
    resnorm_cap: float = 1e-2,
):
    """Compute eigenpairs of a distributed real Hermitian operator with PRIMME.

    For a GPU-backed ``H``, eigensolving combines GPU matrix-vector products
    with PRIMME linear algebra steps, such as basis orthogonalization and dense
    operations. ``gpu=False`` runs the linear-algebra steps on the host;
    ``gpu=True`` runs the steps on GPUs. Matrix-vector products stay on the GPUs
    in both modes. Returned eigenvalues and eigenvectors are host NumPy arrays.

    Convergence uses the Ritz value ``theta`` and residual norm ``r``:
        - ``"abs"``: require ``r < tol``.
        - ``"rel"``: require ``r <= tol * max(abs(theta), 4e-11)``.
        - ``"norm"``: use PRIMME's operator-norm-scaled convergence test.
        - ``"energy"``: accept the relative residual test or stability of the
          tracked Ritz value within ``energy_tol``, subject to ``resnorm_cap``.
          Energy-based stopping can accept a residual larger than ``tol``.

    Args:
        H: Distributed real Hermitian operator.
        k: Positive number of eigenpairs to request.
        tol: Convergence tolerance interpreted by ``conv``; defaults to 1e-3.
        maxiter: Maximum matrix-vector products, passed to PRIMME's
            ``maxMatvecs``. ``None`` keeps PRIMME's default limit.
        ncv: Maximum number of basis vectors. ``None`` lets PRIMME choose.
        which: ``"SA"`` for smallest algebraic values (default), ``"LA"`` for
            largest algebraic, ``"SM"`` for smallest magnitude or ``"LM"`` for
            largest magnitude.
        method: PRIMME preset name; defaults to ``"PRIMME_GD_Olsen_plusK"``.
        conv: ``"abs"`` (default), ``"rel"``, ``"norm"`` or ``"energy"``.
        precond_diag_local: Diagonal for a shifted Jacobi preconditioner, in the
            operator's local row order (length ``H.n_local``). ``None`` disables
            the preconditioner. Three forms are accepted; the last two save a
            vector of length ``n_local`` each, which matters when memory limits
            the subspace size:

            - NumPy array, such as ``H.diag_local``: held on the host. Also, copied
              to the GPU on the GPU path.
            - CuPy array on the GPU, such as ``H.diag_local_device``:
              used as is, with no host copy and no extra device copy.
            - Factored diagonal, such as ``H.diag_local_factored``: recomputes
              each diagonal element when the preconditioner is applied, so no
              diagonal vector is stored on host or GPU. Any object with a
              ``size`` attribute and an
              ``apply_shifted_inverse(x, y, shift, offset=0)`` method works.
        v0_local: Optional real host starting vector, shape ``(H.n_local,)``, or
            block, shape ``(H.n_local, m)``. Converted to Fortran-order float64;
            at most ``k`` columns are used. ``None`` supplies no starting vectors.
            A ``SingleEntryStart`` from ``H.lowest_diagonal_start()`` initializes
            the first column directly in the solver's eigenvector buffer.
        return_eigenvectors: Include local eigenvectors; defaults to True.
        return_stats: Include a statistics dictionary; defaults to False.
        return_unconverged: Allow PRIMME status -3, including non-convergence,
            and expose its current result buffers; defaults to False. Buffers retain
            ``k`` entries and are not filtered to converged eigenpairs. Other PRIMME
            failures still raise.
        maxBlockSize: Optional maximum PRIMME block size.
        minRestartSize: Optional number of basis vectors retained at restart.
        maxPrevRetain: Optional maximum number of previous search directions
            retained. These three options preserve preset defaults when None.
        printLevel: PRIMME verbosity level; defaults to 0.
        monitor: Optional ``monitor(ritz_value, residual_norm)`` callback during
            convergence checks for ``abs``, ``rel`` and ``energy``. It is unused
            for ``norm``; defaults to None.
        gpu: Placement of PRIMME's linear-algebra steps: True for GPU, False
            for host. With a GPU-backed ``H``, matvecs run on GPUs in both modes.
            ``"auto"`` (default) chooses GPU when the native extension and
            operator advertise device support. GPU mode requires CuPy.
        initBasisMode: Optional PRIMME initialization constant name. ``None``
            keeps the preset's initialization mode.
        energy_tol: Ritz-value stability tolerance for ``energy`` stopping;
            defaults to 1e-6.
        energy_window: Number of previous distinct matrix-vector-count samples
            compared with the current Ritz value; defaults to 3.
        resnorm_cap: Residual upper bound for the energy-stability criterion;
            defaults to 1e-2. These energy options must be positive, with
            ``energy_window >= 1``, when ``conv="energy"``.

    Returns:
        By default, ``(evals, evecs_local)``. ``evals`` is a float64 array of
        shape ``(k,)``, identical on all solver ranks. ``evecs_local`` is a
        host float64 array of shape ``(H.n_local, k)`` containing this
        rank's rows; column j belongs to eigenvalue j. Eigenvectors remain
        distributed rather than being gathered into a global array. Global norms
        and residuals require contributions from all ranks.

        With eigenvectors disabled, returns ``evals``. With statistics enabled,
        returns ``(evals, evecs_local, stats)`` or ``(evals, stats)``. ``stats``
        includes PRIMME counts/timings, residual norms in ``rnorms``, convergence
        details and ``gpu_eigsh``. Rank-local timings or memory fields may differ.
        When unconverged returns are allowed, these shapes remain unchanged;
        the contents are not guaranteed to be converged eigenpairs.

    Raises:
        TypeError: The operator lacks the required local-vector interface.
        ValueError: Dimensions, local input shapes, target, convergence mode,
            GPU selection or a PRIMME option are invalid.
        ImportError: The native PRIMME extension or a required Python dependency
            is unavailable.
        RuntimeError: PRIMME fails, cannot use the requested backend, or does
            not converge and unconverged returns are disabled. With more than
            one rank, a failure inside the solve (other than not converging)
            aborts the MPI job instead, so other ranks do not wait forever.
    """

    _check_operator(H)
    options = EigshOptions(
        k=k,
        tol=tol,
        maxiter=maxiter,
        ncv=ncv,
        which=which,
        method=method,
        conv=conv,
        return_eigenvectors=return_eigenvectors,
        return_stats=return_stats,
        return_unconverged=return_unconverged,
        maxBlockSize=maxBlockSize,
        minRestartSize=minRestartSize,
        maxPrevRetain=maxPrevRetain,
        printLevel=printLevel,
        monitor=monitor,
        initBasisMode=initBasisMode,
        energy_tol=energy_tol,
        energy_window=energy_window,
        resnorm_cap=resnorm_cap,
    )

    def setup():

        inputs = _local_inputs(H, precond_diag_local, v0_local)
        backend = _load_backend()
        use_gpu = choose_leg(H, gpu, backend)
        callbacks = _local_callbacks(use_gpu, H, options, *inputs)
        if not use_gpu:
            (
                callbacks.spec_matvec,
                callbacks.spec_matvec_reason,
                callbacks.spec_matvec_override,
            ) = _host_speculation_mode(H, options, callbacks, backend)
        return backend, use_gpu, callbacks

    backend, use_gpu, callbacks = run_on_every_rank(H._comm, "eigensolver setup", setup)
    _agree_eigensolver_setup(H._comm, use_gpu, callbacks)

    if not use_gpu:
        _warn_pooled_basis_on_host_leg(H)

    # Disable sparse probing during the pooled-basis warmup matvec so the
    # all-zero probe vector exercises the dense steady-state buffers (allocating
    # them before we measure free HBM) and does not trip auto-mode probing.
    reset_probe = getattr(H, "_reset_sparse_probe", None)
    if reset_probe is not None and callbacks.pooled_basis:
        reset_probe(warmup=True)

    try:
        callbacks = _finish_callbacks(use_gpu, H, callbacks, options)
    finally:
        if reset_probe is not None:
            reset_probe()

    started = time.perf_counter()

    try:
        result = run_primme(backend, H, options, callbacks)
    except BaseException as exc:
        if _abort_on_solver_error(H._comm, exc):
            # Comm.Free is collective: the other ranks are still in the solve.
            callbacks.primme_comm = None
        raise
    finally:
        if callbacks.pooled_basis:
            _release_pooled_basis(backend)

        if callbacks.primme_comm is not None:
            callbacks.primme_comm.Free()
            callbacks.primme_comm = None

    if H._comm.Get_rank() == 0:
        logger.info(
            "PRIMME solve returned: requested_eigenpairs=%d, leg=%s, elapsed=%.2f s",
            k,
            "GPU" if use_gpu else "host",
            time.perf_counter() - started,
            extra={"gpu_rank": 0},
        )

    return _host_result(result, use_gpu, options, callbacks.host_evecs)


@dataclass(frozen=True)
class EigshOptions:
    k: int
    tol: float
    maxiter: int | None
    ncv: int | None
    which: str
    method: str
    conv: str
    return_eigenvectors: bool
    return_stats: bool
    return_unconverged: bool
    maxBlockSize: int | None
    minRestartSize: int | None
    maxPrevRetain: int | None
    printLevel: int
    monitor: object
    initBasisMode: str | None = None
    energy_tol: float = 1e-6
    energy_window: int = 3
    resnorm_cap: float = 1e-2

    def __post_init__(self):

        if self.which not in {"SA", "LA", "SM", "LM"}:
            raise ValueError("which must be one of 'SA', 'LA', 'SM', or 'LM'")
        if self.conv not in {"abs", "rel", "energy", "norm"}:
            raise ValueError("conv must be 'abs', 'rel', 'energy' or 'norm'")
        if self.conv == "energy" and not (
            self.energy_tol > 0 and self.energy_window >= 1 and self.resnorm_cap > 0
        ):
            raise ValueError(
                "conv='energy' needs energy_tol > 0, energy_window >= 1 and resnorm_cap > 0"
            )


@dataclass
class SolverCallbacks:
    precond_diag_local: np.ndarray | None
    v0_local: np.ndarray | SingleEntryStart | None
    gpu_evecs: object = None
    gpu_matvec: object = None
    gpu_precond: object = None
    gpu_init_size: int = 0
    overlap_matvec: object = None
    pinned_basis: bool = False
    primme_comm: object = None
    spec_matvec: bool = False
    spec_matvec_reason: str = ""
    spec_matvec_override: bool | None = None
    pooled_basis: bool = False
    host_evecs: np.ndarray | None = None


def _check_operator(H):

    if hasattr(H, "_is_primary") and not H._is_primary:
        raise RuntimeError(
            "distributed_primme_eigsh must only be called on primary ranks "
            "(task_id == 0).  Worker ranks must call H.run_workers() instead."
        )
    if not hasattr(H, "_matvec") or not hasattr(H, "n_local"):
        raise TypeError("H must expose H._matvec(v_local) and H.n_local")
    if not hasattr(H, "_comm"):
        raise TypeError("H must expose H._comm, usually mpi4py.MPI.COMM_WORLD")
    if len(H.shape) != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"H must be square, got shape={H.shape!r}")


def _local_inputs(H, precond_diag_local, v0_local):

    n_local = int(H.n_local)
    if _is_factored(precond_diag_local):
        if int(precond_diag_local.size) != n_local:
            raise ValueError(
                "precond_diag_local must have size "
                f"{n_local}, got {int(precond_diag_local.size)}"
            )
    elif _is_device_array(precond_diag_local):
        import cupy  # noqa: PLC0415

        precond_diag_local = cupy.ascontiguousarray(
            precond_diag_local, dtype=cupy.float64
        ).reshape(-1)
        if precond_diag_local.shape != (n_local,):
            raise ValueError(
                "precond_diag_local must have shape "
                f"({n_local},), got {precond_diag_local.shape}"
            )
    elif precond_diag_local is not None:
        precond_diag_local = np.asarray(precond_diag_local, dtype=np.float64)
        if precond_diag_local.shape != (n_local,):
            raise ValueError(
                "precond_diag_local must have shape "
                f"({n_local},), got {precond_diag_local.shape}"
            )
    if isinstance(v0_local, SingleEntryStart):
        if v0_local.size != n_local or (
            v0_local.index is not None and not 0 <= v0_local.index < n_local
        ):
            raise ValueError(
                "single-entry start does not match local vector dimensions"
            )
    elif v0_local is not None:
        v0_local = np.asarray(v0_local, dtype=np.float64, order="F")
        if v0_local.ndim == 1:
            v0_local = v0_local.reshape((n_local, 1), order="F")
        if v0_local.shape[0] != n_local:
            raise ValueError(
                f"v0_local must have {n_local} local rows, got {v0_local.shape}"
            )
    return precond_diag_local, v0_local


def _is_device_array(x) -> bool:

    return x is not None and hasattr(x, "__cuda_array_interface__")


def _is_factored(x) -> bool:

    return x is not None and hasattr(x, "apply_shifted_inverse")


def _on_gpu(x) -> bool:

    return _is_device_array(x) or _is_factored(x)


def choose_leg(H, gpu, backend) -> bool:

    if isinstance(gpu, str):
        if gpu != "auto":
            raise ValueError(f"gpu must be True, False or 'auto', got {gpu!r}")
        return (
            bool(getattr(H, "supports_device_matvec", False))
            and backend.gpu_backend_available()
        )
    use_gpu = bool(gpu)
    if use_gpu and not getattr(H, "supports_device_matvec", False):
        raise ValueError(
            "gpu=True but H does not support device matvecs "
            "(H.supports_device_matvec is falsy)"
        )
    return use_gpu


def _warn_pooled_basis_on_host_leg(H) -> None:
    """Warns on rank 0 that FQ_PRIMME_POOLED_BASIS has no effect on the host leg."""

    if config.read("FQ_PRIMME_POOLED_BASIS") and H._comm.Get_rank() == 0:
        logger.warning(
            "FQ_PRIMME_POOLED_BASIS requested, but the eigensolver runs on the host "
            "leg (gpu_eigsh is off): the flag has no effect and the PRIMME basis "
            "stays in host memory. Use the GPU leg for the pooled basis."
        )


def _local_callbacks(
    use_gpu, H, options, precond_diag_local, v0_local
) -> SolverCallbacks:

    n_local = int(H.n_local)
    if use_gpu:
        return _gpu_leg_callbacks(H, n_local, options, precond_diag_local, v0_local)
    return _host_leg_local(H, n_local, precond_diag_local, v0_local)


def _finish_callbacks(use_gpu, H, callbacks, options) -> SolverCallbacks:
    """Complete collective callback setup and wrap callbacks with MPI abort guards."""
    if not use_gpu:
        _host_leg_collective(H, callbacks, options)
    elif callbacks.pooled_basis:
        _abort_on_rank_error(_warmup_pooled_basis, H._comm, "warm-up matvec")(
            H, callbacks.gpu_matvec
        )
        _reserve_pooled_basis(H, options)

    callbacks.gpu_matvec = _abort_on_rank_error(callbacks.gpu_matvec, H._comm, "matvec")
    callbacks.gpu_precond = _abort_on_rank_error(
        callbacks.gpu_precond, H._comm, "preconditioner"
    )

    if callbacks.overlap_matvec is not None:
        callbacks.overlap_matvec = _GuardedOverlap(callbacks.overlap_matvec, H._comm)

    return callbacks


# PRIMME methods that need no local-size GPU arrays besides V and W; the others
# allocate several more, which would not fit next to the pooled basis.
_POOLED_BASIS_METHODS = frozenset(
    {
        "PRIMME_GD_Olsen_plusK",
        "PRIMME_DEFAULT_MIN_MATVECS",
        "PRIMME_GD",
        "PRIMME_GD_plusK",
        "PRIMME_Arnoldi",
    }
)


def _gpu_leg_callbacks(
    H, n_local, options, precond_diag_local, v0_local
) -> SolverCallbacks:

    import cupy  # noqa: PLC0415

    cupy.get_default_memory_pool().free_all_blocks()
    pooled_basis = bool(config.read("FQ_PRIMME_POOLED_BASIS"))
    if pooled_basis:
        if not options.ncv:
            raise ValueError(
                "FQ_PRIMME_POOLED_BASIS needs ncv (the number of basis vectors), "
                "which sets the size of the pooled basis"
            )
        if options.method not in _POOLED_BASIS_METHODS:
            raise ValueError(
                f"FQ_PRIMME_POOLED_BASIS does not support method={options.method!r}: "
                "the pooled basis holds V and W only, and this method allocates "
                "more vectors of the local size on the GPU during the solve. Use "
                "one of " + ", ".join(sorted(_POOLED_BASIS_METHODS))
            )
        _check_coherent_host_link()
    elif options.ncv:
        _check_gpu_basis_fits(n_local, int(options.ncv))
    callbacks = SolverCallbacks(None, None)
    k = int(options.k)
    sparse_start = isinstance(v0_local, SingleEntryStart)
    if sparse_start:
        init_size = 1
    else:
        init_size = 0 if v0_local is None else min(k, int(v0_local.shape[1]))
    if pooled_basis:
        callbacks.host_evecs, callbacks.gpu_evecs = _abort_on_rank_error(
            _host_evecs, H._comm, "eigenvector placement"
        )(n_local, k)
        if sparse_start:
            if v0_local.index is not None:
                callbacks.host_evecs[v0_local.index, 0] = 1.0
        elif init_size:
            callbacks.host_evecs[:, :init_size] = v0_local[:, :init_size]
    else:
        callbacks.gpu_evecs = cupy.zeros((n_local, k), dtype=cupy.float64, order="F")
        if sparse_start:
            if v0_local.index is not None:
                callbacks.gpu_evecs[v0_local.index, 0] = 1.0
        elif init_size:
            _copy_to_device_columns(v0_local, callbacks.gpu_evecs, init_size)
    callbacks.gpu_init_size = init_size
    if precond_diag_local is not None:
        callbacks.gpu_precond = _make_gpu_precond(precond_diag_local, n_local)
    callbacks.gpu_matvec = _make_gpu_block_matvec(H, n_local, stage=pooled_basis)
    callbacks.pooled_basis = pooled_basis
    # The basis budget is free GPU memory, so return CuPy's cached blocks.
    cupy.get_default_memory_pool().free_all_blocks()
    return callbacks


def _host_evecs(n_local: int, k: int):
    """Returns host and device views of PRIMME's eigenvector array in host memory.

    PRIMME uses it little during the solve, so keeping it on the host leaves
    one more local vector of GPU memory per eigenpair for the basis.
    """
    import mmap  # noqa: PLC0415

    import cupy  # noqa: PLC0415

    count = int(n_local) * int(k)
    nbytes = count * 8
    buf = mmap.mmap(-1, max(nbytes, 1), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    host = np.frombuffer(buf, dtype=np.float64, count=count).reshape(
        (int(n_local), int(k)), order="F"
    )
    if nbytes:
        ok, why, _ = _load_backend().pooled_host_place(host.ctypes.data, nbytes)
        if not ok:
            raise MemoryError(
                f"placing PRIMME's eigenvectors in host memory failed: {why}"
            )
    memory = cupy.cuda.UnownedMemory(
        host.ctypes.data, nbytes, host, cupy.cuda.Device().id
    )
    device = cupy.ndarray(
        host.shape,
        dtype=cupy.float64,
        memptr=cupy.cuda.MemoryPointer(memory, 0),
        order="F",
    )
    return host, device


_HOST_COPY_ROWS = 1 << 22


def _copy_to_device_columns(host, device, columns: int):
    """Copy the first columns of a host block to a device block."""
    n = int(host.shape[0])
    buf = np.empty(min(n, _HOST_COPY_ROWS), dtype=np.float64)
    for j in range(int(columns)):
        for r0 in range(0, n, buf.size):
            m = min(buf.size, n - r0)
            buf[:m] = host[r0 : r0 + m, j]
            device[r0 : r0 + m, j].set(buf[:m])


# CUDA runtime device attribute (cudaDevAttrPageableMemoryAccessUsesHostPageTables).
_CUDA_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES = 100


def _check_coherent_host_link() -> None:
    """Raises unless the GPU reads ordinary host memory directly (NVLink-C2C).

    The pooled basis relies on it; over PCIe the GPU either cannot read such
    memory or copies it to the GPU on access.
    """

    import cupy  # noqa: PLC0415

    try:
        value = int(
            cupy.cuda.runtime.deviceGetAttribute(
                _CUDA_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES, cupy.cuda.Device().id
            )
        )
    except cupy.cuda.runtime.CUDARuntimeError:
        value = 0
    if value != 1:
        raise RuntimeError(
            "FQ_PRIMME_POOLED_BASIS needs a GPU that reads host memory directly over "
            "NVLink-C2C (GH200, GB200); this GPU does not "
            "(cudaDevAttrPageableMemoryAccessUsesHostPageTables is not 1). Unset "
            "FQ_PRIMME_POOLED_BASIS."
        )


def _check_gpu_basis_fits(n_local: int, ncv: int):

    import cupy  # noqa: PLC0415

    _free, _total = cupy.cuda.runtime.memGetInfo()
    _need = 2 * n_local * ncv * 8
    if _need > 0.95 * _free:
        raise RuntimeError(
            f"GPU PRIMME path: device basis V+W needs ~{_need / 1e9:.1f} "
            f"GB but only {_free / 1e9:.1f} GB HBM is free on this "
            f"rank. Use ncv <= {int(0.95 * _free / (16 * n_local))}, "
            "use more ranks, set FQ_PRIMME_POOLED_BASIS=1 on an NVLink-C2C GPU, "
            "or pass gpu=False."
        )


def _host_leg_callbacks(H, n_local, precond_diag_local, v0_local) -> SolverCallbacks:

    callbacks = _host_leg_local(H, n_local, precond_diag_local, v0_local)
    _host_leg_collective(H, callbacks)
    return callbacks


def _host_leg_local(H, n_local, precond_diag_local, v0_local) -> SolverCallbacks:

    callbacks = SolverCallbacks(precond_diag_local, v0_local)

    if _on_gpu(precond_diag_local):
        # A device diagonal: the GPU applies the preconditioner to the host
        # vectors, so the host keeps no copy of the diagonal.
        _pc_tile = int(config.read("FQ_PRIMME_GPU_PRECOND_TILE"))
        callbacks.gpu_precond = _make_host_gpu_precond(
            precond_diag_local, n_local, _pc_tile
        )
        callbacks.precond_diag_local = None
    elif precond_diag_local is not None and config.read("FQ_PRIMME_GPU_PRECOND"):
        import cupy  # noqa: PLC0415

        cupy.get_default_memory_pool().free_all_blocks()
        _pc_tile = int(config.read("FQ_PRIMME_GPU_PRECOND_TILE"))
        callbacks.gpu_precond = _make_host_gpu_precond(
            precond_diag_local, n_local, _pc_tile
        )
        callbacks.precond_diag_local = None

    if getattr(H, "supports_device_matvec", False):
        callbacks.gpu_matvec = _make_host_direct_matvec(
            H, n_local, allow_mpi=_worker_allow_mpi(H._comm)
        )
        callbacks.pinned_basis = bool(config.read("FQ_PRIMME_PINNED_BASIS"))

    return callbacks


def _host_speculation_mode(H, options, callbacks, backend):
    """Decide whether speculative matvecs should run on the host leg.

    Returns ``(enabled, reason, explicit_override)``. When
    ``FQ_PRIMME_SPEC_MATVEC`` is not explicitly set, speculation is disabled for
    small local vector sizes on multi-threaded NCCL solves where the chunked
    speculation handoff costs more than the overlap saves.
    """
    if not getattr(H, "supports_device_matvec", False):
        return False, "", None

    requested = bool(config.read("FQ_PRIMME_SPEC_MATVEC"))
    explicit = bool(os.environ.get("FQ_PRIMME_SPEC_MATVEC", "").strip())
    override = requested if explicit else None

    if explicit or not (
        getattr(H, "_backend_name", "") == "nccl"
        and options.k == 1
        and options.ncv == 4
        and options.method == "PRIMME_GD_Olsen_plusK"
        and options.maxBlockSize in (None, 1)
        and options.which == "SA"
        and callbacks.precond_diag_local is not None
        and callbacks.gpu_precond is None
    ):
        return requested, "", override

    threads = int(backend.openmp_max_threads())
    threshold = 0

    if 8 <= threads <= 36:
        threshold = 262144

    if 32 <= threads <= 36:
        threshold = 2097152

    rows = int(H.shape[0])
    ranks = H._comm.Get_size()

    if threshold and rows <= threshold * ranks:
        reason = (
            f"bounded default: mean rows {rows}/{ranks} <= {threshold}, "
            f"OpenMP maximum {threads}; FQ_PRIMME_SPEC_MATVEC=1 overrides"
        )
        return False, reason, None

    return requested, "", None


def _agree_eigensolver_setup(comm, use_gpu, callbacks):
    """Collectively verify that all ranks selected the same leg and speculation mode."""
    reports = comm.allgather(
        (
            use_gpu,
            callbacks.spec_matvec,
            callbacks.spec_matvec_reason,
            callbacks.spec_matvec_override,
        )
    )

    if len({report[0] for report in reports}) > 1:
        raise RuntimeError(
            "eigensolver leg differs across ranks: "
            + "; ".join(
                f"rank {rank}: {'GPU' if report[0] else 'host'} leg"
                for rank, report in enumerate(reports)
            )
        )

    if use_gpu:
        return

    if len({report[3] for report in reports}) > 1:
        raise RuntimeError("FQ_PRIMME_SPEC_MATVEC differs across ranks")

    # Automatic speculation must be unanimous so every rank enters the same
    # PRIMME speculative-matvec protocol.
    callbacks.spec_matvec = all(report[1] for report in reports)
    callbacks.spec_matvec_reason = next(
        (report[2] for report in reports if not report[1] and report[2]), ""
    )


def _host_leg_collective(H, callbacks, options=None) -> None:

    if getattr(H, "supports_device_matvec", False):
        direct = callbacks.gpu_matvec
        overlap, reason = _host_overlap_mode(H)

        if overlap:
            callbacks.overlap_matvec = direct
            if options is None:
                callbacks.spec_matvec = bool(config.read("FQ_PRIMME_SPEC_MATVEC"))
            if H._comm.Get_size() > 1:
                # Duplicate the communicator so PRIMME reductions on the main
                # thread do not collide with any operator traffic on H._comm.
                callbacks.primme_comm = H._comm.Dup()
        else:
            callbacks.spec_matvec = False

        spec_blocked = (
            callbacks.spec_matvec
            and callbacks.gpu_precond is not None
            and callbacks.precond_diag_local is None
        )

        if H._comm.Get_rank() == 0:
            spec = "on" if callbacks.spec_matvec else "off"

            if overlap and callbacks.spec_matvec_reason:
                spec = f"off ({callbacks.spec_matvec_reason})"

            if spec_blocked:
                spec = "off (GPU preconditioner)"
                logger.info(
                    "PRIMME host leg: FQ_PRIMME_GPU_PRECOND=1 disables speculative "
                    "matvecs (the spec pass needs the host preconditioner diagonal)",
                    extra={"gpu_rank": 0},
                )

            logger.info(
                "PRIMME host leg: page_locked_basis=%s, matvec_overlap=%s (%s), spec_matvec=%s",
                "on" if callbacks.pinned_basis else "off",
                "on" if overlap else "off",
                reason,
                spec,
                extra={"gpu_rank": 0},
            )

    if options is not None and logger.isEnabledFor(logging.INFO):
        _log_host_memory_estimate(H, callbacks, options)


def _log_host_memory_estimate(H, callbacks, options):

    n_local = int(H.n_local)
    ncv = int(options.ncv or 0)
    k = int(options.k)

    if min(n_local, ncv, k) <= 0:
        return

    budget_spec = (
        callbacks.spec_matvec
        and callbacks.overlap_matvec is not None
        and callbacks.gpu_precond is None
        and k == 1
        and (options.maxBlockSize or 0) <= 1
        and ncv <= 64
    )
    vector_gib = 8 * n_local / 2**30
    basis = 2 * ncv * vector_gib
    speculative = 2 * vector_gib if budget_spec else 0.0
    working = k * vector_gib
    rank = H._comm.Get_rank()
    logger.info(
        "PRIMME host memory estimate (rank %d, FP64): V+W=%.3f GiB, "
        "spec T+Y=%.3f GiB, working eigenvectors=%.3f GiB, total additional=%.3f GiB",
        rank,
        basis,
        speculative,
        working,
        basis + speculative + working,
        extra={"gpu_rank": rank},
    )


def _worker_allow_mpi(comm) -> bool:
    """Return whether the matvec worker thread may safely invoke MPI collectives."""
    if comm.Get_size() == 1:
        return True

    from ..distributed.local_comm import LocalComm  # noqa: PLC0415

    if isinstance(comm, LocalComm):
        return True

    from mpi4py import MPI  # noqa: PLC0415

    return MPI.Query_thread() == MPI.THREAD_MULTIPLE


def _host_overlap_mode(H):
    """Collectively decide whether host-leg PRIMME can overlap matvecs on a worker thread.

    Overlapping runs ``H._matvec`` on a background thread while PRIMME runs
    orthogonalization and MPI reductions on the main thread. Without
    ``MPI_THREAD_MULTIPLE``, the worker thread must not call MPI, so only the
    NCCL backend is eligible (and only when sparse-probe and diagnostic MPI
    collectives are not required inside the matvec).
    """
    if not config.read("FQ_PRIMME_OVERLAP_MATVEC"):
        return False, "FQ_PRIMME_OVERLAP_MATVEC is off"

    comm = H._comm

    if comm.Get_size() == 1:
        return True, "one rank"

    from ..distributed.diagnostics import _debug_matvec_enabled  # noqa: PLC0415
    from ..distributed.local_comm import LocalComm  # noqa: PLC0415

    if isinstance(comm, LocalComm):
        return False, "in-process ranks"

    from mpi4py import MPI  # noqa: PLC0415

    backend = getattr(H, "_backend_name", "")
    settings = getattr(H, "_recorder_settings", None)
    diagnostics = _debug_matvec_enabled() or (
        settings is not None and any(vars(settings).values())
    )
    multiple = MPI.Query_thread() == MPI.THREAD_MULTIPLE

    if diagnostics:
        local, reason = False, "matvec diagnostics run MPI collectives"
    elif backend == "nccl":
        if multiple:
            local, reason = True, "nccl backend"
        elif getattr(H, "_sparse_mode", "off") == "probe":
            local, reason = (
                False,
                "nccl backend with FQ_MATVEC_WITH_SP_VEC=probe requires MPI_THREAD_MULTIPLE",
            )
        else:
            local, reason = True, "nccl backend (worker MPI disabled)"
    elif multiple:
        local, reason = True, f"{backend} backend with MPI_THREAD_MULTIPLE"
    else:
        local, reason = False, f"{backend} backend without MPI_THREAD_MULTIPLE"

    if not comm.allreduce(int(local), op=MPI.MIN):
        return False, reason if not local else "off on another rank"

    return True, reason


def run_primme(backend, H, options, callbacks):

    return backend.eigsh(
        H,
        int(options.k),
        float(options.tol),
        -1 if options.maxiter is None else int(options.maxiter),
        0 if options.ncv is None else int(options.ncv),
        options.which,
        options.method,
        options.conv,
        callbacks.precond_diag_local,
        callbacks.v0_local,
        bool(options.return_eigenvectors),
        bool(options.return_stats),
        bool(options.return_unconverged),
        0 if options.maxBlockSize is None else int(options.maxBlockSize),
        0 if options.minRestartSize is None else int(options.minRestartSize),
        0 if options.maxPrevRetain is None else int(options.maxPrevRetain),
        int(options.printLevel),
        options.monitor,
        callbacks.gpu_evecs,
        callbacks.gpu_matvec,
        callbacks.gpu_init_size,
        callbacks.gpu_precond,
        "" if options.initBasisMode is None else str(options.initBasisMode),
        callbacks.overlap_matvec,
        bool(callbacks.pinned_basis),
        callbacks.primme_comm,
        bool(callbacks.spec_matvec),
        float(options.energy_tol),
        int(options.energy_window),
        float(options.resnorm_cap),
    )


def _host_result(result, use_gpu, options, host_evecs=None):

    if use_gpu and options.return_eigenvectors:
        import cupy  # noqa: PLC0415

        def to_host(part):
            if not isinstance(part, cupy.ndarray):
                return part
            if host_evecs is not None and part.ndim == 2:
                cupy.cuda.Device().synchronize()  # PRIMME's last writes to it
                return host_evecs[:, : part.shape[1]]  # same memory, no copy
            return cupy.asnumpy(part)

        if isinstance(result, tuple):
            result = tuple(to_host(part) for part in result)
        else:
            result = to_host(result)
    if (
        options.return_stats
        and isinstance(result, tuple)
        and isinstance(result[-1], dict)
    ):
        result[-1]["gpu_eigsh"] = bool(use_gpu)
    return result


# PRIMME status that every rank returns together (not converged).
_PRIMME_NOT_CONVERGED = -3


def _abort_on_solver_error(comm, exc) -> bool:
    """Aborts the MPI job if PRIMME failed inside the solve; returns whether it did.

    Such an error (for example a failed GPU allocation) can happen on one rank
    only, and the other ranks would then wait forever in a PRIMME reduction.
    Not converged (-3) happens on every rank together, so it is raised normally.
    """
    code = getattr(exc, "primme_code", None)
    if comm.Get_size() == 1 or code is None or code == _PRIMME_NOT_CONVERGED:
        return False
    import sys  # noqa: PLC0415
    import traceback  # noqa: PLC0415

    sys.stderr.write(
        f"PRIMME solve failed on rank {comm.Get_rank()}: "
        f"{type(exc).__name__}: {exc}\n"
        "Aborting the MPI job to prevent other ranks from waiting indefinitely in collective operations.\n"
    )
    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    sys.stderr.flush()
    comm.Abort(1)
    return True


def _abort_on_rank_error(fn, comm, what: str):

    if fn is None or comm.Get_size() == 1:
        return fn

    def _guarded(*args):

        try:
            return fn(*args)
        except BaseException:  # noqa: BLE001
            import sys  # noqa: PLC0415
            import traceback  # noqa: PLC0415

            sys.stderr.write(
                f"PRIMME {what} callback failed on rank {comm.Get_rank()}. "
                "Aborting the MPI job to prevent other ranks from waiting indefinitely in collective operations.\n"
            )
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            comm.Abort(1)
            raise

    return _guarded


def _device_vector_wrapper(n_local: int):

    import cupy  # noqa: PLC0415

    n = int(n_local)

    def _wrap(ptr):

        if n == 0:
            return cupy.empty(0, dtype=cupy.float64)
        mem = cupy.cuda.UnownedMemory(int(ptr), n * 8, owner=None)
        return cupy.ndarray(
            (n,), dtype=cupy.float64, memptr=cupy.cuda.MemoryPointer(mem, 0)
        )

    return _wrap


def _make_gpu_block_matvec(H, n_local: int, stage: bool = False):

    import cupy  # noqa: PLC0415

    _wrap = _device_vector_wrapper(n_local)
    d_x = cupy.empty(int(n_local), dtype=cupy.float64) if stage else None
    d_y = cupy.empty(int(n_local), dtype=cupy.float64) if stage else None
    # A kernel, not a CUDA copy: a column of a pooled basis array can span its
    # GPU and host parts, and a CUDA copy fails across that boundary.
    copy = cupy.ElementwiseKernel("float64 x", "float64 y", "y = x", "fq_basis_copy")

    def _block_matvec(x_ptr, ldx, y_ptr, ldy, block_size):

        cupy.cuda.runtime.deviceSynchronize()
        for j in range(block_size):
            x_j = _wrap(int(x_ptr) + 8 * int(ldx) * j)
            y_j = _wrap(int(y_ptr) + 8 * int(ldy) * j)
            if stage:
                copy(x_j, d_x)
                H._matvec(d_x, out=d_y)
                copy(d_y, y_j)
            else:
                H._matvec(x_j, out=y_j)
        cupy.cuda.runtime.deviceSynchronize()

    _block_matvec.staging = (d_x, d_y)
    return _block_matvec


# GPU memory the pooled basis leaves free by default (FQ_PRIMME_HBM_RESERVE_GB), in GiB.
_DEFAULT_HBM_RESERVE_GIB = 4.0
_GIB = 1 << 30


def _warmup_pooled_basis(H, matvec):
    """Runs one matvec so that the operator allocates its buffers first.

    Free GPU memory is then close to its value during the solve, so the basis
    can take all of it but the reserve.
    """
    import cupy  # noqa: PLC0415

    d_x, d_y = matvec.staging
    d_x.fill(0.0)
    H._matvec(d_x, out=d_y)
    cupy.cuda.runtime.deviceSynchronize()
    cupy.get_default_memory_pool().free_all_blocks()


def _cpus_off_gpu_node(node: int) -> bool:
    """Whether this process may run on CPUs outside its GPU's NUMA node ``node``."""

    if node < 0:
        return False
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            text = f.read().strip()
        cpus = set()
        for part in text.split(","):
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    except (OSError, ValueError):
        return False
    return not os.sched_getaffinity(0) <= cpus


def _reserve_pooled_basis(H, options) -> None:
    """Reserves V and W (``n_local x ncv`` each) on every rank before PRIMME starts.

    Reserving before the solve lets all ranks raise the same error together; a
    failure inside PRIMME would leave the other ranks waiting. Rank 0 warns about
    NUMA nodes short of free memory but does not stop: the kernel may still
    reclaim enough. Collective: call it on every rank.
    """
    import socket  # noqa: PLC0415

    import cupy  # noqa: PLC0415

    backend = _load_backend()
    nbytes = int(H.n_local) * int(options.ncv) * 8
    budget_gib = config.read("FQ_PRIMME_HBM_BUDGET_GB")
    if budget_gib is not None:
        budget = int(float(budget_gib) * _GIB)
    else:
        reserve_gib = config.read("FQ_PRIMME_HBM_RESERVE_GB")
        reserve = (
            _DEFAULT_HBM_RESERVE_GIB if reserve_gib is None else float(reserve_gib)
        )
        free, _total = cupy.cuda.runtime.memGetInfo()
        budget = max(0, int(free) - int(reserve * _GIB))
    hostname = socket.gethostname()
    plan = tuple(backend.pooled_basis_plan(nbytes, 2, budget))
    plans = H._comm.allgather((hostname,) + plan)
    failed, short = _pooled_basis_plan_problems(plans)
    if failed:
        raise RuntimeError(
            "could not place the pooled PRIMME basis: " + "; ".join(failed)
        )
    if short and H._comm.Get_rank() == 0:
        logger.warning(
            "pooled PRIMME basis: %s. Placing the host part can take minutes while "
            "the kernel reclaims memory; if too little is reclaimable, the job ends "
            "out of memory or with a node failure (see GPU_USER_GUIDE.md)",
            "; ".join(short),
        )
    ok, why = backend.pooled_basis_reserve(nbytes, 2, budget)
    _reserved, _taken, parts = backend.pooled_basis_state()
    report = (
        bool(ok),
        why,
        hostname,
        sum(device for device, _host in parts),
        sum(host for _device, host in parts),
        _cpus_off_gpu_node(plan[3]),
    )
    reports = H._comm.allgather(report)
    failed = [
        f"rank {rank} ({host}): {text}"
        for rank, (good, text, host, *_rest) in enumerate(reports)
        if not good
    ]
    if failed:
        if ok:
            backend.pooled_basis_release()
        raise RuntimeError(
            "could not place the pooled PRIMME basis: "
            + "; ".join(failed)
            + ". Use more ranks or nodes, a smaller ncv, or nodes with more free memory"
        )
    if H._comm.Get_rank() == 0:
        devices = [rep[3] / _GIB for rep in reports]
        hosts = [rep[4] / _GIB for rep in reports]
        logger.info(
            "PRIMME pooled basis: 2 arrays of %.1f GiB per rank; GPU part %.1f-%.1f "
            "GiB, host part %.1f-%.1f GiB per rank",
            nbytes / _GIB,
            min(devices),
            max(devices),
            min(hosts),
            max(hosts),
            extra={"gpu_rank": 0},
        )
        off = [rank for rank, rep in enumerate(reports) if rep[5]]
        if off:
            logger.warning(
                "%d rank(s) may run on CPUs outside the host NUMA node of their GPU "
                "(ranks %s); bind each rank to the CPUs of its GPU's NUMA node, as "
                "shown by nvidia-smi topo -m",
                len(off),
                ", ".join(map(str, off[:16])) + (" ..." if len(off) > 16 else ""),
            )


def _pooled_basis_plan_problems(plans):
    """Returns ``(failed, short)`` messages for the gathered plans.

    ``plans[rank] = (host, ok, reason, host_bytes, numa_node, node_free)``.
    ``failed``: ranks that cannot plan. ``short``: NUMA nodes whose ranks need
    more than the free memory (lowest reading), which excludes reclaimable memory.
    """
    failed = [
        f"rank {rank} ({host}): {reason}"
        for rank, (host, ok, reason, *_rest) in enumerate(plans)
        if not ok
    ]
    short = []
    demand, free, ranks = {}, {}, {}
    for host, ok, _reason, host_bytes, node, node_free in plans:
        if not ok or node < 0 or node_free < 0:
            continue
        key = (host, node)
        demand[key] = demand.get(key, 0) + host_bytes
        free[key] = min(free.get(key, node_free), node_free)
        ranks[key] = ranks.get(key, 0) + 1
    for key in sorted(demand):
        if demand[key] > free[key]:
            host, node = key
            short.append(
                f"{host} NUMA node {node}: {ranks[key]} rank(s) need "
                f"{demand[key] / _GIB:.1f} GiB of host memory, {free[key] / _GIB:.1f} GiB free"
            )
    return failed, short


def _release_pooled_basis(backend) -> None:
    """Releases the pooled basis; warns if PRIMME did not take all of it."""

    reserved, taken, _parts = backend.pooled_basis_state()
    if reserved and taken < reserved:
        logger.warning(
            "PRIMME took %d of the %d pooled basis arrays (a basis array of another "
            "size was allocated in GPU memory instead)",
            taken,
            reserved,
        )
    backend.pooled_basis_release()


class _HostDirectMatvec:
    """Host-leg GPU matvec adapter supporting synchronous and overlapped/speculative runs.

    When overlapped, ``start()`` launches ``_run()`` on a daemon worker thread so
    PRIMME can continue host linear algebra concurrently. ``_input_ready`` marks
    when ``x_ptr`` has been copied to the GPU and may be overwritten by PRIMME;
    in speculative mode, ``_copy_in_chunks()`` streams ``x_ptr`` as PRIMME
    produces it and waits on ``spec_wait_output_free()`` before writing ``y_ptr``.
    """

    def __init__(self, H, n_local: int, allow_mpi: bool = True):

        import ctypes  # noqa: PLC0415

        import cupy  # noqa: PLC0415

        self._H = H
        self._cupy = cupy
        self._allow_mpi = bool(allow_mpi)
        n = int(n_local)
        self._d_x = cupy.empty(n, dtype=cupy.float64)
        self._d_y = cupy.empty(n, dtype=cupy.float64)
        self._col_t = ctypes.c_double * n
        self._device = cupy.cuda.Device().id
        self._thread = None
        self._input_ready = threading.Event()
        self._error = None
        self._accepted = 0
        self._discarded = 0
        self._wait_seconds = 0.0
        self._thread_seconds = 0.0
        self._spec = False
        self._backend = _load_backend()
        self._dot = 0.0
        self._d_dot = cupy.zeros(1, dtype=cupy.float64)

    def _host(self, ptr):

        return np.frombuffer(self._col_t.from_address(int(ptr)), dtype=np.float64)

    def __call__(self, x_ptr, ldx, y_ptr, ldy, block_size):

        for j in range(block_size):
            self._d_x.set(self._host(int(x_ptr) + 8 * int(ldx) * j))
            self._H._matvec(self._d_x, out=self._d_y)
            self._cupy.cuda.runtime.deviceSynchronize()
            self._d_y.get(out=self._host(int(y_ptr) + 8 * int(ldy) * j))

    def start(self, x_ptr, y_ptr, spec=False):

        if self._thread is not None:
            raise RuntimeError("an overlapped matvec is still running")

        self._error = None
        self._spec = bool(spec)
        self._input_ready.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(int(x_ptr), int(y_ptr), self._spec),
            name="fq-primme-matvec",
            daemon=True,
        )
        self._thread.start()

    def _run(self, x_ptr, y_ptr, spec):

        started = time.perf_counter()

        try:
            with self._cupy.cuda.Device(self._device):
                try:
                    if spec:
                        self._copy_in_chunks(x_ptr)
                    else:
                        self._d_x.set(self._host(x_ptr))
                finally:
                    # Unblock PRIMME as soon as x_ptr is copied (or failed) so it
                    # can reuse the host input buffer or observe the error.
                    self._input_ready.set()

                # Suppress sparse probing when worker MPI is disallowed so no
                # MPI collectives run on this background thread without
                # MPI_THREAD_MULTIPLE.
                self._H._matvec(
                    self._d_x, out=self._d_y, allow_sparse_probe=self._allow_mpi
                )

                if spec:
                    from cupy import cublas  # noqa: PLC0415

                    cublas.dot(self._d_x, self._d_y, out=self._d_dot)

                self._cupy.cuda.runtime.deviceSynchronize()

                if spec:
                    # Wait until PRIMME releases the speculative output slot
                    # before copying the GPU result back to host memory.
                    self._backend.spec_wait_output_free()

                self._d_y.get(out=self._host(y_ptr))

                if spec:
                    self._dot = float(self._d_dot.get()[0])
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
        finally:
            self._input_ready.set()
            self._thread_seconds += time.perf_counter() - started

    def _copy_in_chunks(self, x_ptr):

        n = self._d_x.size
        chunk = max(1, int(self._backend.spec_chunk_rows()))
        host = self._host(x_ptr)

        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            if not self._backend.spec_wait_rows(r1):
                raise RuntimeError("the speculative pass was aborted")
            self._d_x[r0:r1].set(host[r0:r1])

        if n == 0 and not self._backend.spec_wait_rows(0):
            raise RuntimeError("the speculative pass was aborted")

    def dot(self):

        return self._dot

    def input_done(self):

        self._input_ready.wait()

        if self._error is not None:
            raise self._error

    def wait(self, accept):

        started = time.perf_counter()

        if self._thread is not None:
            self._thread.join()
            self._thread = None

        self._wait_seconds += time.perf_counter() - started

        if accept:
            self._accepted += 1
        else:
            self._discarded += 1

        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def close(self, timeout=None):

        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return False
            self._thread = None

        return True

    def stats(self):

        return {
            "overlapMatvecs": self._accepted,
            "overlapDiscarded": self._discarded,
            "overlapWaitSeconds": self._wait_seconds,
            "overlapThreadSeconds": self._thread_seconds,
        }


def _abort_on_stuck_close(close, comm):

    def _guarded():

        timeout = float(config.read("FQ_PRIMME_CLOSE_TIMEOUT_S"))
        if close(timeout=timeout):
            return
        import sys  # noqa: PLC0415

        sys.stderr.write(
            f"PRIMME overlapped matvec did not finish on rank {comm.Get_rank()} "
            f"within {timeout:g} s after the solver stopped (a peer likely left a "
            "collective matvec). Aborting the MPI job to prevent other ranks from "
            "waiting indefinitely in collective operations.\n"
        )
        sys.stderr.flush()
        comm.Abort(1)

    return _guarded


class _GuardedOverlap:
    def __init__(self, inner, comm):

        self.start = _abort_on_rank_error(inner.start, comm, "overlapped matvec")
        self.input_done = _abort_on_rank_error(
            inner.input_done, comm, "overlapped matvec"
        )
        self.wait = _abort_on_rank_error(inner.wait, comm, "overlapped matvec")
        self.close = (
            _abort_on_stuck_close(inner.close, comm)
            if comm.Get_size() > 1
            else inner.close
        )
        self.stats = inner.stats
        self.dot = inner.dot


def _make_host_direct_matvec(H, n_local: int, allow_mpi: bool = True):

    return _HostDirectMatvec(H, n_local, allow_mpi=allow_mpi)


def _clamped_jacobi_kernel():

    import cupy  # noqa: PLC0415

    return cupy.ElementwiseKernel(
        "float64 x, float64 d, float64 s",
        "float64 y",
        "double t = d - s; double a = fabs(t);"
        " a = (a != a || a > 1e-10) ? a : 1e-10; y = x / copysign(a, t);",
        "fq_clamped_jacobi",
    )


def _make_host_gpu_precond(precond_diag_local, n_local: int, tile_rows: int):

    import cupy  # noqa: PLC0415

    n = int(n_local)
    T = max(1, min(int(tile_rows), n if n > 0 else 1))
    factored = precond_diag_local if _is_factored(precond_diag_local) else None
    on_device = factored is not None or _is_device_array(precond_diag_local)

    if on_device:
        diag_host = None
        d_diag = precond_diag_local
    else:
        d_diag = None
        diag_host = np.ascontiguousarray(
            np.asarray(precond_diag_local, dtype=np.float64)
        )

    fused = _clamped_jacobi_kernel()

    def _coherent(ptr, count):

        mem = cupy.cuda.UnownedMemory(int(ptr), int(count) * 8, owner=None)
        return cupy.ndarray(
            (int(count),),
            dtype=cupy.float64,
            memptr=cupy.cuda.MemoryPointer(mem, 0),
        )

    def _block_precond(x_ptr, ldx, y_ptr, ldy, block_size, shifts):

        diag_ptr = 0 if on_device else int(diag_host.ctypes.data)

        for j in range(block_size):
            xj = int(x_ptr) + 8 * int(ldx) * j
            yj = int(y_ptr) + 8 * int(ldy) * j
            s = float(shifts[j])

            for off in range(0, n, T):
                m = min(T, n - off)
                d_x = _coherent(xj + 8 * off, m)
                d_y = _coherent(yj + 8 * off, m)

                if factored is not None:
                    factored.apply_shifted_inverse(d_x, d_y, s, offset=off)
                    continue

                if on_device:
                    d_d = d_diag[off : off + m]
                else:
                    d_d = _coherent(diag_ptr + 8 * off, m)

                fused(d_x, d_d, s, d_y)

        cupy.cuda.runtime.deviceSynchronize()

    return _block_precond


def _make_gpu_precond(precond_diag_local, n_local: int):

    import cupy  # noqa: PLC0415

    _wrap = _device_vector_wrapper(n_local)
    factored = precond_diag_local if _is_factored(precond_diag_local) else None
    if factored is not None:
        d_diag = None
    elif _is_device_array(precond_diag_local):
        d_diag = precond_diag_local
    else:
        d_diag = cupy.asarray(np.asarray(precond_diag_local, dtype=np.float64))
    fused = _clamped_jacobi_kernel()

    def _block_precond(x_ptr, ldx, y_ptr, ldy, block_size, shifts):

        for j in range(block_size):
            d_x = _wrap(int(x_ptr) + 8 * int(ldx) * j)
            d_y = _wrap(int(y_ptr) + 8 * int(ldy) * j)
            if factored is not None:
                factored.apply_shifted_inverse(d_x, d_y, float(shifts[j]))
            else:
                fused(d_x, d_diag, float(shifts[j]), d_y)
        cupy.cuda.runtime.deviceSynchronize()

    return _block_precond
