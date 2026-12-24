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

import functools
import logging
import time

import numpy as np

from ..distributed.local_comm import mpi_namespace
from ..distributed.rank_agreement import raise_on_every_rank, run_on_every_rank
from .clique_class import CliqueClass

logger = logging.getLogger(__name__)
__all__ = ["compute_lines_rdm1", "compute_lines_rdm2"]

DEVICE_RESERVE_BYTES = 512 << 20

MAX_ORBITALS = 128
LARGE_NAMES = ("canonical_alpha", "canonical_beta", "mixed")
SINGLE_CLASSES = (CliqueClass.ALPHA_SINGLE, CliqueClass.BETA_SINGLE)
SAME_SPIN_CLASSES = (
    CliqueClass.ALPHA_SINGLE,
    CliqueClass.ALPHA_DOUBLE,
    CliqueClass.BETA_SINGLE,
    CliqueClass.BETA_DOUBLE,
)
ARRAY_NAMES = (
    "gamma_alpha",
    "gamma_beta",
    "same_alpha",
    "same_beta",
    "other_alpha",
    "other_beta",
    "canonical_alpha",
    "canonical_beta",
    "mixed",
    "pairs_alpha",
    "pairs_beta",
    "pairs_mixed",
)


def _array_shapes(m):

    m = int(m)
    return {
        "gamma_alpha": m * m,
        "gamma_beta": m * m,
        "same_alpha": m**3,
        "same_beta": m**3,
        "other_alpha": m**3,
        "other_beta": m**3,
        "canonical_alpha": m**4,
        "canonical_beta": m**4,
        "mixed": m**4,
        "pairs_alpha": m * m,
        "pairs_beta": m * m,
        "pairs_mixed": m * m,
    }


def _check_memory(cupy, comm, need):

    free = int(cupy.cuda.runtime.memGetInfo()[0]) + int(
        cupy.get_default_memory_pool().free_bytes()
    )
    error = None
    if need > free - DEVICE_RESERVE_BYTES:
        error = (
            f"needs {need / 2**30:.2f} GiB of GPU memory, {max(0, free - DEVICE_RESERVE_BYTES) / 2**30:.2f} GiB "
            "is free"
        )
    raise_on_every_rank(comm, error, MemoryError, "full-string RDM memory check")


def _add_mirror(raw, m):

    for name in ("gamma_alpha", "gamma_beta"):
        g = raw[name].reshape(m, m)
        raw[name] = (g + g.T).reshape(-1)
    for name in ("same_alpha", "same_beta", "other_alpha", "other_beta"):
        d = raw[name].reshape(m, m, m)
        raw[name] = (d + d.transpose(1, 0, 2)).reshape(-1)
    for name in ("canonical_alpha", "canonical_beta", "mixed"):
        if name not in raw:
            continue
        c = raw[name].reshape(m, m, m, m)
        raw[name] = (c + c.transpose(1, 0, 3, 2)).reshape(-1)


class _Sums(dict):
    """The host sums of an RDM; a large array is fetched from its source on first
    access.

    ``fetchers`` maps the name of each large array to a function that returns its
    mirrored host copy and frees its source. The result of ``pop`` and of the first read
    is the same array.

    ``_expand`` reads all three large arrays; ``compute_lines_rdm1`` reads none.
    Dropping the object, also after an exception, drops the fetchers and the unread
    device arrays.
    """

    def __init__(self, small, fetchers):
        super().__init__(small)
        self._fetchers = dict(fetchers)

    def __missing__(self, name):
        value = self._fetchers.pop(name)()
        self[name] = value

        return value

    def pop(self, name, *default):
        if name in self._fetchers:
            return self._fetchers.pop(name)()

        return super().pop(name, *default)


def _mirrored_copy(cupy, array, m):
    """Return ``c + c.transpose(1, 0, 3, 2)`` of the device array ``c`` as a host array,
    one ``m**3`` block at a time.

    Block ``a`` is ``c[a] + c[:, a].transpose(0, 2, 1)``; ``c`` is only read, so no
    block reads a changed value.
    """
    cube = array.reshape(m, m, m, m)
    host = np.empty((m, m, m, m))
    for a in range(m):
        host[a] = cupy.asnumpy(cube[a] + cube[:, a].transpose(0, 2, 1))

    return host.reshape(-1)


def _device_fetcher(cupy, stream, array, m):
    """Return a function that mirrors ``array`` on ``stream``, copies it to the host and
    frees it."""
    holder = [array]

    def fetch():
        device = holder.pop()
        with stream:
            host = _mirrored_copy(cupy, device, m)
        stream.synchronize()
        del device

        return host

    return fetch


def _same_spin(raw, sector, m, free=False):
    """Return the one-particle matrix and the same-spin two-particle block of ``sector``, from the raw sums.

    With ``free`` the raw canonical array of the sector is dropped as soon as the block is built.
    """
    eye = np.arange(m)
    a, b, k = np.meshgrid(eye, eye, eye, indexing="ij")
    u, v = np.meshgrid(eye, eye, indexing="ij")
    off = u != v
    pairs = raw["pairs_" + sector].reshape(m, m)
    gamma = raw["gamma_" + sector].reshape(m, m).copy()
    gamma[eye, eye] += pairs[eye, eye]
    c = raw["canonical_" + sector].reshape(m, m, m, m)
    block = c.copy()
    block -= c.transpose(0, 3, 2, 1)
    block -= c.transpose(2, 1, 0, 3)
    block += c.transpose(2, 3, 0, 1)
    del c
    if free:
        del raw["canonical_" + sector]
    d = raw["same_" + sector].reshape(m, m, m)
    np.add.at(block, (a, b, k, k), d)
    np.add.at(block, (a, k, k, b), -d)
    np.add.at(block, (k, b, a, k), -d)
    np.add.at(block, (k, k, a, b), d)
    np.add.at(block, (u[off], u[off], v[off], v[off]), pairs[off])
    np.add.at(block, (u[off], v[off], v[off], u[off]), -pairs[off])
    return gamma, block


def _expand(raw, m):

    eye = np.arange(m)
    a, b, k = np.meshgrid(eye, eye, eye, indexing="ij")
    u, v = np.meshgrid(eye, eye, indexing="ij")
    gammas, blocks = [], []
    for sector in ("alpha", "beta"):
        gamma, block = _same_spin(raw, sector, m, free=True)
        gammas.append(gamma)
        blocks.append(block)
    mixed = raw.pop("mixed").reshape(m, m, m, m)
    np.add.at(mixed, (a, b, k, k), raw["other_alpha"].reshape(m, m, m))
    np.add.at(mixed, (k, k, a, b), raw["other_beta"].reshape(m, m, m))
    np.add.at(mixed, (u, u, v, v), raw["pairs_mixed"].reshape(m, m))
    return (gammas[0], gammas[1]), (blocks[0], mixed, blocks[1])


def _launcher(ham, arrays, stream, key_words, classes):
    """Return ``launch(views, keys, x, num_rows)``, which runs the RDM kernel on the cliques of the given classes."""
    from . import kernel_launch  # noqa: PLC0415

    pointers = {name: int(array.data.ptr) for name, array in arrays.items()}

    def launch(views, keys, x, num_rows):
        for cls, view in views:
            if cls not in classes:
                continue
            for bucket in range(len(view.bucket_start) - 1):
                first = view.bucket_start[bucket]
                count = view.bucket_start[bucket + 1] - first
                if count > 0:
                    kernel_launch.launch_rdm_cliques(
                        keys.data.ptr,
                        0,
                        num_rows,
                        ham.num_orbitals,
                        view.members,
                        view.offsets,
                        first,
                        count,
                        cls,
                        (0, num_rows, 0, num_rows),
                        x.data.ptr,
                        pointers,
                        stream.ptr,
                        bucket,
                        2,
                        key_words,
                    )

    return launch


def _host_available_bytes():
    """Return the host memory this job can still use, in bytes: ``MemAvailable`` less any cgroup limit."""
    from ..common.host_memory import host_available_bytes  # noqa: PLC0415

    available = host_available_bytes()

    return 1 << 62 if available is None else available


def host_peak_bytes(m, rank):
    """Return an upper bound of the host bytes of one rank at the RDM peak: three large
    arrays and the index grids."""
    m = int(m)
    if rank == 1:
        return 8 * (8 * m * m + 4 * m**3)

    return 8 * (3 * m**4 + 14 * m**3)


def _ranks_on_node(ham):
    """Return how many ranks share this rank's node; the node communicator is split once and freed at once."""
    from ..distributed import _collective  # noqa: PLC0415

    cached = getattr(ham, "_rdm_ranks_on_node", None)
    if cached is None:
        node = _collective.backend_for(ham._comm)[0].comm_split_type_node(ham._comm)
        cached = int(node.Get_size())
        if hasattr(node, "Free"):
            node.Free()
        ham._rdm_ranks_on_node = cached

    return cached


def _check_host_memory(ham, need):
    """Raise on every rank if the host memory of a node cannot hold the ranks that run on it."""
    ranks = _ranks_on_node(ham)
    available = _host_available_bytes()
    error = None
    if need * ranks > available:
        error = (
            f"needs {need * ranks / 2**30:.2f} GiB of host memory on this node ({need / 2**30:.2f} GiB for each of "
            f"{ranks} ranks), {available / 2**30:.2f} GiB is available"
        )
    raise_on_every_rank(ham._comm, error, MemoryError, "full-string RDM host memory check")


def _run_kernels(
    ham, rank, opposite, stream, key_words, arrays, state, own_keys, x_ext
):
    """Run the RDM kernels of every class and the pair occupation into ``arrays``."""
    from . import kernel_launch  # noqa: PLC0415

    layout = ham._layout
    m = int(ham.num_orbitals)
    classes = SINGLE_CLASSES if rank == 1 else SAME_SPIN_CLASSES
    same_spin = _launcher(ham, arrays, stream, key_words, classes)

    def visit_same_spin(finder, keys, x_layout, rows):
        same_spin(finder.clique_views(stream), keys, x_layout, rows)

    layout.rdm_visits(state, visit_same_spin, stream)
    if opposite:
        mixed = (CliqueClass.MIXED,)
        mixed_launch = _launcher(ham, arrays, stream, key_words, mixed)
        layout.mixed.rdm_visits(
            x_ext, own_keys, layout.arrays_alpha_line[1], mixed_launch, stream
        )
    for sectors, name in enumerate(
        ("pairs_alpha", "pairs_beta", "pairs_mixed")[: 3 if opposite else 2]
    ):
        kernel_launch.launch_pair_occupation(
            own_keys.data.ptr,
            ham.n_local,
            state.data.ptr,
            arrays[name].data.ptr,
            sectors,
            m,
            stream.ptr,
            key_words,
        )
    stream.synchronize()


def _reduce_arrays(comm, backend, mpi, arrays):
    """Sum every array over the ranks on the device; return the small ones as host
    arrays."""
    import cupy  # noqa: PLC0415

    for array in arrays.values():
        if array.size > 1:
            backend.allreduce_device(array, mpi.SUM, comm)

    return {
        name: np.ascontiguousarray(cupy.asnumpy(array))
        for name, array in arrays.items()
        if array.size > 1 and name not in LARGE_NAMES
    }


def _lines_sums(ham, x, rank, opposite=None):
    """Collectively return the mirrored sums over all ranks of the RDM parts, on the host.

    For ``rank=1`` only the one-particle sums are computed; the double-excitation classes are not visited.
    For ``rank=2`` the same-spin and, unless ``opposite`` is False, the opposite-spin parts are; the same-spin
    parts alone need no mixed class.
    """
    import cupy  # noqa: PLC0415

    from ..distributed import _collective  # noqa: PLC0415
    from ..distributed.backends.inproc import REDUCE_CHUNK_ELEMENTS  # noqa: PLC0415
    from .lines import row_keys_device  # noqa: PLC0415

    comm = ham._comm
    m = int(ham.num_orbitals)
    layout = ham._layout
    opposite = rank == 2 if opposite is None else bool(opposite) and rank == 2
    error = None
    if rank not in (1, 2):
        error = f"rank must be 1 or 2, got {rank!r}"
    elif m > MAX_ORBITALS:
        error = f"the RDM supports at most {MAX_ORBITALS} orbitals per sector, got {m}"
    elif tuple(x.shape) != (ham.n_local,):
        error = f"x must have shape ({ham.n_local},); got {tuple(x.shape)}"
    elif "alpha" not in layout.classes or "beta" not in layout.classes:
        error = f"the RDMs need the alpha and the beta classes, got {layout.classes!r}"
    elif opposite and layout.mixed is None:
        error = "the rank-2 RDM needs the mixed class"
    raise_on_every_rank(comm, error, ValueError, "full-string RDM")
    mpi = mpi_namespace(comm)
    stream = ham._stream
    key_words = int(layout._strings[0].shape[1])
    shapes = {name: _array_shapes(m)[name] for name in ARRAY_NAMES[:8]}
    shapes["pairs_alpha"] = shapes["pairs_beta"] = m * m
    shapes["mixed"] = m**4 if opposite else 1
    if opposite:
        shapes["pairs_mixed"] = m * m
    if rank == 1:
        shapes["canonical_alpha"] = shapes["canonical_beta"] = 1
    keys_bytes = 8 * 2 * key_words * (layout.num_alpha_line + max(layout._block_rows, default=0)) + 16 * max(
        [layout.num_alpha_line, *layout._block_rows]
    )
    reduce_bytes = 8 * REDUCE_CHUNK_ELEMENTS if comm.Get_size() > 1 else 0
    extra = layout.mixed.rdm_extra_rows() if opposite else 0
    own_bytes = 8 * (ham.n_local + extra) * (2 * key_words + (1 if opposite else 0)) + 16 * ham.n_local
    visit_bytes = max(keys_bytes, layout.mixed.rdm_buffer_bytes() if opposite else 0)
    _check_host_memory(ham, host_peak_bytes(m, rank))
    _check_memory(
        cupy, comm, 8 * (sum(shapes.values()) + ham.n_local) + own_bytes + visit_bytes + reduce_bytes
    )
    caller = cupy.cuda.get_current_stream()
    stream.wait_event(caller.record())

    def allocate():

        with stream:
            state = cupy.ascontiguousarray(cupy.asarray(x, dtype=cupy.float64))
            arrays = {name: cupy.zeros(size, cupy.float64) for name, size in shapes.items()}
            own_keys = row_keys_device(layout._strings, layout._rows, extra)
            x_ext = None
            if opposite:
                x_ext = cupy.zeros(ham.n_local + extra, cupy.float64)
                x_ext[: ham.n_local] = state
        stream.synchronize()
        return state, arrays, own_keys, x_ext

    state, arrays, own_keys, x_ext = run_on_every_rank(comm, "full-string RDM buffers", allocate)

    seconds = {"decode": 0.0}
    ham.rdm_seconds = seconds

    started = time.perf_counter()
    run_on_every_rank(
        comm,
        "full-string RDM kernels",
        functools.partial(
            _run_kernels,
            ham,
            rank,
            opposite,
            stream,
            key_words,
            arrays,
            state,
            own_keys,
            x_ext,
        ),
        abort_on_error=True,
    )
    seconds["kernels"] = time.perf_counter() - started
    seconds["decode"] = float(getattr(layout.mixed, "rdm_decode_seconds", 0.0)) if opposite else 0.0
    del x_ext, own_keys
    backend = _collective.backend_for(comm)[0]
    started = time.perf_counter()
    small = run_on_every_rank(
        comm,
        "full-string RDM reduction",
        functools.partial(_reduce_arrays, comm, backend, mpi, arrays),
        abort_on_error=True,
    )
    seconds["reduce"] = time.perf_counter() - started
    large = {
        name: arrays.pop(name)
        for name in LARGE_NAMES
        if name in arrays and arrays[name].size > 1
    }
    del arrays, state
    started = time.perf_counter()
    _add_mirror(small, m)
    fetchers = {
        name: _device_fetcher(cupy, stream, array, m) for name, array in large.items()
    }
    del large
    seconds["mirror"] = time.perf_counter() - started

    return _Sums(small, fetchers)


def compute_lines_rdm1(ham, x, *, spin_summed=False):
    """Compute the one-particle RDMs of the line layouts; every rank returns the full ``(gamma_a, gamma_b)``.

    No normalization is applied; the conventions follow PySCF ``make_rdm12s(reorder=True)``. The pair-occupation diagonal and the
    single excitations give the result; no double excitation is visited.
    """
    raw = _lines_sums(ham, x, 1)
    m = int(ham.num_orbitals)
    eye = np.arange(m)
    gammas = []
    for sector in ("alpha", "beta"):
        gamma = raw["gamma_" + sector].reshape(m, m).copy()
        gamma[eye, eye] += raw["pairs_" + sector].reshape(m, m)[eye, eye]
        gammas.append(gamma)

    return (gammas[0] + gammas[1]) if spin_summed else (gammas[0], gammas[1])


def compute_lines_rdm2(ham, x, *, spin_summed=False):
    """Compute the two-particle RDMs of the line layouts; every rank returns the full result.

    Returns ``((gamma_a, gamma_b), (G_aa, G_ab, G_bb))``, or the spin-summed ``(gamma, G)``, in the conventions of
    PySCF ``make_rdm12s(reorder=True)``, with no normalization.
    """
    raw = _lines_sums(ham, x, 2)
    started = time.perf_counter()
    (gamma_a, gamma_b), (g_aa, g_ab, g_bb) = _expand(raw, int(ham.num_orbitals))
    ham.rdm_seconds["expand"] = time.perf_counter() - started
    if spin_summed:
        return gamma_a + gamma_b, g_aa + g_bb + g_ab + g_ab.transpose(2, 3, 0, 1)

    return (gamma_a, gamma_b), (g_aa, g_ab, g_bb)
