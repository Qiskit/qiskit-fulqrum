"""Run under mpirun with FQ_DIST_BACKEND=host_mpi: the line layouts at 2 ranks against the CPU oracle.

Usage: host_mpi_probe.py small [case [blocks]] | hub
"""

import json
import sys

import cupy
import numpy as np
from mpi4py import MPI

from fulqrum.gpu.distributed import _collective
from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian
from fulqrum.test.cpu_oracle import cpu_matvec, relative_difference
from fulqrum.test.full_strs_cases import make_case

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
node = comm.Split_type(MPI.COMM_TYPE_SHARED)
devices = cupy.cuda.runtime.getDeviceCount()
cupy.cuda.Device(node.Get_rank() % devices).use()


def build(op, keys, options):
    parts = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], comm.Get_size())

    return FullStrsGPUHamiltonian(op, parts[rank], comm=comm, engine="general", _options=options)


def gathered_y(ham, x_of):
    keys = np.array(ham.keys)
    y = ham.matvec(x_of(keys))
    both = comm.gather((keys, np.asarray(y), ham.accounting), root=0)

    return both


if sys.argv[1] == "hub":
    import itertools

    op, _ = make_case("half_filled")
    alphas = [sum(1 << k for k in c) for c in itertools.combinations(range(8), 4)]
    keys = np.array([(a, 15) for a in alphas] + [(alphas[0], 23), (alphas[1], 23)], dtype=np.uint64)
    try:
        build(op, keys, None)
        message = None
    except ValueError as error:
        message = str(error)
    print(json.dumps({"rank": rank, "message": message}))
elif sys.argv[1] == "small":
    op, keys = make_case(sys.argv[2] if len(sys.argv) > 2 else "half_filled")
    options = {"lines_chunk_bytes": 4096, "lines_transpose_bytes": 3 * 256, "lines_blocks": int(sys.argv[3]) if len(sys.argv) > 3 else 2}
    ham = build(op, keys, options)
    values = {tuple(row): v for row, v in zip(keys, np.random.default_rng(4).normal(size=len(keys)))}
    both = gathered_y(ham, lambda k: np.array([values[tuple(row)] for row in k]))
    local_x = np.array([values[tuple(row)] for row in np.array(ham.keys)])
    (gamma_a, gamma_b), (g_aa, g_ab, g_bb) = ham.compute_rdms(local_x, rank=2)
    if rank == 0:
        all_keys = np.concatenate([b[0] for b in both])
        y = np.concatenate([b[1] for b in both])
        x = np.array([values[tuple(row)] for row in all_keys])
        difference = relative_difference(y, cpu_matvec(op, all_keys, x))
        from fulqrum.test.second_quantization import reference_opposite_spin_rdm2, reference_same_spin_rdms  # noqa: PLC0415

        orbitals = int(ham.num_orbitals)
        (want_a, want_b), (want_aa, want_bb) = reference_same_spin_rdms(all_keys, x, orbitals)
        want_ab = reference_opposite_spin_rdm2(all_keys, x, orbitals)
        scale = max(np.abs(want_aa).max(), np.abs(want_a).max())
        rdm_difference = max(
            float(np.abs(got - want).max()) / scale
            for got, want in (
                (gamma_a, want_a), (gamma_b, want_b), (g_aa, want_aa), (g_ab, want_ab), (g_bb, want_bb)
            )
        )
        figures = [b[2] for b in both]
        print(
            json.dumps(
                {
                    "difference": difference,
                    "rdm_difference": rdm_difference,
                    "transpose_rounds": [f["transpose_rounds"] for f in figures],
                    "pinned_pool_bytes": [f["pinned_pool_bytes"] for f in figures],
                    "pinned_pool_planned_bytes": [
                        f["pinned_pool_planned_bytes"] for f in figures
                    ],
                    "pinned_pool_bytes_held": [
                        f["pinned_pool_bytes_held"] for f in figures
                    ],
                    "pinned_pool_reference_bytes": [
                        f["pinned_pool_reference_bytes"] for f in figures
                    ],
                    "largest_round_message_bytes": [
                        f["mixed"]["largest_round_message_bytes"] for f in figures
                    ],
                    "buffer_budget_bytes": [f["buffer_budget_bytes"] for f in figures],
                    "global_chunks": [f["mixed"]["global_chunks"] for f in figures],
                    "ipc": _collective.backend_for(comm)[0].ipc_report(),
                    "devices": devices,
                }
            )
        )
