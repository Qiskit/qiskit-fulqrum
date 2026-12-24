"""Run by test_full_strs_lines_gpu under mpirun: rank 1 fails inside the chunk exchange of the line layouts."""

import numpy as np
from mpi4py import MPI

from fulqrum.gpu.full_strs import FullStrsGPUHamiltonian, mixed_chunks
from fulqrum.test.full_strs_cases import make_case

comm = MPI.COMM_WORLD
op, keys = make_case("half_filled")
keys = np.array_split(keys[np.random.default_rng(2).permutation(len(keys))], comm.Get_size())[comm.Get_rank()]
original = mixed_chunks.build_chunk_bitmaps


def failing(*args, **kwargs):
    if comm.Get_rank() == 1:
        raise MemoryError("injected failure on rank 1")

    return original(*args, **kwargs)


mixed_chunks.build_chunk_bitmaps = failing
FullStrsGPUHamiltonian(op, keys, comm=comm, engine="general", _options={"lines_chunk_bytes": 4096})
print(f"rank {comm.Get_rank()}: the build returned without an error")
