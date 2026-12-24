"""Run by test_full_strs_lines_gpu under mpirun: rank 1 fails inside a step that every rank runs on a host communicator."""

from mpi4py import MPI

from fulqrum.gpu.distributed.rank_agreement import run_on_every_rank

comm = MPI.COMM_WORLD


def step():
    if comm.Get_rank() == 1:
        raise MemoryError("injected failure on rank 1")

    comm.Barrier()


run_on_every_rank(comm, "probe step", step, abort_on_error=True)
print(f"rank {comm.Get_rank()}: the step returned without an error")
