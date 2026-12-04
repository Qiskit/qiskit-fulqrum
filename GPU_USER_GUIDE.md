# Fulqrum GPU: good practices

This is not a typical user guide. It is a short list of good practices for
Fulqrum's GPU features: when each one helps, and when it can hurt. For the
installation, see [GPU_INSTALL.md](GPU_INSTALL.md).

Set each variable the same way on every MPI rank. Below, a *local vector* is one
float64 vector per rank (`8 * n_local` bytes), and the PRIMME basis is two arrays
of `ncv` local vectors each.

## Page-locked basis on the host leg (`FQ_PRIMME_PINNED_BASIS`)

On the host leg (`gpu_eigsh=0`) the basis is in host memory, and every matvec
moves vectors between it and the GPU. Setting the variable to `1` puts the basis
in page-locked memory, which makes these transfers faster. The default is off.

- **Gain:** eigensolver iterations can be faster.
- **Risk:** the kernel cannot reclaim page-locked memory. If the basis is larger
  than the node's free memory, the node can hang.
- **Use it** only if the basis, about `ranks_per_node * 2 * ncv` local vectors
  per node, is well below the free memory of every node.

## Pooled GPU and host memory (`FQ_PRIMME_POOLED_BASIS`)

On the GPU leg (`gpu_eigsh=1`) the basis normally has to fit in GPU memory.
Setting the variable to `1` puts the part that does not fit in host memory, near
the GPU, where the GPU reads it directly. You can then solve larger problems on
the same nodes, at some cost in speed (still very fast).

- **Needs** an NVLink-C2C GPU (GH200, GB200), `ncv`, and a supported method such
  as the default `PRIMME_GD_Olsen_plusK` (others stop with the list). Tested on
  GB200 in the default memory mode only.
- **Speed:** rounds get slower as more of the basis is in host memory. Bind each
  rank to the CPUs next to its GPU (`nvidia-smi topo -m`).
- **GPU share:** `FQ_PRIMME_HBM_RESERVE_GB` (default 4) is the GPU memory left for
  the rest of the solve; a smaller value moves more of the basis to the GPU.
- **Host memory:** each rank needs about `2 * ncv + k` local vectors, minus its
  GPU share, on its GPU's NUMA node.
- **Tight memory:** before the solve, rank 0 warns if a NUMA node looks short.
  - If the kernel can free enough (for example, file cache), the setup takes
    minutes longer.
  - If it cannot (for example, memory held by other jobs), the job ends within
    minutes, out of memory or with a node failure. It does not hang.
  - To avoid it, use more nodes, a smaller `ncv`, or a smaller reserve.

On systems with NVLink-C2C, prefer, for speed:
1. Everything on the GPU (gpu_eigsh=1) when the basis fits in GPU memory. Fastest.
2. The pooled basis (gpu_eigsh=1, FQ_PRIMME_POOLED_BASIS=1) when it does not fit: part of the basis on the GPU, the rest in host memory, which the GPU reads directly. Slower as more of it is on the host, but still fast.
3. The host leg (gpu_eigsh=0): the basis in host memory and PRIMME's vector work on the CPU; matvecs still run on the GPU.