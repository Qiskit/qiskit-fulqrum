/**
 * This code is a part of Fulqrum.
 *
 * (C) Copyright IBM 2026.
 *
 * This code is licensed under the Apache License, Version 2.0. You may
 * obtain a copy of this license in the LICENSE.txt file in the root directory
 * of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
 *
 * Any modifications or derivative works of this code must retain this
 * copyright notice, and modified files need to carry a notice indicating
 * that they have been altered from the originals.
 */

#include "larnv.hpp"
#include <cuda_runtime.h>

using namespace fq_larnv;

namespace
{

// Grid-stride generator matching LAPACK dlarnv(IDIST=2) on [-1, 1).
// Thread `index` starts at `seed * multiplier^(index + 1)` and steps by `jump = multiplier^stride`.
__global__ void uniform_vector(double* output, uint64_t count, uint64_t seed, uint64_t jump)
{
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t state = advance(seed, index + 1);

    for(; index < count; index += gridDim.x * blockDim.x)
    {
        output[index] = static_cast<double>(state) * 0x1p-47 - 1.0;
        state = (state * jump) & mask;
    }
}

} // namespace

extern "C" int fq_cuda_larnv(int64_t* digits, int64_t count, double* output, cudaStream_t stream)
{
    const uint64_t seed = unpack(digits);

    if(count <= 0 || !seed)
    {
        return 0;
    }

    constexpr int threads = 256;
    const int blocks = count >= 1024 * threads ? 1024 : (count + threads - 1) / threads;
    uniform_vector<<<blocks, threads, 0, stream>>>(
        output, count, seed, advance(1, blocks * threads));

    if(cudaGetLastError() != cudaSuccess)
    {
        return -1;
    }

    pack(digits, advance(seed, count));
    return 1;
}
