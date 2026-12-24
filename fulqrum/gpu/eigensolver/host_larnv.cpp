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

#include <omp.h>

// Fill `output[0..count)` with uniform doubles on [-1, 1) matching LAPACK dlarnv(IDIST=2).
// Results are OpenMP thread-count independent.
extern "C" int fq_host_larnv(int64_t* digits, int64_t count, double* output)
{
    using namespace fq_larnv;
    const uint64_t seed = unpack(digits);

    if(count <= 0 || !seed)
    {
        return 0;
    }

#pragma omp parallel if(count >= 262144)
    {
        const int64_t threads = omp_get_num_threads();
        const int64_t rank = omp_get_thread_num();
        const int64_t width = count / threads;
        const int64_t extra = count % threads;
        const int64_t begin = rank * width + (rank < extra ? rank : extra);
        const int64_t end = begin + width + (rank < extra);
        uint64_t state = advance(seed, begin);

        for(int64_t index = begin; index < end; ++index)
        {
            state = (state * multiplier) & mask;
            output[index] = static_cast<double>(state) * 0x1p-47 - 1.0;
        }
    }

    pack(digits, advance(seed, count));
    return 1;
}
