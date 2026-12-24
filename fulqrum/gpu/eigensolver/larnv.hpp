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

#pragma once

#include <cstdint>

// 48-bit multiplicative LCG matching LAPACK dlarnv / dlaruv:
//   X_{n+1} = (multiplier * X_n) mod 2^48, with seed packed as four 12-bit digits (digits[3] odd).
namespace fq_larnv
{
constexpr uint64_t mask = (1ULL << 48) - 1;
constexpr uint64_t multiplier = (494ULL << 36) | (322ULL << 24) | (2508ULL << 12) | 2549ULL;

// Compute (state * multiplier^steps) mod 2^48 via binary exponentiation.
// Unsigned 64-bit wraparound preserves congruence modulo 2^48 until the final mask.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline uint64_t advance(uint64_t state, uint64_t steps)
{
    uint64_t factor = multiplier;

    while(steps)
    {
        if(steps & 1)
        {
            state *= factor;
        }

        factor *= factor;
        steps >>= 1;
    }

    return state & mask;
}

// Unpack LAPACK's 4x12-bit ISEED array into a 48-bit integer; returns 0 if invalid.
inline uint64_t unpack(const int64_t* digits)
{
    if(!(digits[3] & 1))
    {
        return 0;
    }

    uint64_t seed = 0;

    for(int digit = 0; digit < 4; ++digit)
    {
        if(digits[digit] < 0 || digits[digit] > 4095)
        {
            return 0;
        }

        seed = (seed << 12) | digits[digit];
    }

    return seed;
}

// Pack a 48-bit LCG state back into LAPACK's 4x12-bit ISEED array.
inline void pack(int64_t* digits, uint64_t seed)
{
    for(int digit = 3; digit >= 0; --digit)
    {
        digits[digit] = seed & 4095;
        seed >>= 12;
    }
}
} // namespace fq_larnv
