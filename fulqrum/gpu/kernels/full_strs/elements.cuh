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

#include "../../full_strs/src/clique_class.hpp"
#include "params.hpp"

namespace fq::full_strs::device
{

// The kernel files reach this namespace by a using-directive or the alias `dev`, which do not see the
// enclosing `fq::full_strs`; these declarations bring the class ids of the host header into it.
using fq::full_strs::kAlphaDouble;
using fq::full_strs::kAlphaSingle;
using fq::full_strs::kBetaDouble;
using fq::full_strs::kBetaSingle;
using fq::full_strs::kMixed;

// An alpha line holds its bit words in spans of up to 64 bytes: the row of the first determinant of the span
// in the low half of a 64-bit value, then up to seven words of bits. Only the last span can be shorter.
constexpr int kSpanWords = 7;
constexpr int kSpanParts = 8;

// Returns bit word number `word` of an alpha line.
__device__ __forceinline__ std::uint64_t alpha_word(const std::uint64_t* line, const int word)
{
    const int span = word / kSpanWords;
    return line[span * kSpanParts + 1 + (word - span * kSpanWords)];
}

// Returns the number of determinants of an alpha line before bit word number `word`, plus the row of the line start.
__device__ __forceinline__ std::uint32_t alpha_row_before(const std::uint64_t* line, const int word)
{
    const int span = word / kSpanWords;
    const int slot = word - span * kSpanWords;
    const std::uint64_t* parts = line + span * kSpanParts;
    std::uint32_t row = static_cast<std::uint32_t>(parts[0]);
#pragma unroll
    for(int k = 0; k < kSpanWords - 1; k++)
    {
        if(k < slot)
        {
            row += static_cast<std::uint32_t>(__popcll(parts[1 + k]));
        }
    }

    return row;
}

template <int W>
__device__ __forceinline__ bool has_orbital(const std::uint64_t* words, const int orbital)
{
    return ((words[orbital >> 6] >> (orbital & 63)) & 1ull) != 0;
}

// The same rank in 32 bits; q is below 128, so q * (q - 1) fits.
__device__ __forceinline__ int pair_rank32(const int p, const int q)
{
    return ((q * (q - 1)) >> 1) + p;
}

template <int W>
__device__ __forceinline__ bool
between_parity(const std::uint64_t* words, const int lo, const int hi)
{
    unsigned int count = 0;
#pragma unroll
    for(int word = 0; word < W; word++)
    {
        const int first = word * 64;
        const int begin = lo + 1 > first ? lo + 1 : first;
        const int end = hi < first + 64 ? hi : first + 64;
        if(begin < end)
        {
            const int width = end - begin;
            const std::uint64_t mask = (width == 64 ? ~0ull : ((1ull << width) - 1ull))
                                       << (begin - first);
            count += static_cast<unsigned int>(__popcll(words[word] & mask));
        }
    }
    return (count & 1u) != 0;
}

template <int W>
__device__ __forceinline__ int
flip_orbitals(const std::uint64_t* a, const std::uint64_t* b, int* out, const int max_count)
{
    int count = 0;
#pragma unroll
    for(int word = 0; word < W; word++)
    {
        std::uint64_t bits = a[word] ^ b[word];
        while(bits != 0)
        {
            if(count < max_count)
            {
                out[count] = word * 64 + __ffsll(static_cast<long long>(bits)) - 1;
            }
            count++;
            bits &= bits - 1;
        }
    }
    return count;
}

template <int W>
__device__ __forceinline__ int flip_count(const std::uint64_t* a, const std::uint64_t* b)
{
    int count = 0;
#pragma unroll
    for(int word = 0; word < W; word++)
    {
        count += __popcll(a[word] ^ b[word]);
    }
    return count;
}

template <int W, int CLS>
__device__ __forceinline__ bool pair_counts(const std::uint64_t* out, const std::uint64_t* source)
{
    if constexpr(CLS == kAlphaSingle)
    {
        return flip_count<W>(out, source) != 0;
    }
    else if constexpr(CLS == kAlphaDouble)
    {
        return flip_count<W>(out, source) == 4;
    }
    else if constexpr(CLS == kBetaSingle)
    {
        return flip_count<W>(out + W, source + W) != 0;
    }
    else if constexpr(CLS == kBetaDouble)
    {
        return flip_count<W>(out + W, source + W) == 4;
    }
    else
    {
        return flip_count<W>(out, source) != 0 && flip_count<W>(out + W, source + W) != 0;
    }
}

} // namespace fq::full_strs::device
