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
#include <cstdint>
#include <cuda_runtime.h>

#include "elements.cuh"
#include "launch.hpp"

namespace
{

constexpr int kDiagonalThreads = 256;
constexpr std::int64_t kMaxDiagonalBlocks = 65535;

__global__ void __launch_bounds__(kDiagonalThreads) diagonal_kernel(const FsVectors vectors)
{
    const std::int64_t stride = std::int64_t(gridDim.x) * blockDim.x;
    for(std::int64_t row = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        row < vectors.num_rows;
        row += stride)
    {
        vectors.y[row] = vectors.diagonal[row] * vectors.x[row];
    }
}

constexpr int kMaxOrbitals = 128;

// Counts the orbitals of a string and lists them, from the words of one spin.
__device__ __forceinline__ int list_string(const std::uint64_t* words, const int num_words, int* orbitals)
{
    int count = 0;
    for(int w = 0; w < num_words; w++)
    {
        for(std::uint64_t bits = words[w]; bits != 0; bits &= bits - 1)
        {
            orbitals[count++] = w * 64 + __ffsll(static_cast<long long>(bits)) - 1;
        }
    }
    return count;
}

// Returns the energy of the occupied orbitals of one spin: single energies and the pairs inside the spin.
// The qubit of orbital o is spin * num_orbitals + o.
__device__ __forceinline__ double string_energy(const int* orbitals,
                                                const int count,
                                                const int shift,
                                                const int size,
                                                const double* single,
                                                const double* pair)
{
    double energy = 0.0;
    for(int k = 0; k < count; k++)
    {
        const int p = shift + orbitals[k];
        const double* row = pair + std::int64_t(p) * size + shift;
        energy += single[p];
        for(int l = 0; l < k; l++)
        {
            energy += row[orbitals[l]];
        }
    }
    return energy;
}

__global__ void __launch_bounds__(kDiagonalThreads) string_energies_kernel(const std::uint64_t* strings,
                                                                           const std::int64_t num_strings,
                                                                           const int num_words,
                                                                           const int shift,
                                                                           const int size,
                                                                           const double* single,
                                                                           const double* pair,
                                                                           const double constant,
                                                                           double* out)
{
    const std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(index >= num_strings)
    {
        return;
    }
    int orbitals[kMaxOrbitals];
    const int count = list_string(strings + index * num_words, num_words, orbitals);
    out[index] = constant + string_energy(orbitals, count, shift, size, single, pair);
}

// One block for each alpha line: the pair energies of the alpha string with every beta orbital go to shared
// memory, then each thread takes the bitmap words of the line.
__global__ void __launch_bounds__(kDiagonalThreads) diagonal_lines_kernel(const FsDiagonalLines lines)
{
    __shared__ double field[kMaxOrbitals];
    const int n = lines.num_orbitals;
    const int size = 2 * n;
    for(std::int64_t line = blockIdx.x; line < lines.num_lines; line += gridDim.x)
    {
        __syncthreads();
        int occupied[kMaxOrbitals];
        const int count = list_string(lines.alpha_strings + line * lines.string_words, lines.string_words, occupied);
        for(int o = threadIdx.x; o < n; o += blockDim.x)
        {
            const double* row = lines.pair + std::int64_t(n + o) * size;
            double sum = 0.0;
            for(int k = 0; k < count; k++)
            {
                sum += row[occupied[k]];
            }
            field[o] = sum;
        }
        __syncthreads();

        const std::uint64_t* begin = lines.alpha_lines[line];
        const int length = static_cast<int>(lines.alpha_lines[line + 1] - begin);
        const int num_words = length - (length + fq::full_strs::device::kSpanParts - 1) /
                                           fq::full_strs::device::kSpanParts;
        const double alpha_energy = lines.alpha_energy[line];
        for(int word_index = threadIdx.x; word_index < num_words; word_index += blockDim.x)
        {
            const std::int64_t base = std::int64_t(word_index) * 64;
            const std::uint64_t bits = fq::full_strs::device::alpha_word(begin, word_index);
            const std::uint32_t row_before = fq::full_strs::device::alpha_row_before(begin, word_index);
            for(std::uint64_t rest = bits; rest != 0; rest &= rest - 1)
            {
                const int bit = __ffsll(static_cast<long long>(rest)) - 1;
                const std::int64_t row = row_before + __popcll(bits & ((1ull << bit) - 1ull));
                const std::int64_t beta = base + bit;
                double energy = alpha_energy + lines.beta_energy[beta];
                const std::uint64_t* words = lines.beta_strings + beta * lines.string_words;
                for(int w = 0; w < lines.string_words; w++)
                {
                    for(std::uint64_t held = words[w]; held != 0; held &= held - 1)
                    {
                        energy += field[w * 64 + __ffsll(static_cast<long long>(held)) - 1];
                    }
                }
                lines.y[row] = energy * lines.x[row];
            }
        }
    }
}

} // namespace

extern "C"
{

    int fs_launch_diagonal(const FsVectors* vectors, void* stream)
    {
        if(vectors->num_rows <= 0)
        {
            return int(cudaSuccess);
        }
        const std::int64_t blocks = (vectors->num_rows + kDiagonalThreads - 1) / kDiagonalThreads;
        const unsigned int grid =
            static_cast<unsigned int>(blocks < kMaxDiagonalBlocks ? blocks : kMaxDiagonalBlocks);
        diagonal_kernel<<<grid, kDiagonalThreads, 0, static_cast<cudaStream_t>(stream)>>>(*vectors);
        return int(cudaGetLastError());
    }

    int fs_launch_string_energies(const std::uint64_t* strings,
                                  std::int64_t num_strings,
                                  int num_words,
                                  int shift,
                                  int num_orbitals,
                                  const double* single,
                                  const double* pair,
                                  double constant,
                                  double* out,
                                  void* stream)
    {
        if(num_strings <= 0)
        {
            return int(cudaSuccess);
        }
        const std::int64_t blocks = (num_strings + kDiagonalThreads - 1) / kDiagonalThreads;
        string_energies_kernel<<<static_cast<unsigned int>(blocks),
                                 kDiagonalThreads,
                                 0,
                                 static_cast<cudaStream_t>(stream)>>>(
            strings, num_strings, num_words, shift, 2 * num_orbitals, single, pair, constant, out);
        return int(cudaGetLastError());
    }

    int fs_launch_diagonal_lines(const FsDiagonalLines* lines, void* stream)
    {
        if(lines->num_lines <= 0)
        {
            return int(cudaSuccess);
        }
        const std::int64_t blocks = lines->num_lines < kMaxDiagonalBlocks ? lines->num_lines : kMaxDiagonalBlocks;
        diagonal_lines_kernel<<<static_cast<unsigned int>(blocks), kDiagonalThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            *lines);
        return int(cudaGetLastError());
    }
}
