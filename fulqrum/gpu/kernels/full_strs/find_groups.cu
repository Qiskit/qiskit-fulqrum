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
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "elements.cuh"
#include "key_batch.cuh"
#include "launch.hpp"

namespace
{

using namespace fq::full_strs::device;

constexpr int kThreads = 256;

// Counter positions: the group count, the bucket sizes, and the groups placed in each bucket.
constexpr int kBucketSizes = 1;
constexpr int kBucketFill = kBucketSizes + kNumBuckets;
constexpr int kNumCounters = kBucketFill + kNumBuckets;

// The most members that the double classes compare pair by pair.
constexpr int kMaxPairwise = 4;

// Returns the last index in [low, high] whose value is not above the bound.
template <typename T>
__device__ __forceinline__ std::int64_t
last_at_most(const T* values, std::int64_t low, std::int64_t high, const T bound)
{
    while(low < high)
    {
        const std::int64_t mid = (low + high + 1) >> 1;
        if(values[mid] <= bound)
        {
            low = mid;
        }
        else
        {
            high = mid - 1;
        }
    }

    return low;
}

// Returns the 64 bits of an alpha bitmap word, from its low and its high part.
__device__ __forceinline__ std::uint64_t alpha_bits(const FsKeyBatch& batch,
                                                    const std::int64_t word)
{
    const std::uint32_t* parts = batch.alpha_words + 3 * word;
    return parts[0] | std::uint64_t(parts[1]) << 32;
}

// Returns the row of a determinant.
__device__ __forceinline__ std::int32_t
row_of(const FsKeyBatch& batch, const int alpha, const int beta)
{
    const std::int64_t word = batch.alpha_start[alpha] + (beta >> 6);
    const std::uint64_t below = (1ull << (beta & 63)) - 1ull;
    return batch.alpha_words[3 * word + 2] + __popcll(alpha_bits(batch, word) & below);
}

// One string of one key, and the bitmap word of that string that a thread reads.
struct StringWord
{
    std::int64_t key;
    int string_in_key; // The position of the string among the strings of the key.
    std::int64_t word_cell; // The cell of bit 0 of the word.
    std::uint64_t bits;
};

// Returns the position, among the strings of the batch, of the string that a thread reads.
__device__ __forceinline__ std::int64_t string_position(const FsKeyBatch& batch,
                                                        const std::int64_t thread,
                                                        std::int64_t low,
                                                        std::int64_t high)
{
    const std::uint32_t* word_start = batch.word_start + batch.string_start[batch.first_key];
    while(low < high)
    {
        const std::int64_t mid = (low + high + 1) >> 1;
        // The word offsets are modulo 2^32, so only differences are valid.
        if(std::uint32_t(word_start[mid] - word_start[0]) <= thread)
        {
            low = mid;
        }
        else
        {
            high = mid - 1;
        }
    }

    return low;
}

// Stores the string position and the key of every 64th thread, to shorten the later searches.
__global__ void __launch_bounds__(kThreads) block_string_kernel(const FsKeyBatch batch)
{
    const std::int64_t chunk = thread_index();
    const std::int64_t last_chunk = (batch.num_words - 1) / 64 + 1;
    if(chunk > last_chunk)
    {
        return;
    }

    const std::int32_t* string_start = batch.string_start + batch.first_key;
    const std::int64_t count = string_start[batch.num_keys] - string_start[0];
    const std::int64_t thread = chunk < last_chunk ? chunk * 64 : batch.num_words - 1;
    const std::int64_t position = string_position(batch, thread, 0, count - 1);
    batch.block_string[2 * chunk] = static_cast<std::int32_t>(position);
    batch.block_string[2 * chunk + 1] = static_cast<std::int32_t>(
        last_at_most(string_start,
                     0,
                     batch.num_keys - 1,
                     static_cast<std::int32_t>(string_start[0] + position)));
}

// Returns the string and the bitmap word that a thread reads: thread t reads word t of the batch.
template <bool BETA>
__device__ __forceinline__ StringWord string_word(const FsKeyBatch& batch,
                                                  const std::int64_t thread)
{
    // Two values for each 64 threads: string position and key. The next two bound the searches.
    const std::int32_t* chunk = batch.block_string + 2 * (thread >> 6);
    const std::int32_t* string_start = batch.string_start + batch.first_key;
    const std::int64_t position = string_position(batch, thread, chunk[0], chunk[2]);
    const std::int32_t entry = static_cast<std::int32_t>(string_start[0] + position);
    // The word offsets are modulo 2^32; see string_position.
    const std::int64_t word =
        thread - std::uint32_t(batch.word_start[entry] - batch.word_start[string_start[0]]);
    const int id = batch.strings[entry];

    StringWord out;
    out.key = batch.first_key + last_at_most(string_start, chunk[1], chunk[3], entry);
    out.string_in_key = entry - batch.string_start[out.key];
    out.word_cell = first_cell(batch, out.key) + word * 64;
    out.bits = BETA ? batch.beta_words[batch.beta_start[id] + word]
                    : alpha_bits(batch, batch.alpha_start[id] + word);
    return out;
}

// Stores the key of each 64-cell word.
__global__ void __launch_bounds__(kThreads) word_key_kernel(const FsKeyBatch batch)
{
    const std::int64_t word = thread_index();
    if(word < batch.num_cells / 64)
    {
        const std::int64_t* cell_start = batch.cell_start + batch.first_key;
        batch.word_key[word] = static_cast<std::int32_t>(
            last_at_most(cell_start, 0, batch.num_keys - 1, word * 64 + cell_start[0]));
    }
}

// Marks the cells with at least two determinants.
template <bool BETA>
__global__ void __launch_bounds__(kThreads) shared_cells_kernel(const FsKeyBatch batch)
{
    const std::int64_t thread = thread_index();
    if(thread >= batch.num_words)
    {
        return;
    }

    const StringWord word = string_word<BETA>(batch, thread);
    if(word.bits == 0)
    {
        return;
    }

    const std::int64_t index = word.word_cell >> 6;
    const unsigned long long repeated =
        atomicOr(reinterpret_cast<unsigned long long*>(batch.seen + index), word.bits) & word.bits;
    if(repeated != 0)
    {
        atomicOr(reinterpret_cast<unsigned long long*>(batch.shared + index), repeated);
    }
}

// Counts the shared cells of each 64-cell word; a scan then turns the counts into starts.
__global__ void __launch_bounds__(kThreads) count_shared_kernel(const FsKeyBatch batch)
{
    const std::int64_t word = thread_index();
    if(word < batch.num_cells / 64)
    {
        batch.first_shared[word + 1] = __popcll(batch.shared[word]);
    }
}

// Returns the position of a shared cell among the shared cells.
__device__ __forceinline__ std::int32_t shared_position(const FsKeyBatch& batch,
                                                        const std::int64_t cell)
{
    const std::uint64_t below = (1ull << (cell & 63)) - 1ull;
    return batch.first_shared[cell >> 6] + __popcll(batch.shared[cell >> 6] & below);
}

// Counts the determinants of each shared cell, or stores them in dets: each one as the position
// of its string in the key.
template <bool BETA, bool PLACE>
__global__ void __launch_bounds__(kThreads) cell_dets_kernel(const FsKeyBatch batch)
{
    const std::int64_t thread = thread_index();
    if(thread >= batch.num_words)
    {
        return;
    }

    const StringWord word = string_word<BETA>(batch, thread);
    const std::uint64_t shared = batch.shared[word.word_cell >> 6];
    const std::int32_t first = batch.first_shared[word.word_cell >> 6];
    for(std::uint64_t bits = word.bits & shared; bits != 0; bits &= bits - 1)
    {
        std::int32_t* cell = batch.cell_dets + first + __popcll(shared & ((bits & -bits) - 1));
        if constexpr(PLACE)
        {
            // Fills each cell from its end, so cell_dets holds the cell starts afterwards.
            batch.dets[atomicSub(cell, 1) - 1] = static_cast<std::uint16_t>(word.string_in_key);
        }
        else
        {
            atomicAdd(cell, 1);
        }
    }
}

// Returns word w of the set of the two changed orbitals of a double key member.
template <int W>
__device__ __forceinline__ std::uint64_t changed_word(const unsigned int orbitals, const int w)
{
    const unsigned int first = first_orbital(orbitals);
    const unsigned int second = second_orbital(orbitals);
    if constexpr(W == 1)
    {
        return 1ull << first | 1ull << second;
    }
    return (first >> 6 == unsigned(w) ? 1ull << (first & 63) : 0ull) |
           (second >> 6 == unsigned(w) ? 1ull << (second & 63) : 0ull);
}

// Counts, in binary, the members of a double group that change each orbital.
// bit[b][w] holds bit b of the counts of the orbitals of word w.
template <int BITS, int W>
struct OrbitalCounts
{
    std::uint64_t bit[BITS][W];

    __device__ __forceinline__ OrbitalCounts()
    {
#pragma unroll
        for(int b = 0; b < BITS; b++)
        {
#pragma unroll
            for(int w = 0; w < W; w++)
            {
                bit[b][w] = 0;
            }
        }
    }

    __device__ __forceinline__ void add(const unsigned int orbitals)
    {
#pragma unroll
        for(int w = 0; w < W; w++)
        {
            std::uint64_t carry = changed_word<W>(orbitals, w);
#pragma unroll
            for(int b = 0; b < BITS; b++)
            {
                const std::uint64_t next = bit[b][w] & carry;
                bit[b][w] ^= carry;
                carry = next;
            }
        }
    }

    __device__ __forceinline__ int of(const unsigned int orbital) const
    {
        int count = 0;
#pragma unroll
        for(int b = 0; b < BITS; b++)
        {
            const std::uint64_t word = orbital < 64 ? bit[b][0] : bit[b][W - 1];
            count |= static_cast<int>((word >> (orbital & 63)) & 1ull) << b;
        }
        return count;
    }
};

// Calls visit(index) for each member of a double group that has a partner: a member that changes
// two other orbitals.
template <int BITS, int W, typename Visit>
__device__ __forceinline__ void visit_partnered_by_count(const std::uint16_t* orbitals,
                                                         const std::uint16_t* dets,
                                                         const int size,
                                                         Visit&& visit)
{
    OrbitalCounts<BITS, W> counts;
    for(int k = 0; k < size; k++)
    {
        counts.add(orbitals[dets[k]]);
    }

    for(int k = 0; k < size; k++)
    {
        const unsigned int pair = orbitals[dets[k]];
        // Members that share an orbital with this one, itself included. Any other member is a
        // partner.
        if(counts.of(first_orbital(pair)) + counts.of(second_orbital(pair)) - 1 < size)
        {
            visit(k);
        }
    }
}

// See visit_partnered_by_count. W is the number of 64-bit words that hold all orbitals.
template <int W, typename Visit>
__device__ __forceinline__ void visit_partnered(const std::uint16_t* orbitals,
                                                const std::uint16_t* dets,
                                                const int size,
                                                Visit&& visit)
{
    if(size > kMaxPairwise)
    {
        static_assert(W <= 2, "8-bit counts require at most 128 orbitals");
        // Distinct orbital pairs cap each orbital's count at <= 127 < 256.
        visit_partnered_by_count<8, W>(orbitals, dets, size, visit);
        return;
    }

    std::uint64_t changed[kMaxPairwise][W];
#pragma unroll
    for(int k = 0; k < kMaxPairwise; k++)
    {
        const unsigned int pair = k < size ? orbitals[dets[k]] : 0u;
#pragma unroll
        for(int w = 0; w < W; w++)
        {
            // Unused slots have all bits set, so they are disjoint from no member.
            changed[k][w] = k < size ? changed_word<W>(pair, w) : ~0ull;
        }
    }

#pragma unroll
    for(int k = 0; k < kMaxPairwise; k++)
    {
        bool partnered = false;
#pragma unroll
        for(int other = 0; other < kMaxPairwise; other++)
        {
            bool disjoint = true;
#pragma unroll
            for(int w = 0; w < W; w++)
            {
                disjoint &= (changed[k][w] & changed[other][w]) == 0;
            }
            partnered |= disjoint;
        }
        if(partnered)
        {
            visit(k);
        }
    }
}

// Adds a group to the counts of its key if the batch has key_groups; otherwise records it.
__device__ __forceinline__ void
add_found(const FsKeyBatch& batch, const std::int64_t key, const std::int64_t group, const int size)
{
    if(batch.key_groups != nullptr)
    {
        atomicAdd(reinterpret_cast<unsigned long long*>(batch.key_groups + key), 1ull);
        atomicAdd(reinterpret_cast<unsigned long long*>(batch.key_members + key),
                  static_cast<unsigned long long>(size));
        return;
    }

    const int index = atomicAdd(batch.counters, 1);
    batch.found[index] = static_cast<std::int32_t>(group);
    batch.found_size[index] = size;
    atomicAdd(batch.counters + kBucketSizes + size_bucket(size), 1);
}

// Finds the groups of the shared cells of one 64-cell word on each thread. W is the number of
// 64-bit words that hold all orbitals; only the double classes use it.
template <bool DOUBLE, int W>
__global__ void __launch_bounds__(kThreads) find_spin_groups_kernel(const FsKeyBatch batch)
{
    const std::int64_t word = thread_index();
    if(word >= batch.num_cells / 64)
    {
        return;
    }

    const std::int64_t key = cell_key(batch, word * 64);
    std::int32_t position = batch.first_shared[word];
    for(std::uint64_t bits = batch.shared[word]; bits != 0; bits &= bits - 1)
    {
        const std::int32_t first = batch.cell_dets[position];
        const int count = batch.cell_dets[position + 1] - first;
        int size = count;
        if constexpr(DOUBLE)
        {
            size = 0;
            visit_partnered<W>(batch.orbitals + batch.string_start[key],
                               batch.dets + first,
                               count,
                               [&](int) { size++; });
        }
        if(size > 0)
        {
            const int bit = __ffsll(static_cast<long long>(bits)) - 1;
            add_found(batch, key, word * 64 + bit, size);
        }
        position++;
    }
}

// Writes the members of one group on each thread.
template <bool DOUBLE, bool BETA, int W>
__global__ void __launch_bounds__(kThreads) write_spin_groups_kernel(const FsKeyBatch batch)
{
    const std::int64_t group = thread_index();
    if(group >= batch.num_groups)
    {
        return;
    }

    const std::int64_t cell = batch.groups[group];
    const std::int64_t key = cell_key(batch, cell);
    const std::int32_t first_string = batch.string_start[key];
    const std::int32_t* strings = batch.strings + first_string;
    const std::int32_t position = shared_position(batch, cell);
    const std::uint16_t* dets = batch.dets + batch.cell_dets[position];
    const int count = batch.cell_dets[position + 1] - batch.cell_dets[position];
    const int other = static_cast<int>(cell - first_cell(batch, key));
    const std::uint16_t* orbitals = batch.orbitals + first_string;
    FsMember* member = batch.members + batch.offsets[group];

    const auto write = [&](const int k) {
        const int string = strings[dets[k]];
        const std::int32_t row = BETA ? row_of(batch, other, string) : row_of(batch, string, other);
        *member++ = {row, orbitals[dets[k]]};
    };

    if constexpr(DOUBLE)
    {
        visit_partnered<W>(orbitals, dets, count, write);
    }
    else
    {
        for(int k = 0; k < count; k++)
        {
            write(k);
        }
    }
}

// Marks, for each cell of an alpha key, the alpha strings that pair with the beta string.
template <typename Mask>
__global__ void __launch_bounds__(kThreads) mask_kernel(const FsKeyBatch batch)
{
    const std::int64_t thread = thread_index();
    if(thread >= batch.num_words)
    {
        return;
    }

    StringWord word = string_word<false>(batch, thread);
    Mask* masks = static_cast<Mask*>(batch.masks) + word.word_cell;
    while(word.bits != 0)
    {
        atomicOr(masks + __ffsll(static_cast<long long>(word.bits)) - 1,
                 Mask(1) << word.string_in_key);
        word.bits &= word.bits - 1;
    }
}

__device__ __forceinline__ int bit_count(const unsigned int mask)
{
    return __popc(mask);
}

__device__ __forceinline__ int bit_count(const unsigned long long mask)
{
    return __popcll(mask);
}

__device__ __forceinline__ int first_bit(const unsigned int mask)
{
    return __ffs(static_cast<int>(mask)) - 1;
}

__device__ __forceinline__ int first_bit(const unsigned long long mask)
{
    return __ffsll(static_cast<long long>(mask)) - 1;
}

// Determinants formed by pairing an alpha single-key's strings with a beta single-key's strings.
template <typename Mask>
struct MixedGroup
{
    // Counts up to 31 or 127 beta strings of a key; the host picks Mask to fit.
    static constexpr int kCountBits = sizeof(Mask) == 4 ? 5 : 7;

    const Mask* masks; // The alpha strings of each beta string.
    const std::int32_t* betas; // The beta strings of the beta key.
    int num_betas;
    int num_dets = 0;
    int num_used_betas = 0;
    Mask alpha_count[kCountBits]; // Bit b of the determinant count of each alpha string.

    // Beta strings at or above beta_end have no determinants in this key.
    __device__ __forceinline__ MixedGroup(const Mask* masks,
                                          const std::int32_t* betas,
                                          const int num_betas,
                                          const int beta_end)
        : masks(masks)
        , betas(betas)
        , num_betas(num_betas)
    {
#pragma unroll
        for(int b = 0; b < kCountBits; b++)
        {
            alpha_count[b] = 0;
        }

        for(int k = 0; k < num_betas; k++)
        {
            if(betas[k] >= beta_end)
            {
                this->num_betas = k;
                break;
            }

            Mask carry = masks[betas[k]];
            if(carry == 0)
            {
                continue;
            }

            num_dets += bit_count(carry);
            num_used_betas++;
#pragma unroll
            for(int b = 0; b < kCountBits; b++)
            {
                const Mask next = alpha_count[b] & carry;
                alpha_count[b] ^= carry;
                carry = next;
            }
        }
    }

    __device__ __forceinline__ bool spans_two_strings() const
    {
        Mask used_alphas = 0;
#pragma unroll
        for(int b = 0; b < kCountBits; b++)
        {
            used_alphas |= alpha_count[b];
        }

        return num_used_betas >= 2 && (used_alphas & (used_alphas - 1)) != 0;
    }

    // Calls visit(alpha index, beta index) for each determinant that has a partner: a determinant
    // with another alpha string and another beta string.
    template <typename Visit>
    __device__ __forceinline__ void visit_partnered(Visit&& visit) const
    {
        for(int k = 0; k < num_betas; k++)
        {
            const Mask mask = masks[betas[k]];
            const int beta_count = bit_count(mask);
            for(Mask rest = mask; rest != 0; rest &= rest - 1)
            {
                const int alpha = first_bit(rest);
                // Determinants that share a string with this one, itself included. Any other is a
                // partner.
                int count = beta_count - 1;
#pragma unroll
                for(int b = 0; b < kCountBits; b++)
                {
                    count += static_cast<int>((alpha_count[b] >> alpha) & 1) << b;
                }
                if(count < num_dets)
                {
                    visit(alpha, k);
                }
            }
        }
    }
};

// Distributes (non-empty cell, beta_key) tasks evenly across lanes of each warp.
template <typename Mask>
__global__ void __launch_bounds__(kThreads) find_mixed_groups_kernel(const FsKeyBatch batch)
{
    // No early return: the warp intrinsics need all lanes.
    const Mask* all_masks = static_cast<const Mask*>(batch.masks);
    const int lane = threadIdx.x & 31;
    const std::int64_t warp_cell = thread_index() - lane;
    const std::int64_t lane_cell = warp_cell + lane;
    const unsigned int used_cells =
        __ballot_sync(0xffffffffu, lane_cell < batch.num_cells && all_masks[lane_cell] != 0);

    const int num_tasks = __popc(used_cells) * batch.keys_per_beta;
    for(int task = lane; task < num_tasks; task += 32)
    {
        const int slot = task % batch.keys_per_beta;
        // The cell of the task: the n-th cell with determinants of the warp.
        const std::int64_t cell = warp_cell + __fns(used_cells, 0, task / batch.keys_per_beta + 1);
        const std::int64_t key = cell_key(batch, cell);
        const std::int64_t first = first_cell(batch, key);
        const int beta = static_cast<int>(cell - first);
        const std::int32_t beta_key =
            batch.beta_keys[std::int64_t(beta) * batch.keys_per_beta + slot];
        if(beta_key < 0)
        {
            continue;
        }

        // The first beta string with determinants reports the group.
        const Mask* masks = all_masks + first;
        std::int32_t entry = batch.beta_string_start[beta_key];
        while(batch.beta_strings[entry] != beta && masks[batch.beta_strings[entry]] == 0)
        {
            entry++;
        }
        if(batch.beta_strings[entry] != beta)
        {
            continue;
        }

        const MixedGroup<Mask> group(masks,
                                     batch.beta_strings + entry,
                                     batch.beta_string_start[beta_key + 1] - entry,
                                     static_cast<int>(first_cell(batch, key + 1) - first));
        if(!group.spans_two_strings())
        {
            continue;
        }

        int size = 0;
        group.visit_partnered([&](int, int) { size++; });
        if(size > 0)
        {
            // A mixed group id: the cell and the beta key slot.
            add_found(batch, key, cell * batch.keys_per_beta + slot, size);
        }
    }
}

// Writes the members of one mixed group on each thread.
template <typename Mask>
__global__ void __launch_bounds__(kThreads) write_mixed_groups_kernel(const FsKeyBatch batch)
{
    const std::int64_t index = thread_index();
    if(index >= batch.num_groups)
    {
        return;
    }

    const std::int64_t cell = batch.groups[index] / batch.keys_per_beta;
    const int slot = batch.groups[index] % batch.keys_per_beta;
    const std::int64_t key = cell_key(batch, cell);
    const std::int64_t first = first_cell(batch, key);
    const std::int64_t beta = cell - first;
    const std::int32_t beta_key = batch.beta_keys[beta * batch.keys_per_beta + slot];
    const std::int32_t begin = batch.beta_string_start[beta_key];
    const std::int32_t end = batch.beta_string_start[beta_key + 1];
    const MixedGroup<Mask> group(static_cast<const Mask*>(batch.masks) + first,
                                 batch.beta_strings + begin,
                                 end - begin,
                                 static_cast<int>(first_cell(batch, key + 1) - first));

    const std::int32_t alpha_begin = batch.string_start[key];
    FsMember* member = batch.members + batch.offsets[index];
    group.visit_partnered([&](const int alpha, const int beta) {
        *member++ = {
            row_of(batch, batch.strings[alpha_begin + alpha], batch.beta_strings[begin + beta]),
            mixed_orbitals(batch.orbitals[alpha_begin + alpha], batch.beta_orbitals[begin + beta])};
    });
}

// Sorts the groups by size bucket.
__global__ void __launch_bounds__(kThreads) sort_groups_kernel(const FsKeyBatch batch)
{
    const std::int64_t index = thread_index();
    if(index >= batch.num_groups)
    {
        return;
    }

    const int size = batch.found_size[index];
    const int bucket = size_bucket(size);
    std::int32_t position = atomicAdd(batch.counters + kBucketFill + bucket, 1);
    for(int b = 0; b < bucket; b++)
    {
        position += batch.counters[kBucketSizes + b];
    }

    batch.groups[position] = batch.found[index];
    batch.offsets[position + 1] = size;
}

unsigned int blocks_for(const std::int64_t threads)
{
    return static_cast<unsigned int>((threads + kThreads - 1) / kThreads);
}

// Replaces values with their inclusive prefix sums.
int scan(const FsKeyBatch& batch, std::int32_t* values, const std::int64_t count, cudaStream_t s)
{
    std::size_t bytes = batch.scan_scratch_bytes;
    return int(cub::DeviceScan::InclusiveSum(
        batch.scan_scratch, bytes, values, values, static_cast<int>(count), s));
}

template <bool DOUBLE, bool BETA, int W>
int find_spin_groups(const FsKeyBatch& batch, cudaStream_t s)
{
    const std::int64_t cell_words = batch.num_cells / 64;
    const unsigned int string_blocks = blocks_for(batch.num_words);

    // Mark the cells with at least two determinants, then number them.
    cudaMemsetAsync(batch.seen, 0, cell_words * sizeof(std::uint64_t), s);
    cudaMemsetAsync(batch.shared, 0, cell_words * sizeof(std::uint64_t), s);
    cudaMemsetAsync(batch.first_shared, 0, sizeof(std::int32_t), s);
    shared_cells_kernel<BETA><<<string_blocks, kThreads, 0, s>>>(batch);
    count_shared_kernel<<<blocks_for(cell_words), kThreads, 0, s>>>(batch);
    int status = scan(batch, batch.first_shared, cell_words + 1, s);
    if(status != 0)
    {
        return status;
    }

    // Count the determinants of each shared cell, then store them.
    cudaMemsetAsync(batch.cell_dets, 0, (batch.max_shared + 1) * sizeof(std::int32_t), s);
    cell_dets_kernel<BETA, false><<<string_blocks, kThreads, 0, s>>>(batch);
    status = scan(batch, batch.cell_dets, batch.max_shared + 1, s);
    if(status != 0)
    {
        return status;
    }

    cell_dets_kernel<BETA, true><<<string_blocks, kThreads, 0, s>>>(batch);

    // Record each group and its size.
    find_spin_groups_kernel<DOUBLE, W><<<blocks_for(cell_words), kThreads, 0, s>>>(batch);
    return int(cudaGetLastError());
}

template <typename Mask>
int find_mixed_groups(const FsKeyBatch& batch, cudaStream_t s)
{
    cudaMemsetAsync(batch.masks, 0, batch.num_cells * sizeof(Mask), s);
    mask_kernel<Mask><<<blocks_for(batch.num_words), kThreads, 0, s>>>(batch);
    find_mixed_groups_kernel<Mask><<<blocks_for(batch.num_cells), kThreads, 0, s>>>(batch);
    return int(cudaGetLastError());
}

} // namespace

extern "C"
{

    int fs_find_groups(const FsKeyBatch* batch, void* stream)
    {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        cudaMemsetAsync(batch->counters, 0, kNumCounters * sizeof(std::int32_t), s);
        // One entry for each 64 threads, and one for the last thread.
        const std::int64_t num_chunks = (batch->num_words - 1) / 64 + 2;
        block_string_kernel<<<blocks_for(num_chunks), kThreads, 0, s>>>(*batch);
        word_key_kernel<<<blocks_for(batch->num_cells / 64), kThreads, 0, s>>>(*batch);

        switch(batch->cls)
        {
        case kAlphaSingle:
            return find_spin_groups<false, false, 1>(*batch, s);
        case kAlphaDouble:
            return batch->wide_orbitals ? find_spin_groups<true, false, 2>(*batch, s)
                                        : find_spin_groups<true, false, 1>(*batch, s);
        case kBetaSingle:
            return find_spin_groups<false, true, 1>(*batch, s);
        case kBetaDouble:
            return batch->wide_orbitals ? find_spin_groups<true, true, 2>(*batch, s)
                                        : find_spin_groups<true, true, 1>(*batch, s);
        case kMixed:
            return batch->wide_masks ? find_mixed_groups<unsigned long long>(*batch, s)
                                     : find_mixed_groups<unsigned int>(*batch, s);
        default:
            return int(cudaErrorInvalidValue);
        }
    }

    int fs_write_groups(const FsKeyBatch* batch, void* stream)
    {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const unsigned int blocks = blocks_for(batch->num_groups);
        cudaMemsetAsync(batch->offsets, 0, sizeof(std::int32_t), s);
        sort_groups_kernel<<<blocks, kThreads, 0, s>>>(*batch);
        const int status = scan(*batch, batch->offsets + 1, batch->num_groups, s);
        if(status != 0)
        {
            return status;
        }

        switch(batch->cls)
        {
        case kAlphaSingle:
            write_spin_groups_kernel<false, false, 1><<<blocks, kThreads, 0, s>>>(*batch);
            break;
        case kAlphaDouble:
            if(batch->wide_orbitals)
            {
                write_spin_groups_kernel<true, false, 2><<<blocks, kThreads, 0, s>>>(*batch);
            }
            else
            {
                write_spin_groups_kernel<true, false, 1><<<blocks, kThreads, 0, s>>>(*batch);
            }
            break;
        case kBetaSingle:
            write_spin_groups_kernel<false, true, 1><<<blocks, kThreads, 0, s>>>(*batch);
            break;
        case kBetaDouble:
            if(batch->wide_orbitals)
            {
                write_spin_groups_kernel<true, true, 2><<<blocks, kThreads, 0, s>>>(*batch);
            }
            else
            {
                write_spin_groups_kernel<true, true, 1><<<blocks, kThreads, 0, s>>>(*batch);
            }
            break;
        case kMixed:
            if(batch->wide_masks)
            {
                write_mixed_groups_kernel<unsigned long long><<<blocks, kThreads, 0, s>>>(*batch);
            }
            else
            {
                write_mixed_groups_kernel<unsigned int><<<blocks, kThreads, 0, s>>>(*batch);
            }
            break;
        default:
            return int(cudaErrorInvalidValue);
        }
        return int(cudaGetLastError());
    }
}
