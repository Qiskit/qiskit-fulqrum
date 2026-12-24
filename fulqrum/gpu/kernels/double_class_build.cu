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

#include "double_class_build.hpp"

#include <algorithm>
#include <climits>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>

namespace
{
using Key = std::uint64_t;
using Offset = std::int64_t;
constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int tile_rows = 64;
constexpr int chunk = 16;
constexpr int chunk_doubles = tile_rows * chunk;

#define FQ_CHECK(call)                                                                             \
    do                                                                                             \
    {                                                                                              \
        const auto status = (call);                                                                \
        if(status != cudaSuccess)                                                                  \
        {                                                                                          \
            return status;                                                                         \
        }                                                                                          \
    } while(false)

unsigned grid(int count)
{
    return unsigned((std::uint64_t(count) + threads - 1) / threads);
}

int bits(unsigned value)
{
    int width = 1;

    while(value >>= 1)
    {
        ++width;
    }

    return width;
}

struct AddCounts
{
    __host__ __device__ FqClassCounts operator()(const FqClassCounts& left,
                                                 const FqClassCounts& right) const
    {
        return {left.rows + right.rows,
                left.columns + right.columns,
                left.tiles + right.tiles,
                left.classes + right.classes,
                left.doubles + right.doubles,
                left.edges + right.edges};
    }
};

__device__ std::size_t thread_index()
{
    return std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Expand CSR rows to per-edge row IDs and validate offsets/columns.
// `counters` layout (5 ints): [0] active count (written by CUB Select), [1] infinite values,
// [2] validation error flag, [3..4] max bit widths of bra/src words 0 and 1.
__global__ void expand_rows(FqClassPlan plan, int* ids, int* counters)
{
    const std::size_t warp_row = std::size_t(blockIdx.x) * warps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    if(warp_row >= std::size_t(plan.rows))
    {
        return;
    }

    const int row = int(warp_row);
    const auto begin = plan.offsets[row], end = plan.offsets[row + 1];

    if(begin < 0 || begin > end || end > plan.edges || (!row && begin != 0))
    {
        atomicExch(counters + 2, 1);
        return;
    }

    for(auto edge = begin + lane; edge < end; edge += 32)
    {
        const double value = plan.values[edge];

        if(unsigned(plan.columns[edge]) >= unsigned(plan.cols))
        {
            atomicExch(counters + 2, 1);
        }

        if(isinf(value))
        {
            atomicAdd(counters + 1, 1);
        }

        plan.row[edge] = row;
        ids[edge] = int(edge);
        plan.group[edge] = isfinite(value) && fabs(value) > plan.screen;
    }
}

__global__ void key_widths(FqClassPlan plan, int* widths)
{
    const std::size_t index = thread_index();

    for(int word = 0; word < plan.words; ++word)
    {
        const Offset pos = Offset(index) * plan.words + word;
        Key combined = index < std::size_t(plan.rows) ? plan.bra[pos] : 0;

        if(index < std::size_t(plan.cols))
        {
            combined |= plan.src[pos];
        }

        for(int step = 16; step; step >>= 1)
        {
            combined |= __shfl_down_sync(0xffffffffu, combined, step);
        }

        if(threadIdx.x % 32 == 0)
        {
            atomicMax(widths + word, 64 - __clzll(combined));
        }
    }
}

__device__ Key union_word(const FqClassPlan& plan, int edge, int word)
{
    return plan.bra[Offset(plan.row[edge]) * plan.words + word] |
           plan.src[Offset(plan.columns[edge]) * plan.words + word];
}

__global__ void union_keys(FqClassPlan plan, const int* ids, int word, Key* keys)
{
    const std::size_t tid = thread_index();

    if(tid < std::size_t(plan.active))
    {
        const int index = int(tid);
        keys[index] = union_word(plan, ids[index], word);
    }
}

__global__ void mark_groups(FqClassPlan plan, const Key* keys)
{
    const std::size_t tid = thread_index();

    if(tid < std::size_t(plan.active))
    {
        const int index = int(tid);
        plan.group[index] = index == 0 || keys[index] != keys[index - 1] ||
                            (plan.words == 2 && union_word(plan, plan.by_row[index], 0) !=
                                                    union_word(plan, plan.by_row[index - 1], 0));
    }
}

__global__ void column_keys(FqClassPlan plan, int shift, Key* keys, int* ids)
{
    const std::size_t tid = thread_index();

    if(tid >= std::size_t(plan.active))
    {
        return;
    }

    const int index = int(tid);
    ids[index] = index;
    keys[index] = (Key(plan.group[index]) << shift) | plan.columns[plan.by_row[index]];
}

// Pack new-row (low 32 bits) and new-column (high 32 bits) indicator flags into a single
// 64-bit word so one CUB InclusiveSum computes both row and column cardinalities per group.
__global__ void mark_members(FqClassPlan plan, const Key* column_keys)
{
    const std::size_t tid = thread_index();

    if(tid >= std::size_t(plan.active))
    {
        return;
    }

    const int index = int(tid);
    const bool new_group = index == 0 || plan.group[index] != plan.group[index - 1];

    if(new_group)
    {
        plan.end[plan.group[index] - 1] = index;
    }

    if(index == plan.active - 1)
    {
        plan.end[plan.group[index]] = plan.active;
    }

    const bool row = new_group || plan.row[plan.by_row[index]] != plan.row[plan.by_row[index - 1]];
    const bool column = new_group || column_keys[index] != column_keys[index - 1];
    plan.membership[index] = Key(row) | (Key(column) << 32);
}

__device__ Key before(const FqClassPlan& plan, int edge)
{
    return edge ? plan.membership[edge - 1] : 0;
}

__device__ int row_count(Key packed)
{
    return int(packed & 0xffffffffu);
}

__device__ int col_count(Key packed)
{
    return int(packed >> 32);
}

__device__ int chunks(int columns)
{
    return 1 + (columns - 1) / chunk;
}

__global__ void measure(FqClassPlan plan)
{
    const std::size_t tid = thread_index();

    if(tid == 0)
    {
        plan.layout[0] = {};
    }

    if(tid >= std::size_t(plan.groups))
    {
        return;
    }

    const int group = int(tid);
    const int begin = plan.end[group], end = plan.end[group + 1];
    const Key counts = before(plan, end) - before(plan, begin);
    const int rows = row_count(counts), cols = col_count(counts);
    FqClassCounts result{};

    if(rows >= plan.threshold && cols >= plan.threshold)
    {
        const int tiles = 1 + (rows - 1) / tile_rows;
        result = {rows, cols, tiles, 1, Offset(tiles) * chunks(cols) * chunk_doubles, end - begin};
    }

    plan.layout[group + 1] = result;
}

__global__ void write_tiles(FqClassPlan plan, FqClassOutput output)
{
    const std::size_t tid = thread_index();

    if(tid >= std::size_t(plan.groups))
    {
        return;
    }

    const int group = int(tid);
    const auto start = plan.layout[group], end = plan.layout[group + 1];
    const int cols = end.columns - start.columns;

    for(int tile = start.tiles; tile < end.tiles; ++tile)
    {
        const int local = tile - start.tiles;
        const int row = start.rows + local * tile_rows;
        int* info = output.tiles + Offset(tile) * 4;
        info[0] = row;
        info[1] = min(tile_rows, end.rows - row);
        info[2] = start.columns;
        info[3] = cols;
        output.block_offsets[tile] = start.doubles + Offset(local) * chunks(cols) * chunk_doubles;
    }
}

// Scatter accepted class edges into 64x16 dense DMMA tiles (four 64x4 sub-blocks, each
// laid out as eight 8x4 row-major fragments) and record unique row/column member lists.
__global__ void scatter(FqClassPlan plan, FqClassOutput output, bool unique_edges)
{
    const std::size_t tid = thread_index();

    if(tid >= std::size_t(plan.active))
    {
        return;
    }

    const int index = int(tid);
    const int group = plan.group[index] - 1;
    const auto start = plan.layout[group];
    const int cols = plan.layout[group + 1].columns - start.columns;

    if(!cols)
    {
        return;
    }

    const int sorted = plan.by_col[index];
    const int edge = plan.by_row[sorted];
    const Key base = before(plan, plan.end[group]);
    const Key current = plan.membership[index];
    const Key previous = before(plan, index);
    const int row = row_count(plan.membership[sorted] - base) - 1;
    const int col = col_count(current - base) - 1;

    if(row_count(current) != row_count(previous))
    {
        output.rows[start.rows + row_count(current - base) - 1] = plan.row[plan.by_row[index]];
    }

    if(col_count(current) != col_count(previous))
    {
        output.columns[start.columns + col] = plan.columns[edge];
    }

    output.in_class[edge] = 1;
    const int local = row % tile_rows;
    const Offset pos = start.doubles +
                       (Offset(row / tile_rows) * chunks(cols) + col / chunk) * chunk_doubles +
                       ((col % chunk) / 4) * 256 + (local / 8) * 32 + (local % 8) * 4 + col % 4;

    if(unique_edges)
    {
        output.blocks[pos] = plan.values[edge];
    }
    else
    {
        atomicAdd(output.blocks + pos, plan.values[edge]);
    }
}

// Two-pass warp-ballot compaction of edges not absorbed into any dense class.
template <bool Fill>
__global__ void residual(FqClassPlan plan, FqClassOutput output)
{
    const std::size_t warp_row = std::size_t(blockIdx.x) * warps + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;

    if(warp_row >= std::size_t(plan.rows))
    {
        return;
    }

    const int row = int(warp_row);
    Offset pos = Fill ? output.residual_ptr[row] : 0;
    const Offset end = plan.offsets[row + 1];

    for(Offset base = plan.offsets[row]; base < end; base += 32)
    {
        const Offset edge = base + lane;
        const bool keep =
            edge < end && !output.in_class[edge] && fabs(plan.values[edge]) > plan.screen;
        const unsigned hits = __ballot_sync(0xffffffffu, keep);

        if(Fill && keep)
        {
            const Offset dest = pos + __popc(hits & ((1u << lane) - 1u));
            output.residual_columns[dest] = plan.columns[edge];
            output.residual_values[dest] = plan.values[edge];
        }

        pos += __popc(hits);
    }

    if(!Fill && lane == 0)
    {
        output.residual_ptr[row + 1] = pos;
    }
}
} // namespace

extern "C" int fq_class_workspace(FqClassPlan* plan, void* stream)
{
    const auto queue = static_cast<cudaStream_t>(stream);
    const int count = plan->edges;
    constexpr int max_native_count = INT_MAX - threads;

    if(count < 0 || count > max_native_count || plan->rows < 0 || plan->rows > max_native_count ||
       plan->cols < 0 || plan->cols > max_native_count || plan->threshold < 1 ||
       (plan->words != 1 && plan->words != 2))
    {
        return cudaErrorInvalidValue;
    }

    plan->order_bytes = ((std::size_t(count) + 1) * 5 + 5) * sizeof(int);
    plan->scratch_bytes = 1;

    std::size_t bytes = 0;
    int* ids = nullptr;
    Key* flags = nullptr;
    Offset* offsets = nullptr;
    FqClassCounts* counts = nullptr;
    cub::DoubleBuffer<Key> keys;
    cub::DoubleBuffer<int> values;

    FQ_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, values, count, 0, 64, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    FQ_CHECK(cub::DeviceSelect::Flagged(nullptr, bytes, ids, ids, ids, ids, count, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    FQ_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes, ids, ids, count, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    FQ_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes, flags, flags, count, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    FQ_CHECK(
        cub::DeviceScan::InclusiveSum(nullptr, bytes, offsets, offsets, plan->rows + 1, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    FQ_CHECK(cub::DeviceScan::InclusiveScan(
        nullptr, bytes, counts, counts, AddCounts{}, count + 1, queue));
    plan->scratch_bytes = std::max(plan->scratch_bytes, bytes);

    return cudaSuccess;
}

extern "C" int
fq_class_order(FqClassPlan* plan, void* storage, Key* keys, Key* alternate, void* stream)
{
    const auto queue = static_cast<cudaStream_t>(stream);
    const std::size_t stride = std::size_t(plan->edges) + 1;

    plan->row = static_cast<int*>(storage);
    plan->group = plan->row + stride;
    int* first = plan->group + stride;
    int* second = first + stride;
    int* third = second + stride;
    int* counters = third + stride;

    FQ_CHECK(cudaMemsetAsync(counters, 0, 5 * sizeof(int), queue));

    if(plan->rows)
    {
        expand_rows<<<(unsigned(plan->rows) + warps - 1) / warps, threads, 0, queue>>>(
            *plan, first, counters);
    }

    if(plan->edges)
    {
        key_widths<<<grid(std::max(plan->rows, plan->cols)), threads, 0, queue>>>(*plan,
                                                                                  counters + 3);
    }

    FQ_CHECK(cudaGetLastError());

    auto bytes = plan->scratch_bytes;
    FQ_CHECK(cub::DeviceSelect::Flagged(
        plan->scratch, bytes, first, plan->group, second, counters, plan->edges, queue));

    int selected[5];
    FQ_CHECK(cudaMemcpyAsync(selected, counters, sizeof(selected), cudaMemcpyDeviceToHost, queue));
    FQ_CHECK(cudaStreamSynchronize(queue));

    if(selected[2])
    {
        return cudaErrorInvalidValue;
    }

    plan->active = selected[0];
    plan->infinite = selected[1];
    const int count = plan->active;

    if(!count)
    {
        return cudaSuccess;
    }

    cub::DoubleBuffer<Key> key_buffer(keys, alternate);
    cub::DoubleBuffer<int> edge_buffer(second, first);

    for(int word = 0; word < plan->words; ++word)
    {
        union_keys<<<grid(count), threads, 0, queue>>>(
            *plan, edge_buffer.Current(), word, key_buffer.Current());
        FQ_CHECK(cudaGetLastError());

        bytes = plan->scratch_bytes;
        FQ_CHECK(cub::DeviceRadixSort::SortPairs(plan->scratch,
                                                 bytes,
                                                 key_buffer,
                                                 edge_buffer,
                                                 count,
                                                 0,
                                                 std::max(1, selected[3 + word]),
                                                 queue));
    }

    plan->by_row = edge_buffer.Current();
    mark_groups<<<grid(count), threads, 0, queue>>>(*plan, key_buffer.Current());
    FQ_CHECK(cudaGetLastError());

    bytes = plan->scratch_bytes;
    FQ_CHECK(cub::DeviceScan::InclusiveSum(
        plan->scratch, bytes, plan->group, plan->group, count, queue));
    FQ_CHECK(cudaMemcpyAsync(
        &plan->groups, plan->group + count - 1, sizeof(int), cudaMemcpyDeviceToHost, queue));
    FQ_CHECK(cudaStreamSynchronize(queue));
    plan->layout_bytes = (std::size_t(plan->groups) + 1) * sizeof(FqClassCounts);

    const int shift = bits(plan->cols - 1);
    key_buffer.selector = 0;
    cub::DoubleBuffer<int> permutation(edge_buffer.Alternate(), third);

    column_keys<<<grid(count), threads, 0, queue>>>(
        *plan, shift, key_buffer.Current(), permutation.Current());
    FQ_CHECK(cudaGetLastError());

    bytes = plan->scratch_bytes;
    FQ_CHECK(cub::DeviceRadixSort::SortPairs(plan->scratch,
                                             bytes,
                                             key_buffer,
                                             permutation,
                                             count,
                                             0,
                                             shift + bits(plan->groups),
                                             queue));

    plan->by_col = permutation.Current();
    plan->end = permutation.Alternate();
    plan->membership = key_buffer.Alternate();

    mark_members<<<grid(count), threads, 0, queue>>>(*plan, key_buffer.Current());
    FQ_CHECK(cudaGetLastError());

    bytes = plan->scratch_bytes;
    FQ_CHECK(cub::DeviceScan::InclusiveSum(
        plan->scratch, bytes, plan->membership, plan->membership, count, queue));

    return cudaSuccess;
}

extern "C" int fq_class_layout(FqClassPlan* plan, void* stream)
{
    if(!plan->groups)
    {
        return cudaSuccess;
    }

    const auto queue = static_cast<cudaStream_t>(stream);
    measure<<<grid(plan->groups), threads, 0, queue>>>(*plan);
    FQ_CHECK(cudaGetLastError());

    auto bytes = plan->scratch_bytes;
    FQ_CHECK(cub::DeviceScan::InclusiveScan(
        plan->scratch, bytes, plan->layout, plan->layout, AddCounts{}, plan->groups + 1, queue));
    FQ_CHECK(cudaMemcpyAsync(&plan->total,
                             plan->layout + plan->groups,
                             sizeof(plan->total),
                             cudaMemcpyDeviceToHost,
                             queue));

    return cudaStreamSynchronize(queue);
}

extern "C" int
fq_class_emit(const FqClassPlan* plan, const FqClassOutput* output, bool unique_edges, void* stream)
{
    const auto queue = static_cast<cudaStream_t>(stream);

    if(plan->edges)
    {
        FQ_CHECK(cudaMemsetAsync(output->in_class, 0, plan->edges, queue));
    }

    FQ_CHECK(cudaMemsetAsync(
        output->blocks, 0, std::max<Offset>(plan->total.doubles, 2) * sizeof(double), queue));
    FQ_CHECK(cudaMemsetAsync(output->residual_ptr, 0, sizeof(Offset), queue));

    if(plan->total.tiles)
    {
        write_tiles<<<grid(plan->groups), threads, 0, queue>>>(*plan, *output);
        FQ_CHECK(cudaGetLastError());

        scatter<<<grid(plan->active), threads, 0, queue>>>(*plan, *output, unique_edges);
        FQ_CHECK(cudaGetLastError());
    }

    if(plan->rows)
    {
        const unsigned blocks = (unsigned(plan->rows) + warps - 1) / warps;
        residual<false><<<blocks, threads, 0, queue>>>(*plan, *output);
        FQ_CHECK(cudaGetLastError());

        auto bytes = plan->scratch_bytes;
        FQ_CHECK(cub::DeviceScan::InclusiveSum(plan->scratch,
                                               bytes,
                                               output->residual_ptr,
                                               output->residual_ptr,
                                               plan->rows + 1,
                                               queue));

        if(plan->active + plan->infinite > plan->total.edges)
        {
            residual<true><<<blocks, threads, 0, queue>>>(*plan, *output);
        }
    }

    return cudaGetLastError();
}
