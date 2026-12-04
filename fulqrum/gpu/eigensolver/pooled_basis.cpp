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

// Pooled PRIMME basis: Use GPU HBM and host RAM as a single pool of memory to
// solve larger subspaces. Needs NVLink-C2C interconnect.
//
// The GPU part is plain device memory and the host part is ordinary memory bound
// to the GPU's NUMA node, so the driver never moves either one. Unified memory
// did move pages, and that stalled multi-rank solves.


#include <cuda.h>
#include <cuda_runtime.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace
{

constexpr size_t kGiB = 1ULL << 30;
// cuMemAddressReserve honors a requested address only if the address and the
// size are whole GiB, so the GPU part of a split array is whole GiB.
constexpr size_t kSplitUnit = kGiB;
#ifndef MADV_POPULATE_WRITE
constexpr int MADV_POPULATE_WRITE = 23;
#endif
constexpr int kMpolBind = 2;

struct Array
{
    char* base = nullptr;
    size_t bytes = 0;  // requested size
    size_t device = 0; // GPU part, first (multiple of the granularity)
    size_t host = 0;   // host part, right after the GPU part
    CUmemGenericAllocationHandle handle = 0;
    bool taken = false; // handed to PRIMME
};

std::vector<Array> g_arrays;
int g_taken_total = 0;

// Driver API entry points, looked up through the runtime so that we need not
// link libcuda.
struct Driver
{
    decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemAddressFree) address_free = nullptr;
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemSetAccess) set_access = nullptr;
    bool ok = false;
};

template <typename F>
bool entry(const char* name, F& fn)
{
    void* p = nullptr;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    if(cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &found) !=
           cudaSuccess ||
       found != cudaDriverEntryPointSuccess || !p)
    {
        cudaGetLastError();
        return false;
    }
    fn = reinterpret_cast<F>(p);
    return true;
}

const Driver& driver()
{
    static const Driver d = [] {
        Driver r;
        r.ok = entry("cuMemGetAllocationGranularity", r.granularity) &&
               entry("cuMemAddressReserve", r.reserve) &&
               entry("cuMemAddressFree", r.address_free) && entry("cuMemCreate", r.create) &&
               entry("cuMemRelease", r.release) && entry("cuMemMap", r.map) &&
               entry("cuMemUnmap", r.unmap) && entry("cuMemSetAccess", r.set_access);
        return r;
    }();
    return d;
}

bool log_enabled()
{
    const char* v = std::getenv("FQ_PRIMME_POOLED_BASIS_LOG");
    return v && (!std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "yes") ||
                 !std::strcmp(v, "on"));
}

const char* rank_text()
{
    const char* r = std::getenv("OMPI_COMM_WORLD_RANK");
    if(!r)
    {
        r = std::getenv("SLURM_PROCID");
    }
    return r ? r : "?";
}

double gib(size_t b) { return double(b) / double(kGiB); }

// MemFree of a NUMA node, in bytes, or -1.
long long node_free_bytes(int node)
{
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
    std::ifstream f(path);
    std::string line;
    while(std::getline(f, line))
    {
        const auto p = line.find("MemFree:");
        if(p != std::string::npos)
        {
            return std::atoll(line.c_str() + p + 8) * 1024LL;
        }
    }
    return -1;
}

// Writes why into the caller's buffer and returns 1.
int fail(char* why, size_t why_len, const std::string& text)
{
    if(why && why_len)
    {
        std::snprintf(why, why_len, "%s", text.c_str());
    }
    return 1;
}

std::string cu_text(const char* what, CUresult r)
{
    return std::string(what) + " failed with CUresult " + std::to_string(int(r));
}

// Binds [p, p + n) to the NUMA node and allocates its pages, in parallel.
// Returns "" or the reason it failed.
std::string place_host(char* p, size_t n, int node)
{
    // Huge pages need large free blocks; on a node with fragmented memory the
    // kernel would compact memory first, which can take minutes.
    madvise(p, n, MADV_NOHUGEPAGE);
    // The GPU reads its own socket's memory about 40% faster than the other's.
    if(node >= 0)
    {
        unsigned long mask = 1UL << node;
        if(syscall(SYS_mbind, p, n, kMpolBind, &mask, 8 * sizeof(mask) + 1, 0) != 0)
        {
            return "mbind to NUMA node " + std::to_string(node) + " failed: " +
                   std::strerror(errno);
        }
    }
    cpu_set_t cpus;
    int threads = 8;
    if(sched_getaffinity(0, sizeof(cpus), &cpus) == 0)
    {
        threads = std::max(1, std::min(32, CPU_COUNT(&cpus)));
    }
    const size_t pieces = (n + kGiB - 1) / kGiB;
    std::atomic<size_t> next(0);
    std::atomic<int> err(0);
    std::vector<std::thread> pool;
    for(int t = 0; t < threads; t++)
    {
        pool.emplace_back([&] {
            for(size_t k; !err.load() && (k = next++) < pieces;)
            {
                char* a = p + k * kGiB;
                const size_t len = std::min(kGiB, n - k * kGiB);
                if(madvise(a, len, MADV_POPULATE_WRITE) == 0)
                {
                    continue;
                }
                if(errno != EINVAL)
                {
                    err = errno;
                    return;
                }
                const long page = sysconf(_SC_PAGESIZE);
                for(size_t o = 0; o < len; o += size_t(page)) // kernels before 5.14
                {
                    reinterpret_cast<volatile char*>(a)[o] = 0;
                }
            }
        });
    }
    for(auto& t : pool)
    {
        t.join();
    }
    if(err.load())
    {
        return "allocating host pages on NUMA node " + std::to_string(node) +
               " failed: " + std::strerror(err.load());
    }
    return "";
}

void release_array(const Driver& d, Array& a)
{
    if(a.device)
    {
        d.unmap(reinterpret_cast<CUdeviceptr>(a.base), a.device);
        d.release(a.handle);
        d.address_free(reinterpret_cast<CUdeviceptr>(a.base), a.device);
    }
    if(a.host)
    {
        munmap(a.base + a.device, a.host);
    }
    a = Array();
}

// Maps GPU memory at [a.base, a.base + a.device).
std::string map_device(const Driver& d, int dev, Array& a)
{
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUresult r = d.create(&a.handle, a.device, &prop, 0);
    if(r != CUDA_SUCCESS)
    {
        a.handle = 0;
        return cu_text("cuMemCreate of the device part", r);
    }
    r = d.map(reinterpret_cast<CUdeviceptr>(a.base), a.device, 0, a.handle, 0);
    if(r != CUDA_SUCCESS)
    {
        d.release(a.handle);
        a.handle = 0;
        return cu_text("cuMemMap of the device part", r);
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = d.set_access(reinterpret_cast<CUdeviceptr>(a.base), a.device, &access, 1);
    if(r != CUDA_SUCCESS)
    {
        d.unmap(reinterpret_cast<CUdeviceptr>(a.base), a.device);
        d.release(a.handle);
        a.handle = 0;
        return cu_text("cuMemSetAccess of the device part", r);
    }
    return "";
}

// Allocates one array (GPU part, then host part) and sets a.base. On failure
// it frees what it allocated.
std::string place_array(const Driver& d, int dev, int node, size_t granularity, Array& a)
{
    if(a.device == 0) // host only
    {
        void* p = mmap(nullptr, a.host, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if(p == MAP_FAILED)
        {
            return std::string("mmap of the host part failed: ") + std::strerror(errno);
        }
        a.base = static_cast<char*>(p);
        const std::string why = place_host(a.base, a.host, node);
        if(!why.empty())
        {
            munmap(p, a.host);
            a.base = nullptr;
        }
        return why;
    }
    if(a.host == 0) // device only: any address
    {
        CUdeviceptr got = 0;
        CUresult r = d.reserve(&got, a.device, granularity, 0, 0);
        if(r != CUDA_SUCCESS)
        {
            return cu_text("cuMemAddressReserve", r);
        }
        a.base = reinterpret_cast<char*>(got);
        std::string why = map_device(d, dev, a);
        if(!why.empty())
        {
            d.address_free(got, a.device);
            a.base = nullptr;
        }
        return why;
    }
    // Find a free 1 GiB-aligned address range for both parts: the GPU part goes
    // to cuMemAddressReserve, the rest becomes the host part. Whole pages, so
    // that the unused end can be unmapped.
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const size_t span = a.device + (a.host + page - 1) / page * page;
    char* ph = static_cast<char*>(
        mmap(nullptr, span + kSplitUnit, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if(ph == MAP_FAILED)
    {
        return std::string("reserving virtual addresses failed: ") + std::strerror(errno);
    }
    char* base = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(ph) + kSplitUnit - 1) /
                                         kSplitUnit * kSplitUnit);
    if(base > ph)
    {
        munmap(ph, size_t(base - ph));
    }
    char* end = ph + span + kSplitUnit;
    if(end > base + span)
    {
        munmap(base + span, size_t(end - (base + span)));
    }
    munmap(base, a.device);
    CUdeviceptr got = 0;
    CUresult r = d.reserve(&got, a.device, granularity, reinterpret_cast<CUdeviceptr>(base), 0);
    if(r != CUDA_SUCCESS || reinterpret_cast<char*>(got) != base)
    {
        if(r == CUDA_SUCCESS)
        {
            d.address_free(got, a.device);
        }
        munmap(base + a.device, a.host);
        return r != CUDA_SUCCESS ? cu_text("cuMemAddressReserve", r)
                                 : std::string("cuMemAddressReserve did not place the device "
                                               "part in front of the host part");
    }
    a.base = base;
    std::string why = map_device(d, dev, a);
    if(why.empty())
    {
        if(mprotect(base + a.device, a.host, PROT_READ | PROT_WRITE) != 0)
        {
            why = std::string("mprotect of the host part failed: ") + std::strerror(errno);
        }
        else
        {
            why = place_host(base + a.device, a.host, node);
        }
    }
    if(!why.empty())
    {
        if(a.handle)
        {
            d.unmap(reinterpret_cast<CUdeviceptr>(base), a.device);
            d.release(a.handle);
        }
        d.address_free(reinterpret_cast<CUdeviceptr>(base), a.device);
        munmap(base + a.device, a.host);
        a.base = nullptr;
        a.handle = 0;
    }
    return why;
}

// Splits count arrays between the GPU budget and host memory. An array that
// fits the remaining budget goes to the GPU whole; otherwise its GPU part is
// the remaining budget in whole GiB (see kSplitUnit).
std::vector<Array> layout(size_t bytes, int count, size_t device_budget, size_t granularity)
{
    std::vector<Array> arrays(static_cast<size_t>(count));
    const size_t whole = (bytes + granularity - 1) / granularity * granularity;
    size_t budget = device_budget;
    for(Array& a : arrays)
    {
        a.bytes = bytes;
        a.device = whole <= budget ? whole : std::min(budget, bytes) / kSplitUnit * kSplitUnit;
        a.host = a.device >= bytes ? 0 : bytes - a.device;
        budget -= a.device;
    }
    return arrays;
}

// Current device and its host NUMA node (-1 if unknown).
int current_device(int& dev)
{
    dev = 0;
    int node = -1;
    if(cudaGetDevice(&dev) != cudaSuccess ||
       cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId, dev) != cudaSuccess)
    {
        cudaGetLastError();
        node = -1;
    }
    return node;
}

// Device, host NUMA node and allocation granularity; returns "" or the reason.
std::string device_info(const Driver& d, int& dev, int& node, size_t& granularity)
{
    if(!d.ok)
    {
        return "the CUDA driver does not provide the virtual memory API";
    }
    node = current_device(dev);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    granularity = 0;
    const CUresult r = d.granularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if(r != CUDA_SUCCESS || granularity == 0)
    {
        return cu_text("cuMemGetAllocationGranularity", r);
    }
    return "";
}

} // namespace

// Host bytes that fq_pooled_basis_reserve would need, and the NUMA node's free
// memory, without allocating: lets ranks check memory before anyone allocates.
// Returns 0, or 1 with the reason in why.
extern "C" int fq_pooled_basis_plan(size_t bytes, int count, size_t device_budget,
                                    size_t* host_bytes, int* numa_node, long long* node_free,
                                    char* why, size_t why_len)
{
    *host_bytes = 0;
    *numa_node = -1;
    *node_free = -1;
    int dev = 0;
    int node = -1;
    size_t granularity = 0;
    const std::string err = device_info(driver(), dev, node, granularity);
    if(!err.empty())
    {
        return fail(why, why_len, err);
    }
    for(const Array& a : layout(bytes, count, device_budget, granularity))
    {
        *host_bytes += a.host;
    }
    *numa_node = node;
    *node_free = node >= 0 ? node_free_bytes(node) : -1;
    return 0;
}

// Allocates count basis arrays of bytes each, split as by layout().
// Returns 0, or 1 with the reason in why; on failure nothing stays allocated.
extern "C" int fq_pooled_basis_reserve(
    size_t bytes, int count, size_t device_budget, char* why, size_t why_len)
{
    if(!g_arrays.empty())
    {
        return fail(why, why_len, "a pooled basis is already reserved");
    }
    if(bytes == 0 || count <= 0)
    {
        return fail(why, why_len, "nothing to reserve");
    }
    const Driver& d = driver();
    int dev = 0;
    int node = -1;
    size_t granularity = 0;
    const std::string info = device_info(d, dev, node, granularity);
    if(!info.empty())
    {
        return fail(why, why_len, info);
    }
    std::vector<Array> arrays = layout(bytes, count, device_budget, granularity);
    for(size_t i = 0; i < arrays.size(); i++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string err = place_array(d, dev, node, granularity, arrays[i]);
        if(!err.empty())
        {
            for(size_t j = 0; j < i; j++)
            {
                release_array(d, arrays[j]);
            }
            return fail(why, why_len, err);
        }
        if(log_enabled())
        {
            const double s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "PRIMME pooled basis: rank=%s, device=%d, array=%zu, total=%.2f GiB, "
                         "device_part=%.2f GiB, host_part=%.2f GiB, host_numa_node=%d, "
                         "seconds=%.2f\n",
                         rank_text(), dev, i, gib(arrays[i].bytes), gib(arrays[i].device),
                         gib(arrays[i].host), node, s);
        }
    }
    g_arrays = std::move(arrays);
    g_taken_total = 0;
    return 0;
}

// Binds the page-aligned range [p, p + bytes) to the GPU's NUMA node and
// allocates its pages. Returns 0, or 1 with the reason in why.
extern "C" int fq_pooled_host_place(void* p, size_t bytes, int* numa_node, char* why,
                                    size_t why_len)
{
    int dev = 0;
    const int node = current_device(dev);
    *numa_node = node;
    const std::string err = place_host(static_cast<char*>(p), bytes, node);
    return err.empty() ? 0 : fail(why, why_len, err);
}

// Releases every reserved array (taken or not).
extern "C" void fq_pooled_basis_release()
{
    const Driver& d = driver();
    for(Array& a : g_arrays)
    {
        if(a.base)
        {
            release_array(d, a);
        }
    }
    g_arrays.clear();
}

// Number of reserved arrays, and how many PRIMME has taken since the reserve.
extern "C" void fq_pooled_basis_counts(int* reserved, int* taken)
{
    *reserved = int(g_arrays.size());
    *taken = g_taken_total;
}

// Device and host bytes of reserved array i (0, 0 if there is none).
extern "C" void fq_pooled_basis_layout(int i, size_t* device, size_t* host)
{
    *device = *host = 0;
    if(i >= 0 && size_t(i) < g_arrays.size())
    {
        *device = g_arrays[size_t(i)].device;
        *host = g_arrays[size_t(i)].host;
    }
}

// PRIMME hook: a reserved, untaken array of exactly this size, or nullptr.
extern "C" void* fq_primme_gpu_basis_take(size_t bytes)
{
    for(Array& a : g_arrays)
    {
        if(!a.taken && a.bytes == bytes)
        {
            a.taken = true;
            g_taken_total++;
            return a.base;
        }
    }
    return nullptr;
}

// PRIMME hook: 1 if x is a reserved array (PRIMME must not free it), else 0.
extern "C" int fq_primme_gpu_basis_give_back(void* x)
{
    for(Array& a : g_arrays)
    {
        if(x && a.base == x)
        {
            a.taken = false;
            return 1;
        }
    }
    return 0;
}

// PRIMME hook: how many of the bytes at x one CUDA copy or memset may cover
// (up to the GPU/host boundary).
extern "C" size_t fq_primme_gpu_basis_piece(const void* x, size_t bytes)
{
    const char* p = static_cast<const char*>(x);
    for(const Array& a : g_arrays)
    {
        if(a.device && a.host)
        {
            const char* boundary = a.base + a.device;
            if(p >= a.base && p < boundary && bytes > size_t(boundary - p))
            {
                return size_t(boundary - p);
            }
        }
    }
    return bytes;
}
