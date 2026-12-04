# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Native pooled-basis allocator (pooled_basis.cpp), built against mock CUDA headers.

The mock driver backs "device" memory with anonymous host mappings, so the
layout, the split rule and the PRIMME hooks run on any machine with a C++
compiler.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_MOCK_CUDA = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sys/mman.h>
using CUresult = int;
using CUdeviceptr = std::uintptr_t;
using CUmemGenericAllocationHandle = unsigned long long;
constexpr int CUDA_SUCCESS = 0;
constexpr int CU_MEM_ALLOCATION_TYPE_PINNED = 1;
constexpr int CU_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3;
constexpr int CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0;
struct CUmemLocation { int type; int id; };
struct CUmemAllocationProp { int type; CUmemLocation location; };
struct CUmemAccessDesc { CUmemLocation location; int flags; };
inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, int) {
    *g = 2u << 20; return 0;
}
inline CUresult cuMemAddressReserve(CUdeviceptr* p, size_t n, size_t, CUdeviceptr hint, unsigned long long) {
    if(hint == 0 || std::getenv("MOCK_IGNORE_HINT")) {  // anywhere, never at the hint
        const size_t pad = 64u << 20;
        char* q = static_cast<char*>(
            mmap(nullptr, n + pad, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        if(q == MAP_FAILED) { return 2; }
        if(reinterpret_cast<CUdeviceptr>(q + pad) == hint) { q += pad; }
        *p = reinterpret_cast<CUdeviceptr>(q + pad);
        return 0;
    }
    *p = hint; return 0;
}
inline CUresult cuMemAddressFree(CUdeviceptr, size_t) { return 0; }
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) {
    if(std::getenv("MOCK_DEVICE_OOM")) { return 2; }
    *h = 1; return 0;
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return 0; }
inline CUresult cuMemMap(CUdeviceptr p, size_t n, size_t, CUmemGenericAllocationHandle, unsigned long long) {
    void* q = mmap(reinterpret_cast<void*>(p), n, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    return q == MAP_FAILED ? 1 : 0;
}
inline CUresult cuMemUnmap(CUdeviceptr p, size_t n) { munmap(reinterpret_cast<void*>(p), n); return 0; }
inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return 0; }
"""

_MOCK_RUNTIME = r"""
#pragma once
#include <cstdlib>
#include <cstring>
#include "cuda.h"
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaDevAttrHostNumaId = 134;
constexpr int cudaEnableDefault = 0;
enum cudaDriverEntryPointQueryResult { cudaDriverEntryPointSuccess = 0, cudaDriverEntryPointSymbolNotFound = 1 };
inline int cudaGetDevice(int* d) { *d = 0; return 0; }
inline int cudaDeviceGetAttribute(int* v, int, int) { *v = -1; return 0; }  // no NUMA node: no mbind
inline int cudaGetLastError() { return 0; }
#define FQ_ENTRY(name) if(!std::strcmp(symbol, #name)) { *fn = reinterpret_cast<void*>(&name); }
inline int cudaGetDriverEntryPointByVersion(const char* symbol, void** fn, unsigned, unsigned long long,
                                            cudaDriverEntryPointQueryResult* found) {
    *fn = nullptr;
    if(!std::getenv("MOCK_NO_VMM")) {
        FQ_ENTRY(cuMemGetAllocationGranularity) FQ_ENTRY(cuMemAddressReserve)
        FQ_ENTRY(cuMemAddressFree) FQ_ENTRY(cuMemCreate) FQ_ENTRY(cuMemRelease)
        FQ_ENTRY(cuMemMap) FQ_ENTRY(cuMemUnmap) FQ_ENTRY(cuMemSetAccess)
    }
    *found = *fn ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
    return 0;
}
"""

# Reserves 2 arrays of argv[1] bytes with argv[2] bytes of device budget, then
# prints the layout and checks the hooks.
_PROBE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" int fq_pooled_basis_reserve(size_t, int, size_t, char*, size_t);
extern "C" int fq_pooled_basis_plan(size_t, int, size_t, size_t*, int*, long long*, char*, size_t);
extern "C" void fq_pooled_basis_release();
extern "C" void fq_pooled_basis_counts(int*, int*);
extern "C" void fq_pooled_basis_layout(int, size_t*, size_t*);
extern "C" void* fq_primme_gpu_basis_take(size_t);
extern "C" int fq_primme_gpu_basis_give_back(void*);
extern "C" size_t fq_primme_gpu_basis_piece(const void*, size_t);
int main(int argc, char** argv) {
    const size_t bytes = std::strtoull(argv[1], nullptr, 10);
    const size_t budget = std::strtoull(argv[2], nullptr, 10);
    char why[512];
    size_t planned = 0;
    int node = 0;
    long long node_free = 0;
    const int plan = fq_pooled_basis_plan(bytes, 2, budget, &planned, &node, &node_free, why, sizeof(why));
    std::printf("plan=%d planned_host=%zu plan_node=%d plan_free=%lld\n", plan, planned, node, node_free);
    if(fq_pooled_basis_reserve(bytes, 2, budget, why, sizeof(why))) {
        std::printf("failed: %s\n", why);
        int reserved, taken;
        fq_pooled_basis_counts(&reserved, &taken);
        std::printf("reserved_after_failure=%d\n", reserved);
        return 1;
    }
    char* base[2];
    for(int i = 0; i < 2; i++) {
        size_t device, host;
        fq_pooled_basis_layout(i, &device, &host);
        base[i] = static_cast<char*>(fq_primme_gpu_basis_take(bytes));
        // both parts are mapped and adjacent: touch their first and last bytes
        base[i][0] = 1;
        if(device) { base[i][device - 1] = 1; }
        if(host) { base[i][device] = 1; }
        base[i][bytes - 1] = 1;
        std::printf("array%d device=%zu host=%zu\n", i, device, host);
        if(device && host) {
            char* seam = base[i] + device;
            std::printf("piece_before_seam=%zu piece_at_seam=%zu piece_in_device=%zu\n",
                        fq_primme_gpu_basis_piece(seam - 10, 100),
                        fq_primme_gpu_basis_piece(seam, 100),
                        fq_primme_gpu_basis_piece(base[i], device));
        }
    }
    std::printf("third_take=%p wrong_size=%p\n", fq_primme_gpu_basis_take(bytes),
                fq_primme_gpu_basis_take(bytes + 8));
    std::printf("give_back=%d other=%d\n", fq_primme_gpu_basis_give_back(base[0]),
                fq_primme_gpu_basis_give_back(base[0] + 8));
    std::printf("retake_same=%d\n", fq_primme_gpu_basis_take(bytes) == base[0]);
    int reserved, taken;
    fq_pooled_basis_counts(&reserved, &taken);
    std::printf("reserved=%d taken=%d\n", reserved, taken);
    fq_pooled_basis_release();
    fq_pooled_basis_counts(&reserved, &taken);
    std::printf("after_release=%d\n", reserved);
    return 0;
}
"""

_MIB = 1 << 20
_GIB = 1 << 30


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("A C++ compiler is required for the native pooled-basis checks")
    directory = tmp_path_factory.mktemp("pooled_basis")
    (directory / "cuda.h").write_text(_MOCK_CUDA)
    (directory / "cuda_runtime.h").write_text(_MOCK_RUNTIME)
    (directory / "main.cpp").write_text(_PROBE)
    source = Path(__file__).resolve().parents[1] / "gpu/eigensolver/pooled_basis.cpp"
    binary = directory / "probe"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-I",
            str(directory),
            str(source),
            str(directory / "main.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    return binary


def _run(binary, nbytes, budget, **env_extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MOCK_") and k != "FQ_PRIMME_POOLED_BASIS_LOG"
    }
    env.update(OMPI_COMM_WORLD_RANK="5", **env_extra)
    return subprocess.run(
        [str(binary), str(nbytes), str(budget)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _fields(text):
    out = {}
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            out.setdefault(key, []).append(value)
    return out


def test_device_head_and_host_tail_split_the_budget(probe):
    # Two arrays of 10 MiB + 8 bytes with 13 MiB of device budget: the budget is
    # rounded down to the 2 MiB granularity (12 MiB). The first array fits in
    # device memory whole (12 MiB, the size rounded up); the second gets no
    # device memory and lives in host memory.
    nbytes = 10 * _MIB + 8
    result = _run(probe, nbytes, 13 * _MIB)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    assert f["device"] == [str(12 * _MIB), "0"]
    assert f["host"] == ["0", str(nbytes)]


# An array that does not fit the budget whole gets a device part of whole GiB
# (cuMemAddressReserve honors an address only then) and a host part.
_SPLIT = (_GIB + 10 * _MIB, _GIB + 5 * _MIB)


def test_split_array_has_a_whole_gib_device_part(probe):
    result = _run(probe, *_SPLIT)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    # 1 GiB + 5 MiB of budget, less than the array: 1 GiB for the first array;
    # the 5 MiB left is too little for a second device part.
    assert f["device"] == [str(_GIB), "0"]
    assert f["host"] == [str(10 * _MIB), str(_SPLIT[0])]


def test_split_rule_stops_copies_at_the_seam(probe):
    result = _run(probe, *_SPLIT)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    assert f["piece_before_seam"] == ["10"]
    assert f["piece_at_seam"] == ["100"]
    assert f["piece_in_device"] == [str(_GIB)]


def test_hooks_hand_out_each_array_once_and_take_it_back(probe):
    result = _run(probe, 6 * _MIB, 0)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    assert f["device"] == ["0", "0"] and f["host"] == [str(6 * _MIB)] * 2
    assert f["third_take"] in (["(nil)"], ["0x0"])
    assert f["wrong_size"] in (["(nil)"], ["0x0"])
    assert f["give_back"] == ["1"] and f["other"] == ["0"]
    assert f["retake_same"] == ["1"]
    assert f["reserved"] == ["2"] and f["after_release"] == ["0"]


def test_device_only_arrays_when_the_budget_covers_them(probe):
    result = _run(probe, 3 * _MIB, 64 * _MIB)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    assert f["device"] == [str(4 * _MIB)] * 2 and f["host"] == ["0", "0"]


@pytest.mark.parametrize(
    "env, text",
    [
        (
            {"MOCK_DEVICE_OOM": "1"},
            "cuMemCreate of the device part failed with CUresult 2",
        ),
        (
            {"MOCK_IGNORE_HINT": "1"},
            "did not place the device part in front of the host part",
        ),
        ({"MOCK_NO_VMM": "1"}, "does not provide the virtual memory API"),
    ],
)
def test_failures_are_reported_and_leave_nothing_reserved(probe, env, text):
    result = _run(probe, *_SPLIT, **env)
    assert result.returncode == 1
    assert text in result.stdout
    assert "reserved_after_failure=0" in result.stdout


def test_layout_is_logged_only_when_asked(probe):
    quiet = _run(probe, *_SPLIT)
    assert quiet.stderr == ""
    loud = _run(probe, *_SPLIT, FQ_PRIMME_POOLED_BASIS_LOG="1")
    assert "PRIMME pooled basis: rank=5, device=0, array=0" in loud.stderr
    assert "array=1" in loud.stderr and "host_numa_node=-1" in loud.stderr


def test_plan_matches_the_reserved_layout_without_allocating(probe):
    result = _run(probe, *_SPLIT)
    assert result.returncode == 0, result.stdout + result.stderr
    f = _fields(result.stdout)
    assert f["plan"] == ["0"]
    assert int(f["planned_host"][0]) == sum(int(h) for h in f["host"])
    assert f["plan_node"] == ["-1"] and f["plan_free"] == ["-1"]  # mock: no NUMA node


def test_plan_reports_a_missing_driver_api(probe):
    result = _run(probe, *_SPLIT, MOCK_NO_VMM="1")
    assert "plan=1" in result.stdout
