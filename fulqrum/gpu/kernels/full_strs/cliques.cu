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

#include <cstddef>
#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "launch.hpp"

extern "C"
{

    std::size_t fs_clique_offsets_scratch_bytes(const std::int64_t num_cliques)
    {
        std::size_t bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr,
                                      bytes,
                                      static_cast<std::int32_t*>(nullptr),
                                      static_cast<std::int32_t*>(nullptr),
                                      static_cast<int>(num_cliques));
        return bytes;
    }
}
