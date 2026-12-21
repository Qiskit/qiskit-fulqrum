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

# distutils: language = c++
# cython: language_level=3


from libc.stdint cimport (
    int16_t,
    int32_t,
    int64_t,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)
from libcpp cimport bool
from libcpp.algorithm cimport sort as cpp_sort
from libcpp.utility cimport pair as cpp_pair
from libcpp.vector cimport vector

import numpy as np

from ...core.constants cimport width_t

cdef extern from *:
    int __builtin_popcountll(unsigned long long x) nogil
    int __builtin_ctzll(unsigned long long x) nogil
from ...core.qubit_operator cimport QubitOperator_t
from ...core.spmv cimport FulqrumSpMV


cdef extern from "../../core/src/sector_layout.hpp":
    cdef cppclass CheckLayout "SectorLayout":
        bool valid

    CheckLayout check_make_layout "make_sector_layout"(vector[uint8_t] sector_of) except +


cdef extern from "../../core/src/operator_tables.hpp":
    cdef enum class CheckTier "GroupTier"(uint8_t):
        generic
        cross_sector_double

    cdef enum class CheckReason "GenericReason"(uint8_t):
        forced
        no_sector_layout
        crosses_sectors
        mixed_own_factors
        double_with_other_factor
        cross_with_projector
        cross_sign_not_separable

    cdef cppclass CheckGroupData "GroupData":
        CheckTier tier
        CheckReason reason
        double complex cross_values[4]

    cdef cppclass CheckTables "OperatorTables":
        CheckTables()
        size_t num_groups()
        const CheckGroupData& group(size_t group)

    CheckTables check_build_tables "OperatorTables::build"(const QubitOperator_t& oper,
                                                           const size_t* group_ptrs,
                                                           const vector[vector[width_t]]& group_flips,
                                                           const CheckLayout& layout,
                                                           bool force_generic) except +


GENERIC_REASONS = {
    <int>CheckReason.forced: "forced",
    <int>CheckReason.no_sector_layout: "no_sector_layout",
    <int>CheckReason.crosses_sectors: "crosses_sectors",
    <int>CheckReason.mixed_own_factors: "mixed_own_factors",
    <int>CheckReason.double_with_other_factor: "double_with_other_factor",
    <int>CheckReason.cross_with_projector: "cross_with_projector",
    <int>CheckReason.cross_sign_not_separable: "cross_sign_not_separable",
}
TIER_GENERIC = <int>CheckTier.generic
TIER_CROSS = <int>CheckTier.cross_sector_double
DIRECTION_TOLERANCE = 1e-12


cdef CheckTables block_tables(FulqrumSpMV spmv, int num_alpha_qubits) except *:


    cdef int width = spmv.oper.width
    cdef int qubit
    cdef vector[uint8_t] sector_of
    if not 0 < num_alpha_qubits < width:
        raise ValueError(f"num_alpha_qubits must be in (0, {width}); got {num_alpha_qubits}")
    sector_of.resize(width, 0)
    for qubit in range(num_alpha_qubits, width):
        sector_of[qubit] = 1
    return check_build_tables(
        spmv.oper, &spmv.group_ptrs[0], spmv.group_offdiag_inds, check_make_layout(sector_of), False
    )


def block_tier_counts(FulqrumSpMV spmv, int num_alpha_qubits):


    cdef CheckTables tables
    cdef size_t group
    if spmv.oper.type != 2 or spmv.num_groups == 0:
        return {}
    tables = block_tables(spmv, num_alpha_qubits)
    counts = {}
    for group in range(tables.num_groups()):
        tier = <int>tables.group(group).tier
        counts[tier] = counts.get(tier, 0) + 1
    return counts


def cross_group_values(FulqrumSpMV spmv, int num_alpha_qubits):


    cdef CheckTables tables
    cdef CheckGroupData plan
    cdef size_t group
    cdef int pattern
    if spmv.oper.type != 2 or spmv.num_groups == 0:
        return {}
    tables = block_tables(spmv, num_alpha_qubits)
    values = {}
    for group in range(tables.num_groups()):
        plan = tables.group(group)
        if <int>plan.tier == TIER_CROSS:
            values[group] = [complex(plan.cross_values[pattern]) for pattern in range(4)]
    return values


def unsupported_groups(FulqrumSpMV spmv, int num_alpha_qubits, gpu_coefficients=None):


    cdef size_t group
    cdef int pattern
    cdef CheckTables tables
    cdef CheckGroupData plan
    cdef int tier
    if spmv.oper.type != 2 or spmv.num_groups == 0:
        return []
    tables = block_tables(spmv, num_alpha_qubits)
    found = []
    for group in range(tables.num_groups()):
        plan = tables.group(group)
        tier = <int>plan.tier
        if tier == TIER_GENERIC:
            reason = <int>plan.reason
            flips = list(spmv.group_offdiag_inds[group])
            found.append((group, flips, GENERIC_REASONS.get(reason, f"reason {reason}")))
            continue
        if tier != TIER_CROSS:
            continue
        v0_r = plan.cross_values[0].real
        v0_i = plan.cross_values[0].imag
        has_imag = (v0_i != 0.0)

        if not has_imag:
            scale = abs(v0_r)
        else:
            scale = 0.0
        for pattern in range(1, 4):
            vr = plan.cross_values[pattern].real
            vi = plan.cross_values[pattern].imag
            if vi != 0.0:
                has_imag = True
                break
            if abs(vr) > scale:
                scale = abs(vr)
        if has_imag:
            flips = list(spmv.group_offdiag_inds[group])
            found.append((group, flips, "complex_cross_value"))
            continue
        tol = DIRECTION_TOLERANCE * scale
        dir_dep = False
        for pattern in range(1, 4):
            if abs(plan.cross_values[pattern].real - v0_r) > tol:
                dir_dep = True
                break
        if dir_dep:
            flips = list(spmv.group_offdiag_inds[group])
            found.append((group, flips, "direction_dependent_cross_value"))
            continue
        if gpu_coefficients is None:
            continue
        expected = abs(float(gpu_coefficients[group]))
        if abs(expected - scale) > DIRECTION_TOLERANCE * max(expected, scale):
            flips = list(spmv.group_offdiag_inds[group])
            found.append((group, flips, "gpu_coefficient_mismatch"))
    return found


cdef inline void _sort2(int64_t* a) noexcept nogil:
    cdef int64_t tmp

    if a[0] > a[1]:
        tmp = a[0]
        a[0] = a[1]
        a[1] = tmp


cdef inline void _sort4(int64_t* a) noexcept nogil:
    cdef int64_t tmp

    if a[0] > a[1]:
        tmp = a[0]
        a[0] = a[1]
        a[1] = tmp

    if a[2] > a[3]:
        tmp = a[2]
        a[2] = a[3]
        a[3] = tmp

    if a[0] > a[2]:
        tmp = a[0]
        a[0] = a[2]
        a[2] = tmp

    if a[1] > a[3]:
        tmp = a[1]
        a[1] = a[3]
        a[3] = tmp

    if a[1] > a[2]:
        tmp = a[1]
        a[1] = a[2]
        a[2] = tmp


cdef list _pack_unique_masks(vector[cpp_pair[uint64_t, uint32_t]]& entries, int count):
    cdef size_t n = entries.size()
    cdef size_t i, unique_n = 0
    cdef uint64_t prev = 0
    cdef uint32_t packed

    if n == 0:
        return []

    with nogil:
        cpp_sort(entries.begin(), entries.end())

        for i in range(n):
            if i == 0 or entries[i].first != prev:
                entries[unique_n] = entries[i]
                prev = entries[i].first
                unique_n += 1

        entries.resize(unique_n)

    masks_arr = np.empty(unique_n, dtype=np.uint64)
    cdef uint64_t[:] masks_mv = masks_arr

    with nogil:
        for i in range(unique_n):
            masks_mv[i] = entries[i].first

    cdef list out = [None] * unique_n

    if count == 2:
        for i in range(unique_n):
            packed = entries[i].second
            out[i] = (
                masks_arr[i],
                (<int>(packed & 0xFF), <int>((packed >> 8) & 0xFF)),
            )
    else:
        for i in range(unique_n):
            packed = entries[i].second
            out[i] = (
                masks_arr[i],
                (
                    <int>(packed & 0xFF),
                    <int>((packed >> 8) & 0xFF),
                    <int>((packed >> 16) & 0xFF),
                    <int>((packed >> 24) & 0xFF),
                ),
            )

    return out


def fast_group_flip_masks(grp_offdiag_inds, grp_offdiag_sizes, int num_alpha):
    sizes_arr = np.ascontiguousarray(grp_offdiag_sizes, dtype=np.int32).ravel()
    inds_arr = np.ascontiguousarray(grp_offdiag_inds, dtype=np.int64)

    if inds_arr.ndim != 2 or sizes_arr.shape[0] == 0:
        return {"alpha2": [], "alpha4": [], "beta2": [], "beta4": []}

    cdef const int32_t[:] sizes = sizes_arr
    cdef const int64_t[:, :] inds = inds_arr
    cdef Py_ssize_t n_groups = sizes.shape[0]
    cdef Py_ssize_t width = inds.shape[1]
    cdef Py_ssize_t g
    cdef int32_t sz
    cdef int k, na, nb
    cdef int64_t idx
    cdef int64_t ap[4]
    cdef int64_t bp[4]
    cdef uint64_t mask
    cdef uint32_t packed
    cdef vector[cpp_pair[uint64_t, uint32_t]] a2, a4, b2, b4

    with nogil:
        for g in range(n_groups):
            sz = sizes[g]

            if sz == 2 and width >= 2:
                na = 0
                nb = 0

                for k in range(2):
                    idx = inds[g, k]

                    if idx < num_alpha:
                        ap[na] = idx
                        na += 1
                    else:
                        bp[nb] = idx - num_alpha
                        nb += 1

                if na == 2:
                    _sort2(ap)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>ap[0]))
                        | ((<uint64_t>1) << (<uint64_t>ap[1]))
                    )
                    packed = (
                        (<uint32_t>(ap[0] & 0xFF))
                        | ((<uint32_t>(ap[1] & 0xFF)) << 8)
                    )
                    a2.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))
                elif nb == 2:
                    _sort2(bp)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>bp[0]))
                        | ((<uint64_t>1) << (<uint64_t>bp[1]))
                    )
                    packed = (
                        (<uint32_t>(bp[0] & 0xFF))
                        | ((<uint32_t>(bp[1] & 0xFF)) << 8)
                    )
                    b2.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))
            elif sz == 4 and width >= 4:
                na = 0
                nb = 0

                for k in range(4):
                    idx = inds[g, k]

                    if idx < num_alpha:
                        ap[na] = idx
                        na += 1
                    else:
                        bp[nb] = idx - num_alpha
                        nb += 1

                if na == 4:
                    _sort4(ap)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>ap[0]))
                        | ((<uint64_t>1) << (<uint64_t>ap[1]))
                        | ((<uint64_t>1) << (<uint64_t>ap[2]))
                        | ((<uint64_t>1) << (<uint64_t>ap[3]))
                    )
                    packed = (
                        (<uint32_t>(ap[0] & 0xFF))
                        | ((<uint32_t>(ap[1] & 0xFF)) << 8)
                        | ((<uint32_t>(ap[2] & 0xFF)) << 16)
                        | ((<uint32_t>(ap[3] & 0xFF)) << 24)
                    )
                    a4.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))
                elif nb == 4:
                    _sort4(bp)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>bp[0]))
                        | ((<uint64_t>1) << (<uint64_t>bp[1]))
                        | ((<uint64_t>1) << (<uint64_t>bp[2]))
                        | ((<uint64_t>1) << (<uint64_t>bp[3]))
                    )
                    packed = (
                        (<uint32_t>(bp[0] & 0xFF))
                        | ((<uint32_t>(bp[1] & 0xFF)) << 8)
                        | ((<uint32_t>(bp[2] & 0xFF)) << 16)
                        | ((<uint32_t>(bp[3] & 0xFF)) << 24)
                    )
                    b4.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))
                elif na == 2 and nb == 2:
                    _sort2(ap)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>ap[0]))
                        | ((<uint64_t>1) << (<uint64_t>ap[1]))
                    )
                    packed = (
                        (<uint32_t>(ap[0] & 0xFF))
                        | ((<uint32_t>(ap[1] & 0xFF)) << 8)
                    )
                    a2.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))

                    _sort2(bp)
                    mask = (
                        ((<uint64_t>1) << (<uint64_t>bp[0]))
                        | ((<uint64_t>1) << (<uint64_t>bp[1]))
                    )
                    packed = (
                        (<uint32_t>(bp[0] & 0xFF))
                        | ((<uint32_t>(bp[1] & 0xFF)) << 8)
                    )
                    b2.push_back(cpp_pair[uint64_t, uint32_t](mask, packed))

    return {
        "alpha2": _pack_unique_masks(a2, 2),
        "alpha4": _pack_unique_masks(a4, 4),
        "beta2": _pack_unique_masks(b2, 2),
        "beta4": _pack_unique_masks(b4, 4),
    }


def fast_assert_aaaa_bbbb_proj_invariance(
    grp_ladder_ptrs,
    int ladder_offset,
    grp_offdiag_inds,
    grp_offdiag_sizes,
    int num_groups,
    int num_alpha,
    term_num_proj,
    term_proj_inds,
):
    proj_arr = np.ascontiguousarray(term_proj_inds, dtype=np.int32)

    if proj_arr.size == 0 or num_groups <= 0 or ladder_offset <= 1:
        return

    if proj_arr.ndim == 1:
        proj_arr = proj_arr.reshape(-1, 1)

    lptrs_arr = np.ascontiguousarray(grp_ladder_ptrs, dtype=np.int64).ravel()
    num_proj_arr = np.ascontiguousarray(term_num_proj, dtype=np.int32).ravel()
    sizes_arr = np.ascontiguousarray(grp_offdiag_sizes, dtype=np.int32).ravel()
    oi_arr = np.ascontiguousarray(grp_offdiag_inds, dtype=np.int64)
    cdef bint has_oi4 = oi_arr.ndim == 2 and oi_arr.shape[1] >= 4

    if not has_oi4:
        oi_arr = np.zeros((max(num_groups, 1), 4), dtype=np.int64)

    cdef const int64_t[:] lptrs = lptrs_arr
    cdef const int32_t[:] nproj = num_proj_arr
    cdef const int32_t[:, :] proj = proj_arr
    cdef const int32_t[:] sizes = sizes_arr
    cdef const int64_t[:, :] oi = oi_arr
    cdef Py_ssize_t proj_cols = proj.shape[1]
    cdef int g, k, na, low, high, npj, pos, lim
    cdef int64_t t, t0, t1
    cdef int bad_g = -1, bad_pos = -1, bad_low = 0, bad_high = 0, bad_is_a = 0
    cdef int64_t bad_t = -1

    with nogil:
        for g in range(num_groups):
            if sizes[g] != 4:
                continue

            na = 0

            if has_oi4:
                for k in range(4):
                    if oi[g, k] < num_alpha:
                        na += 1

            if na == 4:
                low = num_alpha
                high = 1 << 30
            elif na == 0:
                low = 0
                high = num_alpha
            else:
                continue

            t0 = lptrs[g * ladder_offset]
            t1 = lptrs[g * ladder_offset + ladder_offset - 1]

            for t in range(t0, t1):
                npj = nproj[t]

                if npj <= 0:
                    continue

                if npj < proj_cols:
                    lim = npj
                else:
                    lim = <int>proj_cols

                for k in range(lim):
                    pos = proj[t, k]

                    if low <= pos < high:
                        bad_g = g
                        bad_t = t
                        bad_pos = pos
                        bad_low = low
                        bad_high = high

                        if na == 4:
                            bad_is_a = 1
                        else:
                            bad_is_a = 0

                        break

                if bad_g >= 0:
                    break

            if bad_g >= 0:
                break

    if bad_g >= 0:
        if bad_is_a:
            arm_name = "aaaa"
        else:
            arm_name = "bbbb"

        raise AssertionError(
            f"base cache invariance violated: {arm_name} group "
            f"g={bad_g} term t={bad_t} has proj_ind={bad_pos} in the "
            f"forbidden range [{bad_low}, {bad_high}). The aaaa and bbbb caches "
            "cannot hold this operator; use the CPU operator."
        )


def fast_assert_aa_bb_factor_cache_invariance(
    grp_ladder_ptrs,
    int ladder_offset,
    grp_offdiag_inds,
    grp_offdiag_sizes,
    int num_groups,
    int num_alpha,
    term_num_proj,
    term_proj_inds,
    term_num_ops,
    term_inds,
):
    if num_groups <= 0 or ladder_offset <= 1:
        return

    proj_arr = np.ascontiguousarray(term_proj_inds, dtype=np.int32)
    inds_arr = np.ascontiguousarray(term_inds, dtype=np.int32)

    if proj_arr.size == 0 and inds_arr.size == 0:
        return

    if proj_arr.ndim == 1:
        proj_arr = proj_arr.reshape(-1, 1)

    if inds_arr.ndim == 1:
        inds_arr = inds_arr.reshape(-1, 1)

    cdef bint has_proj = proj_arr.size > 0
    cdef bint has_inds = inds_arr.size > 0

    if not has_proj:
        proj_arr = np.zeros((1, 1), dtype=np.int32)

    if not has_inds:
        inds_arr = np.zeros((1, 1), dtype=np.int32)

    lptrs_arr = np.ascontiguousarray(grp_ladder_ptrs, dtype=np.int64).ravel()
    num_proj_arr = np.ascontiguousarray(term_num_proj, dtype=np.int32).ravel()
    num_ops_arr = np.ascontiguousarray(term_num_ops, dtype=np.int32).ravel()
    sizes_arr = np.ascontiguousarray(grp_offdiag_sizes, dtype=np.int32).ravel()
    oi_arr = np.ascontiguousarray(grp_offdiag_inds, dtype=np.int64)
    cdef bint has_oi2 = oi_arr.ndim == 2 and oi_arr.shape[1] >= 2

    if not has_oi2:
        oi_arr = np.zeros((max(num_groups, 1), 2), dtype=np.int64)

    cdef const int64_t[:] lptrs = lptrs_arr
    cdef const int32_t[:] nproj = num_proj_arr
    cdef const int32_t[:] nops = num_ops_arr
    cdef const int32_t[:, :] proj = proj_arr
    cdef const int32_t[:, :] inds = inds_arr
    cdef const int32_t[:] sizes = sizes_arr
    cdef const int64_t[:, :] oi = oi_arr
    cdef Py_ssize_t proj_rows = proj.shape[0]
    cdef Py_ssize_t proj_cols = proj.shape[1]
    cdef Py_ssize_t inds_rows = inds.shape[0]
    cdef Py_ssize_t inds_cols = inds.shape[1]

    cdef int g, k, na, low, high, lim, pos, first_bit
    cdef int64_t t, t0, t1
    cdef int bad_g = -1, bad_low = 0, bad_high = 0, bad_is_a = 0
    cdef int64_t bad_t = -1

    with nogil:
        for g in range(num_groups):
            if sizes[g] != 2:
                continue

            na = 0

            if has_oi2:
                for k in range(2):
                    if oi[g, k] < num_alpha:
                        na += 1

            if na == 2:
                low = num_alpha
                high = 1 << 30
            elif na == 0:
                low = 0
                high = num_alpha
            else:
                continue

            t0 = lptrs[g * ladder_offset]
            t1 = lptrs[g * ladder_offset + ladder_offset - 1]

            for t in range(t0, t1):
                first_bit = -1

                if has_proj and t < proj_rows:
                    lim = nproj[t]

                    if lim > proj_cols:
                        lim = <int>proj_cols

                    for k in range(lim):
                        pos = proj[t, k]

                        if low <= pos < high:
                            if first_bit < 0:
                                first_bit = pos
                            elif pos != first_bit:
                                bad_g = g
                                bad_t = t
                                bad_low = low
                                bad_high = high

                                if na == 2:
                                    bad_is_a = 1
                                else:
                                    bad_is_a = 0

                                break

                    if bad_g >= 0:
                        break

                if has_inds and t < inds_rows:
                    lim = nops[t]

                    if lim > inds_cols:
                        lim = <int>inds_cols

                    for k in range(lim):
                        pos = inds[t, k]

                        if low <= pos < high:
                            if first_bit < 0:
                                first_bit = pos
                            elif pos != first_bit:
                                bad_g = g
                                bad_t = t
                                bad_low = low
                                bad_high = high

                                if na == 2:
                                    bad_is_a = 1
                                else:
                                    bad_is_a = 0

                                break

                    if bad_g >= 0:
                        break

            if bad_g >= 0:
                break

    if bad_g >= 0:
        bits = set()

        if has_proj and bad_t < proj_rows:
            for k in range(min(int(num_proj_arr[bad_t]), int(proj_cols))):
                p_ = int(proj_arr[bad_t, k])

                if bad_low <= p_ < bad_high:
                    bits.add(p_)

        if has_inds and bad_t < inds_rows:
            for k in range(min(int(num_ops_arr[bad_t]), int(inds_cols))):
                p_ = int(inds_arr[bad_t, k])

                if bad_low <= p_ < bad_high:
                    bits.add(p_)

        bits_sorted = sorted(bits)

        if bad_is_a:
            arm_name = "aa"
        else:
            arm_name = "bb"

        raise AssertionError(
            f"factor cache invariance violated: {arm_name} group g={bad_g} "
            f"term t={bad_t} touches {len(bits_sorted)} distinct cross-spin "
            f"bits {bits_sorted} (max allowed: 1)."
        )


cdef inline uint64_t _mix64(uint64_t x) noexcept nogil:
    x = (x ^ (x >> 30)) * <uint64_t>0xbf58476d1ce4e5b9ULL
    x = (x ^ (x >> 27)) * <uint64_t>0x94d049bb133111ebULL
    return x ^ (x >> 31)


cdef inline int16_t _below_parity_u64(uint64_t bits, int orb) noexcept nogil:
    cdef uint64_t mask

    if orb < 64:
        mask = ((<uint64_t>1) << (<uint64_t>orb)) - 1
    else:
        mask = ~(<uint64_t>0)

    if __builtin_popcountll(bits & mask) & 1:
        return -1

    return 1


cdef inline uint64_t _pack_member_u64(
    int32_t row, int orb, int16_t phase, uint64_t flag
) noexcept nogil:
    return (
        (<uint64_t>(<uint32_t>row))
        | ((<uint64_t>(<uint32_t>orb)) << 32)
        | flag
        | ((<uint64_t>(<uint16_t>phase)) << 48)
    )


def fast_parent_plans_u64(
    alpha_arr,
    off_arr,
    lengths_arr,
    pack_arr,
    int num_alpha,
    int min_parent,
    kinds,
):
    """Fast O(E) C++ parent_plans for 1-word (uint64) alpha strings."""
    cdef uint64_t EMPTY = <uint64_t>0xFFFFFFFFFFFFFFFFULL
    cdef uint64_t INTERSECTION_FLAG = (<uint64_t>1) << 47

    alpha_u64 = np.ascontiguousarray(alpha_arr, dtype=np.uint64)
    off_i64 = np.ascontiguousarray(off_arr, dtype=np.int64)
    len_i64 = np.ascontiguousarray(lengths_arr, dtype=np.int64)
    pack_u64 = np.ascontiguousarray(pack_arr, dtype=np.uint64)

    cdef Py_ssize_t n_alpha = alpha_u64.shape[0]
    cdef Py_ssize_t n_len = len_i64.shape[0]
    cdef Py_ssize_t n_off = off_i64.shape[0]
    cdef Py_ssize_t n_pack = pack_u64.shape[0]

    cdef const uint64_t[:] alpha = alpha_u64
    cdef const int64_t[:] off = off_i64
    cdef const int64_t[:] lengths = len_i64
    cdef const uint64_t[:] pack = pack_u64

    # Validate alpha fits num_alpha, is unique, and has fixed popcount
    cdef uint64_t fits_mask

    if num_alpha == 64:
        fits_mask = ~(<uint64_t>0)
    else:
        fits_mask = ((<uint64_t>1) << (<uint64_t>num_alpha)) - 1

    cdef Py_ssize_t i, j_idx, n_slices = (n_len + 31) // 32
    cdef int pop0 = -1, pc
    cdef bint bad_fits = False, bad_pop = False, bad_unique = False, bad_sell = False
    cdef vector[uint64_t] alpha_sorted
    cdef int64_t total_edges = 0
    cdef int64_t slice_max, expected_off = 0, r_len

    with nogil:
        alpha_sorted.resize(n_alpha)

        for i in range(n_alpha):
            if (alpha[i] & ~fits_mask) != 0:
                bad_fits = True
                break

            alpha_sorted[i] = alpha[i]
            pc = __builtin_popcountll(alpha[i])

            if pop0 < 0:
                pop0 = pc
            elif pc != pop0:
                bad_pop = True

        if not bad_fits and n_alpha > 1:
            cpp_sort(alpha_sorted.begin(), alpha_sorted.end())

            for i in range(1, n_alpha):
                if alpha_sorted[i] == alpha_sorted[i - 1]:
                    bad_unique = True
                    break

        if n_off != n_slices + 1 or off[0] != 0 or off[n_off - 1] != n_pack:
            bad_sell = True
        else:
            for i in range(n_slices):
                slice_max = 0

                for j_idx in range(32):
                    if i * 32 + j_idx < n_len:
                        r_len = lengths[i * 32 + j_idx]
                        total_edges += r_len

                        if r_len > slice_max:
                            slice_max = r_len

                expected_off += slice_max * 32

                if off[i + 1] != expected_off:
                    bad_sell = True
                    break

    if bad_fits or bad_unique:
        raise ValueError("alpha strings must be unique and fit num_alpha")

    if bad_pop:
        raise ValueError("parent replay requires fixed alpha electron count")

    if bad_sell:
        raise ValueError("offsets do not describe the supplied C=32 SELL payload")

    if n_alpha != n_len:
        raise ValueError("alpha strings must match SELL output rows (self-alpha only)")

    # Unpack SELL and validate all edges once (kind-independent prepare)
    cdef int64_t max_pid = (<int64_t>num_alpha) * (<int64_t>(num_alpha - 1)) // 2
    cdef vector[int32_t] all_rows
    cdef vector[uint64_t] all_words
    cdef vector[int64_t] live_idx
    cdef vector[int32_t] live_r, live_j
    cdef vector[uint8_t] live_p, live_q
    cdef vector[int16_t] live_sign
    cdef vector[uint64_t] live_union
    cdef vector[int32_t] row_cols

    cdef int err_code = 0  # 1=pid, 2=non-self, 3=dup, 4=not-single, 5=pid-mismatch
    cdef int64_t e_pos = 0, slot, pid_val, exp_pid
    cdef int32_t r_i, col_i, p_orb, q_orb, lo_orb, hi_orb
    cdef uint64_t w_val, ar, aj, u_val, rem_r, rem_j
    cdef Py_ssize_t k, rc_n

    with nogil:
        all_rows.resize(total_edges)
        all_words.resize(total_edges)
        live_idx.reserve(total_edges)
        live_r.reserve(total_edges)
        live_j.reserve(total_edges)
        live_p.reserve(total_edges)
        live_q.reserve(total_edges)
        live_sign.reserve(total_edges)
        live_union.reserve(total_edges)

        for r_i in range(<int32_t>n_len):
            r_len = lengths[r_i]
            row_cols.clear()

            for k in range(r_len):
                slot = off[r_i >> 5] + (k << 5) + (r_i & 31)
                w_val = pack[slot]
                all_rows[e_pos] = r_i
                all_words[e_pos] = w_val
                pid_val = <int64_t>((w_val >> 32) & <uint64_t>0xFFFF)

                if pid_val >= max_pid:
                    err_code = 1
                    break

                col_i = <int32_t>(<uint32_t>(w_val & <uint64_t>0xFFFFFFFF))

                if col_i >= 0:
                    if col_i >= n_alpha or r_i == col_i:
                        err_code = 2
                        break

                    row_cols.push_back(col_i)
                    ar = alpha[r_i]
                    aj = alpha[col_i]
                    u_val = ar | aj
                    rem_r = u_val ^ ar
                    rem_j = u_val ^ aj

                    if (
                        __builtin_popcountll(rem_r) != 1
                        or __builtin_popcountll(rem_j) != 1
                    ):
                        err_code = 4
                        break

                    p_orb = __builtin_ctzll(rem_r)
                    q_orb = __builtin_ctzll(rem_j)

                    if p_orb < q_orb:
                        lo_orb = p_orb
                        hi_orb = q_orb
                    else:
                        lo_orb = q_orb
                        hi_orb = p_orb

                    exp_pid = (
                        (<int64_t>lo_orb)
                        * (2 * (<int64_t>num_alpha) - (<int64_t>lo_orb) - 1)
                        // 2
                        + (<int64_t>hi_orb)
                        - (<int64_t>lo_orb)
                        - 1
                    )

                    if pid_val != exp_pid:
                        err_code = 5
                        break

                    live_idx.push_back(e_pos)
                    live_r.push_back(r_i)
                    live_j.push_back(col_i)
                    live_p.push_back(<uint8_t>p_orb)
                    live_q.push_back(<uint8_t>q_orb)
                    live_sign.push_back(<int16_t>(<uint16_t>(w_val >> 48)))
                    live_union.push_back(u_val)

                e_pos += 1

            if err_code != 0:
                break

            rc_n = row_cols.size()

            if rc_n > 1:
                cpp_sort(row_cols.begin(), row_cols.end())

                for k in range(1, rc_n):
                    if row_cols[k] == row_cols[k - 1]:
                        err_code = 3
                        break

                if err_code != 0:
                    break

    if err_code == 1:
        raise ValueError("packed alpha pair ID outside G")

    if err_code == 2:
        raise ValueError("non-self or diagonal alpha edge in self-alpha graph")

    if err_code == 3:
        raise ValueError("duplicate directed alpha edges are not supported")

    if err_code == 4:
        raise ValueError("alpha edge is not a single excitation")

    if err_code == 5:
        raise ValueError(
            "alpha strings disagree with packed orbital-pair IDs or signs"
        )

    cdef Py_ssize_t n_live = live_idx.size()
    cdef list results = []

    cdef bint is_inter
    cdef uint64_t p_key, flag, mask_bits, old_cap, new_cap, hmask, hslot, hk
    cdef int32_t gid, n_parents, n_chosen, og, c_cnt, slot_r, slot_j
    cdef int16_t tr, tj, exp_sign, ph_r, ph_j
    cdef int orb_r, orb_j
    cdef int64_t selected_edges, total_members, res_edges, cur_off
    cdef double work_sum, ew_sum, c_d, edge_weighted_size
    cdef int min_sz, max_sz, electron_count

    cdef vector[uint64_t] ht_keys, new_ht_keys
    cdef vector[int32_t] ht_gids, new_ht_gids
    cdef vector[uint64_t] parent_keys, parent_orb_masks
    cdef vector[uint32_t] parent_edge_counts
    cdef vector[int32_t] edge_gid, out_gid_of
    cdef vector[cpp_pair[uint64_t, int32_t]] chosen_list
    cdef vector[uint8_t] selected_all
    cdef vector[int32_t] res_lengths
    cdef vector[int64_t] res_row_pos
    cdef int32_t[:] parent_ptr_mv
    cdef uint64_t[:] members_mv
    cdef int64_t[:] roff_mv
    cdef int32_t[:] rlen_mv
    cdef uint64_t[:] rpack_mv

    for kind in kinds:
        is_inter = kind == "intersection"

        if is_inter:
            flag = INTERSECTION_FLAG
        else:
            flag = 0

        err_code = 0

        with nogil:
            parent_keys.clear()
            parent_orb_masks.clear()
            parent_edge_counts.clear()
            edge_gid.resize(n_live)

            old_cap = 16

            while old_cap < (<uint64_t>n_live) // 2 + 16:
                old_cap <<= 1

            ht_keys.assign(old_cap, EMPTY)
            ht_gids.assign(old_cap, -1)
            hmask = old_cap - 1
            n_parents = 0

            for i in range(n_live):
                r_i = live_r[i]
                col_i = live_j[i]
                p_orb = live_p[i]
                q_orb = live_q[i]

                if not is_inter:
                    p_key = live_union[i]
                    tr = _below_parity_u64(p_key, p_orb)
                    tj = _below_parity_u64(p_key, q_orb)
                    exp_sign = -tr * tj
                    orb_r = p_orb
                    orb_j = q_orb
                else:
                    p_key = alpha[r_i] & alpha[col_i]
                    tr = _below_parity_u64(p_key, q_orb)
                    tj = _below_parity_u64(p_key, p_orb)
                    exp_sign = tr * tj
                    orb_r = q_orb
                    orb_j = p_orb

                if live_sign[i] != exp_sign:
                    err_code = 5
                    break

                # Grow hash table if load > 50%
                if (<uint64_t>(n_parents + 1)) * 2 >= old_cap:
                    new_cap = old_cap << 1
                    new_ht_keys.assign(new_cap, EMPTY)
                    new_ht_gids.assign(new_cap, -1)
                    hmask = new_cap - 1

                    for j_idx in range(<Py_ssize_t>old_cap):
                        hk = ht_keys[j_idx]

                        if hk != EMPTY:
                            hslot = _mix64(hk) & hmask

                            while new_ht_keys[hslot] != EMPTY:
                                hslot = (hslot + 1) & hmask

                            new_ht_keys[hslot] = hk
                            new_ht_gids[hslot] = ht_gids[j_idx]

                    ht_keys.swap(new_ht_keys)
                    ht_gids.swap(new_ht_gids)
                    old_cap = new_cap

                hslot = _mix64(p_key) & hmask

                while True:
                    hk = ht_keys[hslot]

                    if hk == p_key:
                        gid = ht_gids[hslot]
                        break

                    if hk == EMPTY:
                        gid = n_parents
                        n_parents += 1
                        ht_keys[hslot] = p_key
                        ht_gids[hslot] = gid
                        parent_keys.push_back(p_key)
                        parent_edge_counts.push_back(0)
                        parent_orb_masks.push_back(0)
                        break

                    hslot = (hslot + 1) & hmask

                edge_gid[i] = gid
                parent_edge_counts[gid] += 1
                parent_orb_masks[gid] |= (
                    ((<uint64_t>1) << (<uint64_t>orb_r))
                    | ((<uint64_t>1) << (<uint64_t>orb_j))
                )

            if err_code == 0:
                chosen_list.clear()

                for gid in range(n_parents):
                    c_cnt = __builtin_popcountll(parent_orb_masks[gid])

                    if (
                        c_cnt >= min_parent
                        and c_cnt <= 32
                        and parent_edge_counts[gid] == <uint32_t>(c_cnt * (c_cnt - 1))
                    ):
                        chosen_list.push_back(
                            cpp_pair[uint64_t, int32_t](parent_keys[gid], gid)
                        )

                cpp_sort(chosen_list.begin(), chosen_list.end())

                n_chosen = <int32_t>chosen_list.size()
                out_gid_of.assign(n_parents, -1)
                total_members = 0
                work_sum = 0.0
                ew_sum = 0.0
                min_sz = 0
                max_sz = 0

                for og in range(n_chosen):
                    gid = chosen_list[og].second
                    out_gid_of[gid] = og
                    c_cnt = __builtin_popcountll(parent_orb_masks[gid])
                    total_members += c_cnt
                    c_d = <double>c_cnt
                    work_sum += c_d * (c_d - 1.0)
                    ew_sum += c_d * (c_d - 1.0) * c_d

                    if og == 0 or c_cnt < min_sz:
                        min_sz = c_cnt

                    if c_cnt > max_sz:
                        max_sz = c_cnt

        if err_code == 5:
            raise ValueError(
                "alpha strings disagree with packed orbital-pair IDs or signs"
            )

        if total_edges > 0 and total_members > 2147483647:
            raise OverflowError("parent memberships exceed int32")

        parent_ptr_arr = np.empty(n_chosen + 1, dtype=np.int32)
        members_arr = np.empty(total_members, dtype=np.uint64)
        parent_ptr_mv = parent_ptr_arr
        members_mv = members_arr

        with nogil:
            parent_ptr_mv[0] = 0

            for og in range(n_chosen):
                gid = chosen_list[og].second
                c_cnt = __builtin_popcountll(parent_orb_masks[gid])
                parent_ptr_mv[og + 1] = parent_ptr_mv[og] + c_cnt

            selected_all.assign(total_edges, 0)
            selected_edges = 0

            for i in range(n_live):
                gid = edge_gid[i]
                og = out_gid_of[gid]

                if og < 0:
                    continue

                selected_all[live_idx[i]] = 1
                selected_edges += 1
                r_i = live_r[i]
                col_i = live_j[i]

                if not is_inter:
                    orb_r = live_p[i]
                    orb_j = live_q[i]
                else:
                    orb_r = live_q[i]
                    orb_j = live_p[i]

                p_key = parent_keys[gid]
                mask_bits = parent_orb_masks[gid]
                slot_r = __builtin_popcountll(
                    mask_bits & (((<uint64_t>1) << (<uint64_t>orb_r)) - 1)
                )
                slot_j = __builtin_popcountll(
                    mask_bits & (((<uint64_t>1) << (<uint64_t>orb_j)) - 1)
                )
                ph_r = _below_parity_u64(p_key, orb_r)
                ph_j = _below_parity_u64(p_key, orb_j)
                members_mv[parent_ptr_mv[og] + slot_r] = _pack_member_u64(
                    r_i, orb_r, ph_r, flag
                )
                members_mv[parent_ptr_mv[og] + slot_j] = _pack_member_u64(
                    col_i, orb_j, ph_j, flag
                )

            # Build residual SELL in one pass (all_rows is already sorted by row)
            res_lengths.assign(n_alpha, 0)
            res_edges = 0

            for i in range(total_edges):
                if not selected_all[i]:
                    res_lengths[all_rows[i]] += 1
                    res_edges += 1

        roff_arr = np.empty(n_slices + 1, dtype=np.int64)
        rlen_arr = np.empty(n_alpha, dtype=np.int32)
        roff_mv = roff_arr
        rlen_mv = rlen_arr

        with nogil:
            for i in range(n_alpha):
                rlen_mv[i] = res_lengths[i]

            roff_mv[0] = 0
            cur_off = 0

            for i in range(n_slices):
                slice_max = 0

                for j_idx in range(32):
                    if i * 32 + j_idx < n_alpha:
                        if res_lengths[i * 32 + j_idx] > slice_max:
                            slice_max = res_lengths[i * 32 + j_idx]

                cur_off += slice_max * 32
                roff_mv[i + 1] = cur_off

        rpack_arr = np.zeros(cur_off, dtype=np.uint64)
        rpack_mv = rpack_arr

        with nogil:
            res_row_pos.assign(n_alpha, 0)

            for i in range(total_edges):
                if not selected_all[i]:
                    r_i = all_rows[i]
                    k = res_row_pos[r_i]
                    res_row_pos[r_i] = k + 1
                    slot = roff_mv[r_i >> 5] + (k << 5) + (r_i & 31)
                    rpack_mv[slot] = all_words[i]

        if pop0 >= 0:
            electron_count = pop0
        else:
            electron_count = 0

        if work_sum > 0.0:
            edge_weighted_size = ew_sum / work_sum
        else:
            edge_weighted_size = 0.0

        results.append(
            dict(
                parent_ptr=parent_ptr_arr,
                members=members_arr,
                residual_off=roff_arr,
                residual_lengths=rlen_arr,
                residual_pack=rpack_arr,
                stats=dict(
                    parents=int(n_chosen),
                    members=int(total_members),
                    original_edges=int(total_edges),
                    selected_edges=int(selected_edges),
                    residual_edges=int(res_edges),
                    min_size=int(min_sz),
                    max_size=int(max_sz),
                    min_parent=int(min_parent),
                    electron_count=int(electron_count),
                    kind=kind,
                    edge_weighted_size=edge_weighted_size,
                ),
            )
        )

    return results
