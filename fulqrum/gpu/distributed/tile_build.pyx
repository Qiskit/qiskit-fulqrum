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


import cython
cimport cython

import numpy as np
cimport numpy as np

from cython.parallel cimport prange
from libc.math cimport isnan
from openmp cimport omp_get_max_threads


cdef extern from "../../core/src/checked_size.hpp":
    size_t checked_multiply(size_t, size_t) except +
    size_t checked_add(size_t, size_t) except +
    I checked_index[I](size_t) except +


cdef extern from "../../core/src/key_words.hpp":
    size_t power_of_two_at_least(size_t) except +


cdef extern from *:
    int __builtin_popcountll(unsigned long long x) nogil
    int __builtin_ctzll(unsigned long long x) nogil


DEF _EMPTY = 0xFFFFFFFFFFFFFFFF


@cython.boundscheck(False)
@cython.wraparound(False)
def host_diagonal_argmin(const double[::1] diagonal):
    """Find the first minimum in tile order, propagating NaNs like NumPy."""
    cdef Py_ssize_t count = diagonal.shape[0]
    if not count:
        raise ValueError("cannot minimize an empty diagonal")

    cdef Py_ssize_t width = max(16384, (count - 1) // omp_get_max_threads() + 1)
    cdef Py_ssize_t blocks = (count - 1) // width + 1
    cdef Py_ssize_t[::1] indices = np.empty(blocks, dtype=np.intp)
    cdef Py_ssize_t block, first, best, index

    for block in prange(
        blocks,
        nogil=True,
        schedule="static",
        use_threads_if=count >= 262144,
    ):
        first = block * width
        best = first
        for index in range(first, min(first + width, count)):
            if isnan(diagonal[index]):
                best = index
                break
            if diagonal[index] < diagonal[best]:
                best = index
        indices[block] = best

    best = indices[0]
    for block in range(1, blocks):
        index = indices[block]
        if isnan(diagonal[best]):
            break
        if isnan(diagonal[index]) or diagonal[index] < diagonal[best]:
            best = index

    return best


cdef inline unsigned long long _hash64(unsigned long long x) noexcept nogil:
    """SplitMix64 finalizer for open-addressed source-string lookup."""
    x = (x ^ (x >> 30)) * <unsigned long long>0xbf58476d1ce4e5b9
    x = (x ^ (x >> 27)) * <unsigned long long>0x94d049bb133111eb
    x = x ^ (x >> 31)
    return x


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline int _ht_get(
    np.uint64_t[::1] ht_keys,
    np.int32_t[::1] ht_vals,
    unsigned long long hmask,
    unsigned long long key,
) noexcept nogil:
    """Linear-probing lookup returning the source column index or -1."""
    cdef Py_ssize_t slot = <Py_ssize_t>(_hash64(key) & hmask)
    while True:
        if ht_keys[slot] == key:
            return ht_vals[slot]
        if ht_vals[slot] < 0:
            return -1
        slot = (slot + 1) & hmask


cdef _empty_payload(object ptr_arr):
    return (
        ptr_arr,
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.uint8),
        np.zeros(1, dtype=np.uint8),
        np.zeros(1, dtype=np.uint8),
        np.zeros(1, dtype=np.uint8),
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def build_tile_flip_csr_dense(
    np.uint64_t[::1] bra,
    np.uint64_t[::1] src,
    int popcount,
    int nthreads,
):
    """Build a CSR connection table for pairs with XOR Hamming distance ``popcount``."""
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t r, s, pos, nnz
    cdef unsigned long long b, x, xx
    cdef int cnt, pc = popcount
    cdef np.int64_t running = 0
    cdef np.int32_t c
    cdef np.int64_t[::1] mv_ptr
    cdef np.int32_t[::1] mv_j, counts
    cdef np.uint8_t[::1] mv_p0, mv_p1, mv_p2, mv_p3

    checked_index[np.int32_t](n_src)
    checked_multiply(checked_add(n_bra, 1), sizeof(np.int64_t))
    ptr_arr = np.zeros(
        checked_index[Py_ssize_t](checked_add(n_bra, 1)), dtype=np.int64
    )

    if n_bra == 0 or n_src == 0:
        return _empty_payload(ptr_arr)
    if nthreads < 1:
        nthreads = 1

    mv_ptr = ptr_arr
    counts_arr = np.zeros(n_bra, dtype=np.int32)
    counts = counts_arr

    # Pass 1: count matching source columns per bra row.
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        b = bra[r]
        cnt = 0
        for s in range(n_src):
            if __builtin_popcountll(src[s] ^ b) == pc:
                cnt = cnt + 1
        counts[r] = cnt

    for r in range(n_bra):
        c = counts[r]
        mv_ptr[r] = running
        running = checked_index[np.int64_t](checked_add(running, c))
    mv_ptr[n_bra] = running
    nnz = running

    if nnz == 0:
        return _empty_payload(ptr_arr)

    checked_multiply(nnz, sizeof(np.int32_t) + 4 * sizeof(np.uint8_t))
    j_arr = np.empty(nnz, dtype=np.int32)
    p0_arr = np.zeros(nnz, dtype=np.uint8)
    p1_arr = np.zeros(nnz, dtype=np.uint8)
    p2_arr = np.zeros(nnz, dtype=np.uint8)
    p3_arr = np.zeros(nnz, dtype=np.uint8)
    mv_j = j_arr
    mv_p0 = p0_arr
    mv_p1 = p1_arr
    mv_p2 = p2_arr
    mv_p3 = p3_arr

    # Pass 2: record matching column indices and sorted flipped bit positions.
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        b = bra[r]
        pos = mv_ptr[r]
        for s in range(n_src):
            x = src[s] ^ b
            if __builtin_popcountll(x) == pc:
                mv_j[pos] = <np.int32_t>s
                xx = x
                mv_p0[pos] = <np.uint8_t>__builtin_ctzll(xx)
                xx = xx & (xx - 1)
                if pc >= 2:
                    mv_p1[pos] = <np.uint8_t>__builtin_ctzll(xx)
                    xx = xx & (xx - 1)
                if pc >= 3:
                    mv_p2[pos] = <np.uint8_t>__builtin_ctzll(xx)
                    xx = xx & (xx - 1)
                if pc >= 4:
                    mv_p3[pos] = <np.uint8_t>__builtin_ctzll(xx)
                    xx = xx & (xx - 1)
                pos = pos + 1

    return ptr_arr, j_arr, p0_arr, p1_arr, p2_arr, p3_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def build_tile_flip_csr_masks(
    np.uint64_t[::1] bra,
    np.uint64_t[::1] src,
    np.uint64_t[::1] mask_vals,
    np.uint8_t[:, ::1] mask_pos,
    int nthreads,
    bint exists_only=False,
):
    """Build a CSR connection table by probing ``bra ^ mask`` in a hash table of ``src``."""
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t n_masks = mask_vals.shape[0]
    cdef Py_ssize_t r, m, i, pos, cap, slot, nnz
    cdef unsigned long long b, cand, kv, hmask
    cdef int cnt, idx
    cdef np.int64_t running = 0
    cdef np.int32_t c
    cdef np.int64_t[::1] mv_ptr
    cdef np.int32_t[::1] mv_j, counts, ht_vals
    cdef np.uint8_t[::1] mv_p0, mv_p1, mv_p2, mv_p3
    cdef np.uint64_t[::1] ht_keys

    checked_index[np.int32_t](n_src)
    if not exists_only:
        checked_multiply(checked_add(n_bra, 1), sizeof(np.int64_t))
        ptr_arr = np.zeros(
            checked_index[Py_ssize_t](checked_add(n_bra, 1)), dtype=np.int64
        )
        mv_ptr = ptr_arr

    if n_bra == 0 or n_src == 0 or n_masks == 0:
        if exists_only:
            return False
        return _empty_payload(ptr_arr)

    if nthreads < 1:
        nthreads = 1

    checked_index[np.int32_t](n_masks)
    if not exists_only and (
        mask_pos is None or mask_pos.shape[0] != n_masks or mask_pos.shape[1] != 4
    ):
        raise ValueError("Mask positions must have shape (number of masks, 4)")

    # Build an open-addressed hash table over source strings (load factor <= 1/3).
    cap = checked_index[Py_ssize_t](
        power_of_two_at_least(checked_multiply(3, n_src))
    )
    checked_multiply(cap, sizeof(np.uint64_t) + sizeof(np.int32_t))
    hmask = <unsigned long long>(cap - 1)
    keys_arr = np.full(cap, np.uint64(_EMPTY), dtype=np.uint64)
    vals_arr = np.full(cap, np.int32(-1), dtype=np.int32)
    ht_keys = keys_arr
    ht_vals = vals_arr

    with nogil:
        for i in range(n_src):
            kv = src[i]
            slot = _hash64(kv) & hmask
            while ht_vals[slot] >= 0:
                slot = (slot + 1) & hmask
            ht_keys[slot] = kv
            ht_vals[slot] = <np.int32_t>i

    if exists_only:
        idx = -1
        with nogil:
            for r in range(n_bra):
                for m in range(n_masks):
                    idx = _ht_get(ht_keys, ht_vals, hmask, bra[r] ^ mask_vals[m])
                    if idx >= 0:
                        break
                if idx >= 0:
                    break
        return idx >= 0

    counts_arr = np.zeros(n_bra, dtype=np.int32)
    counts = counts_arr

    # Pass 1: count mask hits per bra row.
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        b = bra[r]
        cnt = 0
        for m in range(n_masks):
            cand = b ^ mask_vals[m]
            if _ht_get(ht_keys, ht_vals, hmask, cand) >= 0:
                cnt = cnt + 1
        counts[r] = cnt

    for r in range(n_bra):
        c = counts[r]
        mv_ptr[r] = running
        running = checked_index[np.int64_t](checked_add(running, c))
    mv_ptr[n_bra] = running
    nnz = running

    if nnz == 0:
        return _empty_payload(ptr_arr)

    checked_multiply(nnz, sizeof(np.int32_t) + 4 * sizeof(np.uint8_t))
    j_arr = np.empty(nnz, dtype=np.int32)
    p0_arr = np.zeros(nnz, dtype=np.uint8)
    p1_arr = np.zeros(nnz, dtype=np.uint8)
    p2_arr = np.zeros(nnz, dtype=np.uint8)
    p3_arr = np.zeros(nnz, dtype=np.uint8)
    mv_j = j_arr
    mv_p0 = p0_arr
    mv_p1 = p1_arr
    mv_p2 = p2_arr
    mv_p3 = p3_arr

    # Pass 2: fill column indices and precomputed flip positions from mask_pos.
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        b = bra[r]
        pos = mv_ptr[r]
        for m in range(n_masks):
            cand = b ^ mask_vals[m]
            idx = _ht_get(ht_keys, ht_vals, hmask, cand)
            if idx >= 0:
                mv_j[pos] = idx
                mv_p0[pos] = mask_pos[m, 0]
                mv_p1[pos] = mask_pos[m, 1]
                mv_p2[pos] = mask_pos[m, 2]
                mv_p3[pos] = mask_pos[m, 3]
                pos = pos + 1

    return ptr_arr, j_arr, p0_arr, p1_arr, p2_arr, p3_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def tile_has_popcount(
    np.uint64_t[::1] bra,
    np.uint64_t[::1] src,
    int popcount,
    int nthreads,
):
    """Return True if any (bra, src) pair has XOR popcount equal to ``popcount``."""
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t r, s
    cdef unsigned long long b
    cdef int pc = popcount
    cdef np.int32_t[::1] found_mv

    if n_bra == 0 or n_src == 0:
        return False
    if nthreads < 1:
        nthreads = 1

    found_arr = np.zeros(1, dtype=np.int32)
    found_mv = found_arr

    for r in prange(n_bra, nogil=True, schedule="dynamic", num_threads=nthreads):
        if found_mv[0] == 0:
            b = bra[r]
            for s in range(n_src):
                if __builtin_popcountll(src[s] ^ b) == pc:
                    found_mv[0] = 1
                    break

    return found_mv[0] != 0


cdef inline int _words_popcount(
    const np.uint64_t* a,
    const np.uint64_t* b,
    int words,
) noexcept nogil:
    """Return the XOR Hamming distance between two multi-word bitstrings."""
    cdef int w, total = 0
    for w in range(words):
        total = total + __builtin_popcountll(a[w] ^ b[w])
    return total


def _word_rows(object strings, str name):
    """Validate and return a contiguous 2D uint64 array of shape ``(N, words)``."""
    array = np.ascontiguousarray(strings, dtype=np.uint64)
    if array.ndim != 2 or array.shape[1] < 1:
        raise ValueError(f"{name} must have shape (N, words); got {np.shape(array)}")
    return array


@cython.boundscheck(False)
@cython.wraparound(False)
def build_tile_flip_csr_dense_words(
    object bra_strings,
    object src_strings,
    int popcount,
    int nthreads,
):
    """Multi-word variant of ``build_tile_flip_csr_dense`` for >64-qubit sectors."""
    bra_arr = _word_rows(bra_strings, "bra strings")
    src_arr = _word_rows(src_strings, "source strings")
    if bra_arr.shape[1] != src_arr.shape[1]:
        raise ValueError("bra and source strings must have the same number of words")

    cdef np.uint64_t[:, ::1] bra = bra_arr
    cdef np.uint64_t[:, ::1] src = src_arr
    cdef int words = bra.shape[1]
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t r, s, pos, nnz
    cdef unsigned long long xx
    cdef int cnt, w, k, pc = popcount
    cdef np.int64_t running = 0
    cdef np.int32_t c
    cdef np.int64_t[::1] mv_ptr
    cdef np.int32_t[::1] mv_j, counts
    cdef np.uint8_t[::1] mv_p0, mv_p1, mv_p2, mv_p3

    checked_index[np.int32_t](n_src)
    checked_multiply(checked_add(n_bra, 1), sizeof(np.int64_t))
    ptr_arr = np.zeros(
        checked_index[Py_ssize_t](checked_add(n_bra, 1)), dtype=np.int64
    )

    if n_bra == 0 or n_src == 0:
        return _empty_payload(ptr_arr)
    if nthreads < 1:
        nthreads = 1

    mv_ptr = ptr_arr
    counts_arr = np.zeros(n_bra, dtype=np.int32)
    counts = counts_arr

    # Pass 1: count matching source columns per bra row.
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        cnt = 0
        for s in range(n_src):
            if _words_popcount(&src[s, 0], &bra[r, 0], words) == pc:
                cnt = cnt + 1
        counts[r] = cnt

    for r in range(n_bra):
        c = counts[r]
        mv_ptr[r] = running
        running = checked_index[np.int64_t](checked_add(running, c))
    mv_ptr[n_bra] = running
    nnz = running

    if nnz == 0:
        return _empty_payload(ptr_arr)

    checked_multiply(nnz, sizeof(np.int32_t) + 4 * sizeof(np.uint8_t))
    j_arr = np.empty(nnz, dtype=np.int32)
    p_arr = np.zeros((4, nnz), dtype=np.uint8)
    mv_j = j_arr
    mv_p0 = p_arr[0]
    mv_p1 = p_arr[1]
    mv_p2 = p_arr[2]
    mv_p3 = p_arr[3]

    # Pass 2: fill column indices and global bit positions (64 * word + bit).
    for r in prange(n_bra, nogil=True, schedule="static", num_threads=nthreads):
        pos = mv_ptr[r]
        for s in range(n_src):
            if _words_popcount(&src[s, 0], &bra[r, 0], words) == pc:
                mv_j[pos] = <np.int32_t>s
                k = 0
                for w in range(words):
                    xx = src[s, w] ^ bra[r, w]
                    while xx != 0 and k < 4:
                        if k == 0:
                            mv_p0[pos] = <np.uint8_t>(__builtin_ctzll(xx) + 64 * w)
                        elif k == 1:
                            mv_p1[pos] = <np.uint8_t>(__builtin_ctzll(xx) + 64 * w)
                        elif k == 2:
                            mv_p2[pos] = <np.uint8_t>(__builtin_ctzll(xx) + 64 * w)
                        else:
                            mv_p3[pos] = <np.uint8_t>(__builtin_ctzll(xx) + 64 * w)
                        xx = xx & (xx - 1)
                        k = k + 1
                pos = pos + 1

    return (
        ptr_arr,
        j_arr,
        np.ascontiguousarray(p_arr[0]),
        np.ascontiguousarray(p_arr[1]),
        np.ascontiguousarray(p_arr[2]),
        np.ascontiguousarray(p_arr[3]),
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def tile_has_popcount_words(
    object bra_strings,
    object src_strings,
    int popcount,
    int nthreads,
):
    """Multi-word variant of ``tile_has_popcount`` for >64-qubit sectors."""
    bra_arr = _word_rows(bra_strings, "bra strings")
    src_arr = _word_rows(src_strings, "source strings")
    if bra_arr.shape[1] != src_arr.shape[1]:
        raise ValueError("bra and source strings must have the same number of words")

    cdef np.uint64_t[:, ::1] bra = bra_arr
    cdef np.uint64_t[:, ::1] src = src_arr
    cdef int words = bra.shape[1]
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t r, s
    cdef int pc = popcount
    cdef np.int32_t[::1] found_mv

    if n_bra == 0 or n_src == 0:
        return False
    if nthreads < 1:
        nthreads = 1

    found_arr = np.zeros(1, dtype=np.int32)
    found_mv = found_arr

    for r in prange(n_bra, nogil=True, schedule="dynamic", num_threads=nthreads):
        if found_mv[0] == 0:
            for s in range(n_src):
                if _words_popcount(&src[s, 0], &bra[r, 0], words) == pc:
                    found_mv[0] = 1
                    break

    return found_mv[0] != 0


@cython.boundscheck(False)
@cython.wraparound(False)
def build_tile_flip_csr_dense_pair(
    np.uint64_t[::1] bra,
    np.uint64_t[::1] src,
    int nthreads,
):
    """Build both pc=2 and pc=4 CSR tables in a single dense sweep."""
    cdef Py_ssize_t n_bra = bra.shape[0]
    cdef Py_ssize_t n_src = src.shape[0]
    cdef Py_ssize_t r, s, pos2, pos4, nnz2, nnz4
    cdef unsigned long long b, x, xx
    cdef int cnt2, cnt4, pc
    cdef np.int64_t run2 = 0, run4 = 0
    cdef np.int64_t[::1] mv_ptr2, mv_ptr4
    cdef np.int32_t[::1] mv_j2, mv_j4, counts2, counts4
    cdef np.uint8_t[::1] mv_2p0, mv_2p1, mv_2p2, mv_2p3
    cdef np.uint8_t[::1] mv_4p0, mv_4p1, mv_4p2, mv_4p3

    checked_index[np.int32_t](n_src)
    checked_multiply(checked_add(n_bra, 1), sizeof(np.int64_t))
    ptr2_arr = np.zeros(
        checked_index[Py_ssize_t](checked_add(n_bra, 1)), dtype=np.int64
    )
    ptr4_arr = np.zeros(
        checked_index[Py_ssize_t](checked_add(n_bra, 1)), dtype=np.int64
    )

    if n_bra == 0 or n_src == 0:
        return _empty_payload(ptr2_arr), _empty_payload(ptr4_arr)

    if nthreads < 1:
        nthreads = 1

    mv_ptr2 = ptr2_arr
    mv_ptr4 = ptr4_arr
    counts2_arr = np.empty(n_bra, dtype=np.int32)
    counts4_arr = np.empty(n_bra, dtype=np.int32)
    counts2 = counts2_arr
    counts4 = counts4_arr

    for r in prange(n_bra, nogil=True, schedule="guided", num_threads=nthreads):
        b = bra[r]
        cnt2 = 0
        cnt4 = 0

        for s in range(n_src):
            pc = __builtin_popcountll(src[s] ^ b)

            if pc == 2:
                cnt2 = cnt2 + 1
            elif pc == 4:
                cnt4 = cnt4 + 1

        counts2[r] = cnt2
        counts4[r] = cnt4

    for r in range(n_bra):
        mv_ptr2[r] = run2
        run2 = checked_index[np.int64_t](checked_add(run2, counts2[r]))
        mv_ptr4[r] = run4
        run4 = checked_index[np.int64_t](checked_add(run4, counts4[r]))

    mv_ptr2[n_bra] = run2
    mv_ptr4[n_bra] = run4
    nnz2 = run2
    nnz4 = run4

    if nnz2 == 0 and nnz4 == 0:
        return _empty_payload(ptr2_arr), _empty_payload(ptr4_arr)

    if nnz2 > 0:
        checked_multiply(nnz2, sizeof(np.int32_t) + 4 * sizeof(np.uint8_t))
        j2_arr = np.empty(nnz2, dtype=np.int32)
        p20_arr = np.empty(nnz2, dtype=np.uint8)
        p21_arr = np.empty(nnz2, dtype=np.uint8)
        p22_arr = np.zeros(nnz2, dtype=np.uint8)
        p23_arr = np.zeros(nnz2, dtype=np.uint8)
    else:
        j2_arr = np.zeros(1, dtype=np.int32)
        p20_arr = np.zeros(1, dtype=np.uint8)
        p21_arr = np.zeros(1, dtype=np.uint8)
        p22_arr = np.zeros(1, dtype=np.uint8)
        p23_arr = np.zeros(1, dtype=np.uint8)

    if nnz4 > 0:
        checked_multiply(nnz4, sizeof(np.int32_t) + 4 * sizeof(np.uint8_t))
        j4_arr = np.empty(nnz4, dtype=np.int32)
        p40_arr = np.empty(nnz4, dtype=np.uint8)
        p41_arr = np.empty(nnz4, dtype=np.uint8)
        p42_arr = np.empty(nnz4, dtype=np.uint8)
        p43_arr = np.empty(nnz4, dtype=np.uint8)
    else:
        j4_arr = np.zeros(1, dtype=np.int32)
        p40_arr = np.zeros(1, dtype=np.uint8)
        p41_arr = np.zeros(1, dtype=np.uint8)
        p42_arr = np.zeros(1, dtype=np.uint8)
        p43_arr = np.zeros(1, dtype=np.uint8)

    mv_j2 = j2_arr
    mv_2p0 = p20_arr
    mv_2p1 = p21_arr
    mv_j4 = j4_arr
    mv_4p0 = p40_arr
    mv_4p1 = p41_arr
    mv_4p2 = p42_arr
    mv_4p3 = p43_arr

    for r in prange(n_bra, nogil=True, schedule="guided", num_threads=nthreads):
        b = bra[r]
        pos2 = mv_ptr2[r]
        pos4 = mv_ptr4[r]

        for s in range(n_src):
            x = src[s] ^ b
            pc = __builtin_popcountll(x)

            if pc == 2:
                mv_j2[pos2] = <np.int32_t>s
                xx = x
                mv_2p0[pos2] = <np.uint8_t>__builtin_ctzll(xx)
                xx = xx & (xx - 1)
                mv_2p1[pos2] = <np.uint8_t>__builtin_ctzll(xx)
                pos2 = pos2 + 1
            elif pc == 4:
                mv_j4[pos4] = <np.int32_t>s
                xx = x
                mv_4p0[pos4] = <np.uint8_t>__builtin_ctzll(xx)
                xx = xx & (xx - 1)
                mv_4p1[pos4] = <np.uint8_t>__builtin_ctzll(xx)
                xx = xx & (xx - 1)
                mv_4p2[pos4] = <np.uint8_t>__builtin_ctzll(xx)
                xx = xx & (xx - 1)
                mv_4p3[pos4] = <np.uint8_t>__builtin_ctzll(xx)
                pos4 = pos4 + 1

    if nnz2 > 0:
        res2 = (ptr2_arr, j2_arr, p20_arr, p21_arr, p22_arr, p23_arr)
    else:
        res2 = _empty_payload(ptr2_arr)

    if nnz4 > 0:
        res4 = (ptr4_arr, j4_arr, p40_arr, p41_arr, p42_arr, p43_arr)
    else:
        res4 = _empty_payload(ptr4_arr)

    return res2, res4
