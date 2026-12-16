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

"""Opposite-direction corrections for alpha-beta doubles that move one orbital pair in both sectors.

The GPU tables keep one coefficient per (alpha pair, beta pair): the same-direction value s. A Hermitian
operator such as H + lambda S^2 can also have groups whose opposite-direction value o differs (the S^2
spin-flip terms move alpha j -> i together with beta i -> j). For such a group on orbital pair {i, j}, the
correction kernel adds (o - s) to each opposite-direction connection: for an output (a, b), every i in b \\ a
and j in a \\ b, with source (a - j + i, b - i + j).

Partners come from move tables built for this rank's output strings: for string r, its k-th occupied orbital
j and m-th empty orbital i, ``sign * (index of r - j + i, plus 1)`` when that string is in the subspace, else
0, where sign is the parity of the orbitals of r strictly between i and j. Strings have one or two 64-bit
words (up to 128 orbitals per sector), lowest orbitals first, as in the other GPU tables.
"""

from dataclasses import dataclass

import numpy as np

WORD_BITS = 64
MAX_WORDS = 2


@dataclass(frozen=True)
class SpinFlip:
    """Device arrays and sizes of the correction (see ``launch_spin_flip``)."""

    alpha_moves: object
    beta_moves: object
    corrections: object
    num_orbitals: int
    alpha_electrons: int
    beta_electrons: int
    key_words: int

    @property
    def nbytes(self) -> int:

        return int(
            self.alpha_moves.nbytes + self.beta_moves.nbytes + self.corrections.nbytes
        )


def _words(strings) -> np.ndarray:
    """``strings`` as a (N, W) uint64 array; a 1-D array has one word per string."""
    words = np.ascontiguousarray(strings, dtype=np.uint64)
    if words.ndim == 1:
        return words.reshape(-1, 1)
    if words.ndim != 2 or not 1 <= words.shape[1] <= MAX_WORDS:
        raise ValueError(
            f"spin-flip move tables need strings of shape (N,) or (N, W) with W <= {MAX_WORDS}"
        )
    return words


def _keys(words: np.ndarray) -> np.ndarray:
    """One key per string, ordered as the strings' integer values (highest word first, big-endian)."""
    if words.shape[1] == 1:
        return words[:, 0]
    high_first = np.ascontiguousarray(words[:, ::-1], dtype=">u8")
    return high_first.view(f"S{8 * words.shape[1]}").reshape(-1)


def _occupation(words: np.ndarray, num_orbitals: int) -> np.ndarray:
    """(N, num_orbitals) bool: whether each string occupies each orbital."""
    as_bytes = np.ascontiguousarray(words, dtype="<u8").view(np.uint8)
    bits = np.unpackbits(as_bytes, axis=1, bitorder="little").view(bool)
    if bits[:, num_orbitals:].any():
        raise ValueError(f"strings occupy orbitals at or above {num_orbitals}")
    return bits[:, :num_orbitals]


def move_table(rows, strings, num_orbitals: int) -> np.ndarray:
    """Signed partner indices for single moves of ``rows`` into ``strings``.

    Strings are uint64 arrays of shape (N,) or (N, W), W <= 2, lowest orbitals in word 0; ``strings`` is
    sorted by value and unique. Returns an int32 array of shape (len(rows), electrons,
    num_orbitals - electrons).
    """
    rows = _words(rows)
    strings = _words(strings)
    words = rows.shape[1]
    if strings.shape[1] != words:
        raise ValueError("rows and strings must have the same number of words")
    if not 0 < num_orbitals <= WORD_BITS * words:
        raise ValueError(
            f"spin-flip move tables with {words} word(s) support 1 to {WORD_BITS * words} orbitals"
        )
    keys = _keys(strings)
    if len(keys) and np.any(keys[1:] <= keys[:-1]):
        raise ValueError("strings must be sorted and unique")
    if len(strings) + 1 > np.iinfo(np.int32).max:
        raise ValueError("too many strings for int32 move tables")
    occupied = _occupation(rows, num_orbitals)
    counts = occupied.sum(axis=1) if len(rows) else np.zeros(1, dtype=np.int64)
    electrons = int(counts[0])
    if np.any(counts != electrons):
        raise ValueError("spin-flip move tables need one electron count per sector")
    empty = num_orbitals - electrons
    table = np.zeros((len(rows), electrons, empty), dtype=np.int32)
    if not len(rows) or not electrons or not empty:
        return table
    # occupied orbitals below each orbital; the m-th empty orbital i has i - m of them
    below = np.cumsum(occupied, axis=1, dtype=np.int32) - occupied
    by_orbital = np.ascontiguousarray(occupied.T)
    vacant = ~by_orbital
    for j in range(num_orbitals):
        for i in range(num_orbitals):
            if i == j:
                continue
            sel = np.nonzero(by_orbital[j] & vacant[i])[0]
            if not len(sel):
                continue
            k = below[sel, j]
            m = i - below[sel, i]
            target = rows[sel]
            target[:, j // WORD_BITS] ^= np.uint64(1 << (j % WORD_BITS))
            target[:, i // WORD_BITS] ^= np.uint64(1 << (i % WORD_BITS))
            target_keys = _keys(target)
            index = np.searchsorted(keys, target_keys)
            found = index < len(keys)
            found[found] = keys[index[found]] == target_keys[found]
            lo, hi = min(i, j), max(i, j)
            between = below[sel, hi] - below[sel, lo] - occupied[sel, lo]
            sign = np.where(between & 1, -1, 1).astype(np.int64)
            value = sign * (index.astype(np.int64) + 1)
            table[sel[found], k[found], m[found]] = value[found].astype(np.int32)
    return table


def correction_table(corrections: dict, num_orbitals: int) -> np.ndarray:
    """The corrections {(p, q): o - s} in the GPU pair order (``fq::pair_index::gpu_pair``)."""
    table = np.zeros(num_orbitals * (num_orbitals - 1) // 2, dtype=np.float64)
    for (p, q), value in corrections.items():
        low, high = min(p, q), max(p, q)
        if not 0 <= low < high < num_orbitals:
            raise ValueError(f"orbital pair {(p, q)} outside {num_orbitals} orbitals")
        table[low * (2 * num_orbitals - low - 1) // 2 + (high - low - 1)] = value
    return table


def build_spin_flip(
    corrections: dict,
    alpha_strings,
    beta_strings,
    alpha_rows: tuple,
    beta_rows: tuple,
    num_alpha: int,
    num_beta: int,
    to_device,
):
    """A ``SpinFlip`` for this rank's output tile, or None when there is nothing to correct.

    ``alpha_rows`` and ``beta_rows`` are this rank's (begin, end) ranges of the sorted string arrays.
    """
    if not corrections:
        return None
    if num_alpha != num_beta:
        raise ValueError(
            "direction-dependent alpha-beta groups need the same number of alpha and beta orbitals"
        )
    alpha_strings = _words(alpha_strings)
    beta_strings = _words(beta_strings)
    if alpha_strings.shape[1] != beta_strings.shape[1]:
        raise ValueError(
            "direction-dependent alpha-beta groups need the same number of words in both sectors"
        )
    alpha = move_table(
        alpha_strings[alpha_rows[0] : alpha_rows[1]], alpha_strings, num_alpha
    )
    beta = move_table(beta_strings[beta_rows[0] : beta_rows[1]], beta_strings, num_beta)
    return SpinFlip(
        alpha_moves=to_device(alpha, np.int32),
        beta_moves=to_device(beta, np.int32),
        corrections=to_device(correction_table(corrections, num_alpha), np.float64),
        num_orbitals=int(num_alpha),
        alpha_electrons=int(alpha.shape[1]),
        beta_electrons=int(beta.shape[1]),
        key_words=int(alpha_strings.shape[1]),
    )
