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

"""Row bitmaps of the lines of one chunk, built on the GPU from the beta ids of their determinants.

The bitmaps have the layout of the alpha words of a ``BitmapIndex``: for each 448 beta ids of a line, a span of
the row of its first determinant in the low half of a uint64 value, then up to seven words of bits; the last span
of a line holds only the words it needs. The rows count from the start of the chunk buffer, where the lines are
stored one after the other, each with its determinants in the order of their beta ids.
"""

import cupy
import cupyx
import numpy as np


SPAN_WORDS = 7
SPAN_PARTS = 8


def popcount(values):
    """Return the number of set bits of each uint32 value."""
    v = values - ((values >> 1) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> 2) & np.uint32(0x33333333))
    v = (v + (v >> 4)) & np.uint32(0x0F0F0F0F)

    return ((v * np.uint32(0x01010101)) >> 24).astype(np.int64)


def build_chunk_bitmaps(ids, line_dets, line_words, row_base=0):
    """Return ``(words, line_start)`` of the lines of a chunk.

    Args:
        ids: The beta id of each determinant of the chunk buffer, as an integer device array.
        line_dets: The determinants of each line, in buffer order.
        line_words: The 64-bit words of each line: its largest beta id divided by 64, plus one.
        row_base: The row of the first determinant of the chunk buffer; it is added to every row value.

    Returns:
        ``words``, a uint64 device array of the spans of all lines (see ``SPAN_WORDS``), and ``line_start``,
        the first uint64 value of each line.
    """
    line_dets = cupy.asarray(line_dets, dtype=np.int64)
    line_words = cupy.asarray(line_words, dtype=np.int64)
    ids = cupy.asarray(ids, dtype=np.int64)
    line_spans = (line_words + SPAN_WORDS - 1) // SPAN_WORDS
    line_size = line_words + line_spans
    line_start = cupy.cumsum(line_size) - line_size
    span_first = cupy.cumsum(line_spans) - line_spans
    total, total_spans = int(line_size.sum()), int(line_spans.sum())
    line_of = cupy.repeat(cupy.arange(line_dets.size), line_dets)
    word = ids // 64
    position = line_start[line_of] + word // SPAN_WORDS * SPAN_PARTS + 1 + word % SPAN_WORDS
    slot = 2 * position + (ids % 64) // 32
    bit = (cupy.uint32(1) << (ids % 32).astype(cupy.uint32)).astype(cupy.uint32)
    halves = cupy.zeros(2 * total, dtype=np.uint32)
    # Each determinant is a distinct bit, so adding is the same as or-ing.
    cupyx.scatter_add(halves, slot, bit)
    count = popcount(halves[0::2]) + popcount(halves[1::2])
    value_line = cupy.repeat(cupy.arange(line_size.size), line_size)
    value_span = span_first[value_line] + (cupy.arange(total, dtype=np.int64) - line_start[value_line]) // SPAN_PARTS
    per_span = cupy.bincount(value_span, weights=count.astype(np.float64), minlength=total_spans).astype(np.int64)
    span_line = cupy.repeat(cupy.arange(line_spans.size), line_spans)
    span_position = (
        line_start[span_line]
        + (cupy.arange(total_spans, dtype=np.int64) - span_first[span_line])
        * SPAN_PARTS
    )
    halves[2 * span_position] = (cupy.cumsum(per_span) - per_span + row_base).astype(
        np.uint32
    )

    return halves.view(np.uint64), line_start


DECODE_LINES = 256
"""The most lines that ``decode_chunk_ids`` unpacks at once; the temporary is 64 bytes for each word of them."""


def decode_chunk_ids(words, line_dets, line_words, slice_lines=DECODE_LINES):
    """Return the beta id of each determinant of a chunk, in the row order of the chunk buffer.

    This inverts ``build_chunk_bitmaps``: the set bits of the data words of each line, in order, are the beta ids of its
    determinants, and the lines follow one another.

    Args:
        words: The ``words`` that ``build_chunk_bitmaps`` returned.
        line_dets, line_words: The determinants and the words of each line, as given to ``build_chunk_bitmaps``.
        slice_lines: The most lines to unpack at once.

    Returns:
        An int64 device array with one beta id for each determinant of the lines.
    """
    line_words = np.asarray(line_words, dtype=np.int64)
    line_dets = np.asarray(line_dets, dtype=np.int64)
    spans = (line_words + SPAN_WORDS - 1) // SPAN_WORDS
    size = line_words + spans
    start = np.concatenate(([0], np.cumsum(size)))
    pieces = []
    for first in range(0, line_words.size, slice_lines):
        last = min(first + slice_lines, line_words.size)
        segment = words[start[first] : start[last]]
        owner = np.repeat(np.arange(first, last), size[first:last])
        local = np.arange(segment.size, dtype=np.int64) - (start[owner] - start[first])
        data = local % SPAN_PARTS != 0
        word_of = (local // SPAN_PARTS * SPAN_WORDS + local % SPAN_PARTS - 1)[data]
        bits = cupy.unpackbits(segment[cupy.asarray(data)].view(np.uint8), bitorder="little").reshape(-1, 64)
        row, bit = cupy.nonzero(bits)
        found = cupy.bincount(cupy.asarray(owner[data] - first), weights=bits.sum(axis=1), minlength=last - first)
        if not np.array_equal(cupy.asnumpy(found).astype(np.int64), line_dets[first:last]):
            raise ValueError("the bitmaps of a line hold a different number of determinants than the line")
        pieces.append(cupy.asarray(word_of)[row] * 64 + bit)
    ids = cupy.concatenate(pieces) if pieces else cupy.zeros(0, dtype=np.int64)
    if int(ids.size) != int(line_dets.sum()):
        raise ValueError(f"the bitmaps hold {int(ids.size)} determinants, the lines have {int(line_dets.sum())}")

    return ids
