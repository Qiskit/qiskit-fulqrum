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

"""Measured work of the clique classes: seconds per pair and per member, from timed batches on one rank."""

import cupy
import numpy as np
from scipy.optimize import nnls

from . import kernel_launch

MAX_SAMPLES = 12


def time_batches(cliques, counts_of, tables, x, y, stream, repeats=3):
    """Return ``{class: [(pairs, members, seconds), ...]}`` for some batches of ``cliques``.

    Each chosen batch runs find, write and multiply ``repeats`` times after one warm-up pass; the median is
    kept. For each class the batches are those with the most and the fewest pairs and an even spread between.

    Args:
        cliques: A ``CliqueFinder`` or ``ChunkCliques``.
        counts_of: ``counts_of(cls)`` returns the ``(cliques, members, pairs)`` of each parent of the class.
        tables: The ``FsPairTables`` fields of the multiplication.
        x, y: Vectors that the batches read and write; ``x`` should hold non-zero values.
        stream: The stream to time on.
        repeats: The timed runs of each batch.
    """
    batches = list(cliques.find(stream))
    stream.synchronize()
    out = {}
    for cls in sorted({b.cls for b, _, _ in batches}):
        _, parent_members, parent_pairs = counts_of(cls)
        chosen = [item for item in batches if item[0].cls == cls]
        pairs = np.array([parent_pairs[b.first : b.last].sum() for b, _, _ in chosen])
        members = np.array(
            [parent_members[b.first : b.last].sum() for b, _, _ in chosen]
        )
        order = np.argsort(pairs)
        spread = np.unique(np.linspace(0, len(order) - 1, min(MAX_SAMPLES, len(order))).astype(int))
        out[cls] = []
        for k in order[spread]:
            _, values, sizes = chosen[k]
            times = []
            for _ in range(repeats):
                start, end = cupy.cuda.Event(), cupy.cuda.Event()
                start.record(stream)
                kernel_launch.launch_find_cliques(values, stream.ptr)
                kernel_launch.launch_write_cliques(values, stream.ptr)
                kernel_launch.launch_multiply_cliques(values, tables, sizes, x.data.ptr, y.data.ptr, stream.ptr)
                end.record(stream)
                end.synchronize()
                times.append(cupy.cuda.get_elapsed_time(start, end) * 1e-3)
            out[cls].append((int(pairs[k]), int(members[k]), float(np.median(times))))

    return out


def fit_weights(samples):
    """Return ``(seconds per pair, seconds per member, seconds per batch)`` from the samples of ``time_batches``.

    The third value is the launch overhead of one batch. All three are at least zero.
    """
    if not samples:
        return 0.0, 0.0, 0.0
    a = np.array([[p, m, 1.0] for p, m, _ in samples], dtype=np.float64)
    t = np.array([s for _, _, s in samples], dtype=np.float64)
    scale = np.maximum(a.max(axis=0), 1.0)
    solution, _ = nnls(a / scale, t)

    return tuple(float(v) for v in solution / scale)
