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

"""Per-GPU matvec buffer budget and derived buffer sizes.

Splits the budget into mixed-chunk regions (1/3), clique-finder scratch (1/6),
and transpose rounds (1/12).
"""

from __future__ import annotations

DEFAULT_BUDGET_BYTES = 768 << 20
MIN_BUDGET_BYTES = 12 << 20


def derived_sizes(budget_bytes):
    """Return the chunk, scratch and transpose round bytes that a budget gives."""
    return {
        "chunk_bytes": budget_bytes // 3,
        "scratch_bytes": budget_bytes // 6,
        "transpose_bytes": budget_bytes // 12,
    }


def resolve_budget(budget_bytes):
    """Return the budget in bytes: the default for None, else the given integer.

    Raises:
        ValueError: If the budget is not an integer or is below ``MIN_BUDGET_BYTES``,
            which gives each of the three buffers at least one MiB.
    """
    if budget_bytes is None:
        return DEFAULT_BUDGET_BYTES

    if isinstance(budget_bytes, bool) or int(budget_bytes) != budget_bytes:
        raise ValueError(
            "buffer_budget_bytes must be an integer number of bytes, got "
            f"{budget_bytes!r}"
        )

    if budget_bytes < MIN_BUDGET_BYTES:
        raise ValueError(
            f"buffer_budget_bytes must be at least {MIN_BUDGET_BYTES} bytes "
            f"({MIN_BUDGET_BYTES >> 20} MiB), "
            f"got {int(budget_bytes)}"
        )

    return int(budget_bytes)
