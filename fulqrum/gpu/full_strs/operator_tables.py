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


"""The host operator tables of a rank: keys, diagonal and the coefficient tables of the cliques."""

import dataclasses
from math import comb

import numpy as np

from ..common.wide import unpack_ints


class BitmapHost:
    """The keys and the diagonal of one rank, in row order, and the coefficient tables.

    Args:
        module: The host module of the key width.
        operator: The operator.
        block: The ``KeyBlock`` of this rank.
        reference: The reference strings of the tables, the same on every rank.
        with_diagonal: If False, the diagonal of the rows is not computed; ``energies`` still holds the energy tables.
    """

    def __init__(self, module, operator, block, reference, with_diagonal=True):
        self._keys = block.keys
        self.num_orbitals = block.num_orbitals
        self.num_rows = block.n_local
        self._values = module.OperatorValues(operator, block.keys if with_diagonal else block.keys[:0], reference)
        self.diagonal = np.array(self._values.diagonal_view())
        self.energies = np.array(self._values.energy_tables())

    def release_keys(self):
        """Drop the reference to the keys; ``sorted_keys`` cannot be called after."""
        self._keys = None

    def table_views(self):
        return self._values.table_views()

    def release_tables(self):
        """Free the coefficient tables; ``table_views`` cannot be called after."""
        self._values = None


def sector_strings(words):
    """Return the alpha and the beta string of ``words``, the words of both strings, as ints."""
    return unpack_ints(np.array(words, dtype=np.uint64).reshape(2, -1))


QUAD_CHUNK = 1 << 18
MIXED_BLOCK_ROWS = 1 << 10
COMPARE_ELEMENTS = 1 << 20


def ordered_sets(num_orbitals, size):
    """Return the sets of ``size`` orbitals as ascending rows, in the order of their
    rank.

    The rank of ``a < b < c < d`` is ``C(d, 4) + C(c, 3) + C(b, 2) + a``.
    """
    rows = np.arange(num_orbitals, dtype=np.int32)[:, None]
    for width in range(2, size + 1):
        parts = [
            np.column_stack(
                (
                    rows[: comb(top, width - 1)],
                    np.full(comb(top, width - 1), top, np.int32),
                )
            )
            for top in range(width - 1, num_orbitals)
        ]
        rows = np.concatenate(parts) if parts else np.empty((0, width), np.int32)
    return rows


def quad_blocks(num_orbitals):
    """Yield ``(start, a, b, c, d)`` for the sets of four orbitals, in the order of
    their rank.

    Each block holds at most ``QUAD_CHUNK`` sets; ``start`` is the rank of the first
    one.
    """
    triples = ordered_sets(num_orbitals, 3)
    start = 0
    for top in range(3, num_orbitals):
        count = comb(top, 3)
        for first in range(0, count, QUAD_CHUNK):
            last = min(first + QUAD_CHUNK, count)
            a, b, c = triples[first:last].T
            yield start + first, a, b, c, np.full(last - first, top, np.int32)
        start += count


def _bit_equal(first, second):
    """Return True if two float arrays hold the same bits everywhere and the first holds
    no NaN.

    ``-0.0`` and ``0.0`` differ. No tolerance is used.
    """
    for start in range(0, first.size, COMPARE_ELEMENTS):
        one = first[start : start + COMPARE_ELEMENTS]
        other = second[start : start + COMPARE_ELEMENTS]
        if np.isnan(one).any() or not np.array_equal(
            one.view(np.uint64), other.view(np.uint64)
        ):
            return False

    return True


def plane_counts(tables):
    """Return the planes of the double and of the mixed table that this rank needs: 1 if
    both spins agree, else 2.

    The doubles take no kind sign in ``pair_tables``, so the planes of ``double_value``
    are the planes of the table.
    """
    doubles = tables["double_value"].reshape(2, -1)
    mixed = tables["mixed_value"].reshape(-1, 2)

    return (
        1 if _bit_equal(doubles[0], doubles[1]) else 2,
        1 if _bit_equal(mixed[:, 0], mixed[:, 1]) else 2,
    )


@dataclasses.dataclass
class PreparedTables:
    """The host of the coefficient tables and the numbers of planes that every rank
    agreed on."""

    host: BitmapHost
    doubles_planes: int
    mixed_planes: int

    @property
    def plane_counts(self):
        return self.doubles_planes, self.mixed_planes


def prepare_tables(comm, operator, placement, num_orbitals, counts_hook=None):
    """Build the coefficient tables of this rank and agree with all ranks on the number
    of planes.

    A table gets one plane only if every rank finds its two spin planes bit-equal.
    ``counts_hook(rank, counts)``, if given, may change or reject the counts of a rank
    before the agreement.
    """
    from ..distributed.local_comm import mpi_namespace  # noqa: PLC0415
    from ..distributed.rank_agreement import run_on_every_rank  # noqa: PLC0415
    from .distribute import KeyBlock  # noqa: PLC0415
    from .host_words import host_module  # noqa: PLC0415

    def build():
        strings = placement.strings
        words = strings[0].shape[1]
        rows = len(placement.rows_alpha_line.dets)
        block = KeyBlock(
            np.empty((0, 2 * words), dtype=np.uint64),
            0,
            rows,
            np.array([0, rows]),
            num_orbitals,
        )

        return BitmapHost(
            host_module(words),
            operator,
            block,
            np.array([spin[0] for spin in strings]),
            with_diagonal=False,
        )

    host = run_on_every_rank(comm, "operator tables", build)

    def detect():
        counts = plane_counts(host.table_views())

        return (
            counts
            if counts_hook is None
            else tuple(counts_hook(comm.Get_rank(), counts))
        )

    counts = run_on_every_rank(comm, "plane counts", detect)
    minimum = mpi_namespace(comm).MIN
    agreed = [2 - comm.allreduce(int(count == 1), op=minimum) for count in counts]

    return PreparedTables(host, *agreed)


def pair_tables(tables, kinds, num_orbitals, doubles_planes, mixed_planes):
    """Return the matrix elements between the members of a clique, as NumPy arrays.

    See ``FsPairTables`` for the contents.

    Args:
        tables: The ``table_views`` of the host.
        kinds: The kinds of the alpha and the beta parents.
        num_orbitals: The number of orbitals per spin sector.
        doubles_planes: 1 if both spins share the doubles, else 2.
        mixed_planes: 1 if the two planes of the mixed table are equal, else 2.

    Returns:
        The single, double and mixed tables. The mixed table has two planes, or one if the
        planes are equal.
    """
    num_pairs = num_orbitals * (num_orbitals - 1) // 2
    occupied = np.array(
        [
            [string >> k & 1 for k in range(num_orbitals)]
            for string in sector_strings(tables["reference"])
        ]
    )
    values = tables["single_value"].reshape(2, num_pairs, 2)[:, :, 0]
    deltas = tables["single_delta"].reshape(2, num_pairs, 2, 2, num_orbitals)[:, :, 0]
    singles = np.concatenate(
        (
            (values + (deltas * occupied).sum(axis=(2, 3)))[:, :, None],
            (deltas * (1 - 2 * occupied)).reshape(2, num_pairs, 2 * num_orbitals),
        ),
        axis=2,
    )
    # A union parent holds both orbitals of a single change, which adds one sign.
    singles[np.array(kinds) == "union"] *= -1

    values = tables["double_value"].reshape(2, -1, 3)
    doubles = np.zeros((doubles_planes, num_pairs, num_pairs))
    for slot in range(3):
        for start, a, b, c, d in quad_blocks(num_orbitals):
            p, q, r, s = ((a, b, c, d), (a, c, b, d), (a, d, b, c))[slot]
            one, other = q * (q - 1) // 2 + p, s * (s - 1) // 2 + r
            block = values[:doubles_planes, start : start + len(a), slot]
            doubles[:, one, other] = doubles[:, other, one] = block

    values = tables["mixed_value"].reshape(num_pairs, num_pairs, 2)
    planes = [0] if mixed_planes == 1 else [0, 1]
    if kinds[0] != kinds[1]:
        planes.reverse()
    sign = 1 if kinds[0] == kinds[1] else -1
    mixed = np.empty((len(planes), num_pairs, num_pairs))
    for out, plane in zip(mixed, planes):
        for first in range(0, num_pairs, MIXED_BLOCK_ROWS):
            last = first + MIXED_BLOCK_ROWS
            np.multiply(values[first:last, :, plane].T, sign, out=out[:, first:last])

    return singles, doubles, mixed
