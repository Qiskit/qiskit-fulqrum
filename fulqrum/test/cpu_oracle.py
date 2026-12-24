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

"""The CPU Hamiltonian of a list of determinants, as the reference of the GPU tests."""

import numpy as np

import fulqrum as fq


def label(row, orbitals):
    """Return the bit string of one key row: the beta bits, then the alpha bits."""
    words = len(row) // 2
    alpha = sum(int(row[k]) << (64 * k) for k in range(words))
    beta = sum(int(row[words + k]) << (64 * k) for k in range(words))

    return format(beta, f"0{orbitals}b") + format(alpha, f"0{orbitals}b")


def cpu_matvec(op, keys, x):
    """Return ``y = H x`` of the CPU Hamiltonian on ``keys``, in the order of ``keys``.

    Args:
        op: The operator, on ``2 * orbitals`` qubits.
        keys: The determinants as an ``(n, 2 W)`` array of uint64 words: the alpha words, then the beta words.
        x: The vector, in the order of ``keys``.
    """
    orbitals = op.width // 2
    labels = [label(row, orbitals) for row in keys]
    order = sorted(range(len(labels)), key=labels.__getitem__)
    hamiltonian = fq.SubspaceHamiltonian(op, fq.Subspace([[labels[k] for k in order]]))
    x = np.asarray(x, dtype=np.float64)
    y = np.empty(len(x))
    y[order] = hamiltonian.matvec(x[order])

    return y


def relative_difference(got, expected):
    """Return the largest absolute difference as a fraction of the largest magnitude of ``expected``."""
    return float(np.max(np.abs(np.asarray(got) - np.asarray(expected))) / np.max(np.abs(expected)))
