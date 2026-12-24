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

"""A pure-Python reference of H x on a list of determinants, from the fermionic terms before any qubit mapping."""

import numpy as np


def _apply(creation, orbital, state):
    """Apply c+ or c to the occupation bits ``state``; return ``(sign, state)`` or None if the result is zero."""
    present = state >> orbital & 1
    if present == creation:
        return None
    sign = -1 if bin(state & ((1 << orbital) - 1)).count("1") & 1 else 1

    return sign, state ^ (1 << orbital)


def occupation(row, orbitals):
    """Return the occupation bits of a key row: spin orbital p of alpha at bit p, of beta at bit p + orbitals."""
    words = len(row) // 2
    alpha = sum(int(row[k]) << (64 * k) for k in range(words))
    beta = sum(int(row[words + k]) << (64 * k) for k in range(words))

    return alpha | beta << orbitals


def reference_matvec(terms, keys, x, orbitals):
    """Return ``y = P H P x``, with P the projector on the determinants of ``keys``, in the order of ``keys``.

    The sign of an operator on spin orbital k is the parity of the occupied spin orbitals below k, counted bit by bit.

    Args:
        terms: ``(string, indices, value)`` with ``"+-"`` for c+_p c_q and ``"++--"`` for c+_a c+_b c_c c_d.
        keys: The determinants as an ``(n, 2 W)`` array of uint64 words.
        x: The vector, in the order of ``keys``.
        orbitals: The number of orbitals of one spin.
    """
    states = [occupation(row, orbitals) for row in keys]
    position = {state: k for k, state in enumerate(states)}
    y = np.zeros(len(states))
    for k, start in enumerate(states):
        for string, indices, value in terms:
            state, sign = start, 1
            for creation, orbital in zip(reversed(string), reversed(indices)):
                step = _apply(creation == "+", orbital, state)
                if step is None:
                    break
                sign *= step[0]
                state = step[1]
            else:
                target = position.get(state)
                if target is not None:
                    y[target] += sign * value * x[k]

    return y


def reference_same_spin_rdms(keys, x, orbitals):
    """Return ``((gamma_a, gamma_b), (G_aa, G_bb))`` of the state ``x`` on ``keys``, from the definitions.

    ``gamma[p, q] = <c+_p c_q>`` and ``G[p, q, r, s] = <c+_p c+_r c_s c_q>`` of one spin, with every ladder
    operator applied to the determinants and signed by the parity of the occupied spin orbitals below it.
    """
    states = [occupation(row, orbitals) for row in keys]
    position = {state: k for k, state in enumerate(states)}
    gammas, blocks = [], []
    for shift in (0, orbitals):
        gamma = np.zeros((orbitals, orbitals))
        block = np.zeros((orbitals,) * 4)
        # A created orbital that no determinant of the list holds cannot land in the list.
        used = [p for p in range(orbitals) if any(state >> (p + shift) & 1 for state in states)]
        for j, start in enumerate(states):
            held = [p for p in range(orbitals) if start >> (p + shift) & 1]
            for q in held:
                first = _apply(False, q + shift, start)
                for p in used:
                    done = _apply(True, p + shift, first[1])
                    if done is not None and done[1] in position:
                        gamma[p, q] += first[0] * done[0] * x[j] * x[position[done[1]]]
                for s in held:
                    second = _apply(False, s + shift, first[1])
                    if second is None:
                        continue
                    for r in used:
                        third = _apply(True, r + shift, second[1])
                        if third is None:
                            continue
                        for p in used:
                            last = _apply(True, p + shift, third[1])
                            if last is not None and last[1] in position:
                                sign = first[0] * second[0] * third[0] * last[0]
                                block[p, q, r, s] += sign * x[j] * x[position[last[1]]]
        gammas.append(gamma)
        blocks.append(block)

    return (gammas[0], gammas[1]), (blocks[0], blocks[1])


def reference_opposite_spin_rdm2(keys, x, orbitals):
    """Return ``G_ab[p, q, r, s] = <c+_p,alpha c+_r,beta c_s,beta c_q,alpha>`` of the state ``x`` on ``keys``."""
    states = [occupation(row, orbitals) for row in keys]
    position = {state: k for k, state in enumerate(states)}
    block = np.zeros((orbitals,) * 4)
    used = [[p for p in range(orbitals) if any(state >> (p + shift) & 1 for state in states)] for shift in (0, orbitals)]
    for j, start in enumerate(states):
        for q in (p for p in range(orbitals) if start >> p & 1):
            first = _apply(False, q, start)
            for s in (p for p in range(orbitals) if start >> (p + orbitals) & 1):
                second = _apply(False, s + orbitals, first[1])
                for r in used[1]:
                    third = _apply(True, r + orbitals, second[1])
                    if third is None:
                        continue
                    for p in used[0]:
                        last = _apply(True, p, third[1])
                        if last is not None and last[1] in position:
                            sign = first[0] * second[0] * third[0] * last[0]
                            block[p, q, r, s] += sign * x[j] * x[position[last[1]]]

    return block
