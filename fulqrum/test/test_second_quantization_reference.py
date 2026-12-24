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

"""The CPU oracle against a pure-Python second-quantization reference, on a one-word and a two-word list."""

import numpy as np
import pytest

from fulqrum import FermionicOperator
from fulqrum.test.cpu_oracle import cpu_matvec, relative_difference
from fulqrum.test.full_strs_cases import CASES, dense_parent_terms, hermitian_terms
from fulqrum.test.second_quantization import reference_matvec


def one_word_list():
    orbitals, keys = CASES["half_filled"]()
    keys = np.unique(keys, axis=0)[:250]
    terms = hermitian_terms(orbitals, 5, [0, 1, 2, orbitals - 2, orbitals - 1])

    return orbitals, terms, keys


def two_word_list():
    orbitals = 100
    terms, keys = dense_parent_terms(orbitals, 33, 12)

    return orbitals, terms, keys


@pytest.mark.parametrize("make", [one_word_list, two_word_list])
def test_the_cpu_oracle_equals_the_second_quantization_reference(make):
    orbitals, terms, keys = make()
    assert 200 <= len(keys) <= 300
    if keys.shape[1] == 4:
        assert keys[:, 1].any() and keys[:, 0].any() and keys[:, 3].any()
    x = np.random.default_rng(3).normal(size=len(keys))
    op = FermionicOperator(2 * orbitals, terms).extended_jw_transformation()
    expected = reference_matvec(terms, keys, x, orbitals)
    assert relative_difference(cpu_matvec(op, keys, x), expected) <= 1e-12
