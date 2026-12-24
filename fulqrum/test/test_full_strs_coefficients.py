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

"""Coefficient tables of the full-string GPU path against the operator terms."""

import lzma
from pathlib import Path

import numpy as np
import pytest

import fulqrum as fq
from fulqrum.convert.integrals import fcidump_to_fq_fermionic_op
from fulqrum.gpu.full_strs.host_words import host_module
from fulqrum.test.full_strs_cases import CASES, hermitian_terms, random_operator  # noqa: F401
from fulqrum.test.second_quantization import reference_matvec

FE4S4 = Path(__file__).parent / "data" / "fe4s4"
MOVES = [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)]


def operator_values(op, keys):
    """Return the ``OperatorValues`` of an operator and the unique keys it was built on.

    The first key is the reference of the tables; all keys have the same electron counts.
    """
    rows = np.unique(keys, axis=0)

    return host_module(rows.shape[1] // 2).OperatorValues(op, rows, rows[0]), rows


def random_strings(rng, allowed, count, rows):
    """Return rows random strings with count electrons on the allowed orbitals.

    Returns a uint64 array.
    """
    allowed = np.asarray(allowed)
    keys = np.argsort(rng.random((rows, allowed.size)), axis=1)[:, :count]
    out = np.zeros(rows, dtype=np.uint64)
    for k in range(count):
        out |= np.left_shift(np.uint64(1), allowed[keys[:, k]].astype(np.uint64))
    return out


def excite(rng, strings, allowed, level):
    """Return each string with level electrons moved to empty orbitals among the allowed ones."""
    out = strings.copy()
    if level == 0:
        return out
    allowed = np.asarray(allowed, dtype=np.uint64)
    for row in range(strings.size):
        bits = (strings[row] >> allowed) & np.uint64(1)
        occupied = allowed[bits == 1]
        empty = allowed[bits == 0]
        if occupied.size < level or empty.size < level:
            continue
        flips = np.concatenate(
            [
                rng.choice(occupied, level, replace=False),
                rng.choice(empty, level, replace=False),
            ]
        )
        out[row] = strings[row] ^ np.bitwise_or.reduce(
            np.left_shift(np.uint64(1), flips)
        )
    return out


def compare_moves(host, keys, allowed, rng, rows):
    """Return the largest relative difference of table and term elements over random moves."""
    picks = keys[
        rng.choice(keys.shape[0], size=min(rows, keys.shape[0]), replace=False)
    ]
    worst = 0.0
    nonzero = []
    for alpha_level, beta_level in MOVES:
        sources = np.stack(
            [
                excite(rng, picks[:, 0], allowed, alpha_level),
                excite(rng, picks[:, 1], allowed, beta_level),
            ],
            axis=1,
        )
        from_tables = host.table_elements(picks, sources)
        from_terms = host.term_elements(picks, sources)
        scale = np.maximum(1.0, np.abs(from_terms))
        worst = max(worst, float(np.max(np.abs(from_tables - from_terms) / scale)))
        nonzero.append(int(np.count_nonzero(from_terms)))
    return worst, nonzero


def test_tables_equal_terms_on_small_operators():
    rng = np.random.default_rng(3)
    for norb, num_alpha, num_beta, seed in [(10, 5, 4, 1), (12, 3, 6, 2)]:
        op = random_operator(norb, seed)
        keys = np.stack(
            [
                random_strings(rng, np.arange(norb), num_alpha, 400),
                random_strings(rng, np.arange(norb), num_beta, 400),
            ],
            axis=1,
        )
        host, rows = operator_values(op, keys)
        assert [int(w).bit_count() for w in rows[0]] == [num_alpha, num_beta]
        worst, nonzero = compare_moves(host, rows, np.arange(norb), rng, 300)
        assert worst <= 1e-14
        assert min(nonzero) > 100


@pytest.mark.parametrize(
    "terms",
    [
        [],
        [("", [], 0.7), ("Z", [1], 0.3), ("0", [9], 0.4), ("1", [8], 0.5)],
        [("ZZ", [0, 7], 0.2), ("Z0", [3, 8], 0.6), ("01", [2, 15], 0.9)],
        [("111", [0, 1, 9], 0.8), ("Z01", [2, 5, 12], 0.1), ("ZZZZ", [1, 4, 8, 11], 1)],
    ],
)
def test_diagonal_equals_the_subspace_hamiltonian(terms):
    rng = np.random.default_rng(4)
    norb = 8
    op = random_operator(norb, 5)
    if terms:
        extra = fq.QubitOperator(2 * norb, terms)
        extra.set_type(2)
        op += extra
    keys = np.stack(
        [
            random_strings(rng, np.arange(norb), 4, 200),
            random_strings(rng, np.arange(norb), 3, 200),
        ],
        axis=1,
    )
    host, rows = operator_values(op, keys)
    labels = []
    for alpha, beta in rows:
        bits = int(alpha) | (int(beta) << norb)
        labels.append(format(bits, f"0{2 * norb}b"))
    csr = fq.SubspaceHamiltonian(op, fq.Subspace([labels])).to_csr_linearoperator()
    matrix = csr.matrix if hasattr(csr, "matrix") else csr
    expected_diagonal = np.asarray(matrix.diagonal()).real
    np.testing.assert_allclose(
        np.sort(host.diagonal_view()), np.sort(expected_diagonal), rtol=0, atol=1e-12
    )


def test_word_boundary_orbitals():
    rng = np.random.default_rng(6)
    norb = 64
    active = [0, 1, 17, 30, 31, 32, 33, 47, 60, 61, 62, 63]
    rest = [k for k in range(norb) if k not in active]
    op = random_operator(norb, 7, active)
    alpha = random_strings(rng, active, 4, 300) | random_strings(rng, rest, 3, 300)
    beta = random_strings(rng, active, 5, 300) | random_strings(rng, rest, 2, 300)
    host, rows = operator_values(op, np.stack([alpha, beta], axis=1))
    worst, nonzero = compare_moves(host, rows, active, rng, 300)
    assert worst <= 1e-14
    assert min(nonzero) > 50


def test_projector_on_a_spectator_raises_with_the_group():
    op = random_operator(6, 8)
    extra = fq.QubitOperator(
        12, [("++--1", [0, 1, 2, 3, 5], 0.3), ("--++1", [0, 1, 2, 3, 5], 0.3)]
    )
    extra.set_type(2)
    op += extra
    rng = np.random.default_rng(9)
    keys = np.stack(
        [
            random_strings(rng, np.arange(6), 3, 20),
            random_strings(rng, np.arange(6), 3, 20),
        ],
        axis=1,
    )
    with pytest.raises(
        ValueError, match=r"Operator group \d+ \(flips alpha \{0,1,2,3\}"
    ):
        operator_values(op, keys)


@pytest.mark.long
@pytest.mark.parametrize("norb, num_alpha, num_beta", [(36, 27, 27), (40, 12, 10)])
def test_tables_equal_terms_on_random_dense_operators(norb, num_alpha, num_beta):
    rng = np.random.default_rng(norb)
    op = random_operator(norb, norb)
    keys = np.stack(
        [
            random_strings(rng, np.arange(norb), num_alpha, 2000),
            random_strings(rng, np.arange(norb), num_beta, 2000),
        ],
        axis=1,
    )
    host, rows = operator_values(op, keys)
    worst, nonzero = compare_moves(host, rows, np.arange(norb), rng, 1000)
    assert worst <= 1e-14
    assert min(nonzero) > 500


@pytest.fixture(scope="module")
def fe4s4_operator(tmp_path_factory):
    """The Fe4S4 (36 orbitals, 27 + 27 electrons) qubit operator from the bundled compressed FCIDUMP."""
    path = tmp_path_factory.mktemp("fe4s4") / "fcidump_Fe4S4_MO.txt"
    path.write_bytes(lzma.decompress((FE4S4 / "fcidump_Fe4S4_MO.txt.xz").read_bytes()))
    return fcidump_to_fq_fermionic_op(str(path)).extended_jw_transformation()


@pytest.mark.parametrize("sample", ["head", "uniform", "random"])
def test_tables_equal_terms_on_fe4s4(fe4s4_operator, sample):
    """1000 determinants of the Fe4S4 1e9 Cartesian subspace (most important block, evenly spaced, random):
    the coefficient tables equal the operator terms for every excitation level."""
    with lzma.open(FE4S4 / f"fe4s4_1000_{sample}.txt.xz", "rt") as handle:
        text = np.array(handle.read().split(), dtype="U72")
    beta = np.array([int(s[:36], 2) for s in text], dtype=np.uint64)
    alpha = np.array([int(s[36:], 2) for s in text], dtype=np.uint64)
    host, rows = operator_values(fe4s4_operator, np.stack([alpha, beta], axis=1))
    assert [int(w).bit_count() for w in rows[0]] == [27, 27]
    rng = np.random.default_rng(10)
    worst, nonzero = compare_moves(host, rows, np.arange(36), rng, 1000)
    assert worst <= 1e-14
    assert min(nonzero) > 500


def test_term_elements_equal_the_second_quantization_reference():
    orbitals, keys = CASES["half_filled"]()
    keys = np.unique(keys, axis=0)[:60]
    terms = hermitian_terms(orbitals, 5, [0, 1, 2, orbitals - 2, orbitals - 1])
    op = fq.FermionicOperator(2 * orbitals, terms).extended_jw_transformation()
    host, rows = operator_values(op, keys)
    count = len(rows)
    matrix = np.stack([reference_matvec(terms, rows, np.eye(count)[k], orbitals) for k in range(count)], axis=1)
    out = np.repeat(rows, count, axis=0)
    source = np.tile(rows, (count, 1))
    off_diagonal = matrix - np.diag(np.diag(matrix))
    for got in (host.term_elements(out, source), host.table_elements(out, source)):
        got = got.reshape(count, count)
        np.testing.assert_allclose(got - np.diag(np.diag(got)), off_diagonal, rtol=0, atol=1e-12)
    np.testing.assert_allclose(host.diagonal_view(), np.diag(matrix), rtol=0, atol=1e-12)
    assert np.count_nonzero(matrix) > count
