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

"""Spin penalties H + lambda S^2 on the GPU operator.

S^2's spin-flip terms move alpha j -> i together with beta i -> j, so their alpha-beta groups have one value
for opposite-direction moves and another for same-direction moves. The GPU tables keep the same-direction
value and the spin-flip correction adds the difference (fulqrum/gpu/distributed/spin_flip.py).

Sectors with N_alpha != N_beta target the lowest spin of the sector, S = (N_alpha - N_beta) / 2, with the
linear penalty lambda (S^2 - S(S + 1)), as PySCF's fix_spin_ does there.

Above 64 orbitals per sector, strings take two 64-bit words. The tests place the hydrogen chains on orbitals
across the word boundary and on the lowest and highest orbitals, and also force two words on the small
sectors.
"""

import itertools

import numpy as np
import pytest

import fulqrum as fq
from fulqrum.gpu.distributed.operator_check import (
    checked_cross_sector_table,
    spin_flip_corrections,
    unsupported_groups,
)
from fulqrum.gpu.common.wide import pack_values, with_words
from fulqrum.gpu.distributed.spin_flip import (
    build_spin_flip,
    correction_table,
    move_table,
)
from fulqrum.gpu.distributed.tile_tables import cross_sector_table
from fulqrum.test.test_type2_differential import (
    NORB,
    ORDERINGS,
    bitstring,
    make_operator,
)

pyscf = pytest.importorskip("pyscf")

LAMBDA = 0.2
# (hydrogen atoms = orbitals, (N_alpha, N_beta)); at least two electrons per sector for the GPU operator
SECTORS = [(4, (2, 2)), (6, (3, 3)), (5, (3, 2)), (6, (4, 2)), (7, (5, 2))]
# (orbitals per sector, the orbitals of the chain's atoms, (N_alpha, N_beta)): two words per string
WIDE = [
    (70, (60, 61, 62, 63, 64, 65), (3, 3)),
    (128, (0, 1, 63, 64, 126, 127), (4, 2)),
    (128, (2, 40, 63, 64, 127), (3, 2)),
]


def s_squared(norb):
    """S^2 for any S_z, term by term: S_- S_+ + S_z + S_z^2 (alpha orbital i -> mode i, beta -> i + norb)."""
    n = norb
    terms = []
    for i in range(n):
        terms.append(("1", [i + n], 1.0))
        terms.append(("11", [i, i + n], -1.0))
        for j in range(n):
            if i != j:
                terms.append(("++--", [i + n, j, i, j + n], -1.0))
        terms.append(("1", [i], 0.5))
        terms.append(("1", [i + n], -0.5))
    for i, j in itertools.product(range(n), repeat=2):
        for p, sp in ((i, 1.0), (i + n, -1.0)):
            for q, sq in ((j, 1.0), (j + n, -1.0)):
                if p == q:
                    terms.append(("1", [p], 0.25 * sp * sq))
                else:
                    terms.append(("11", [p, q], 0.25 * sp * sq))
    return fq.FermionicOperator(2 * n, terms)


def chain_integrals(n_atoms):
    from pyscf import ao2mo, gto, scf

    mol = gto.M(
        atom="; ".join(f"H 0 0 {0.9 * k}" for k in range(n_atoms)),
        basis="sto-3g",
        spin=n_atoms % 2,
        verbose=0,
    )
    mf = (scf.ROHF if n_atoms % 2 else scf.RHF)(mol).run()
    # The sign of each orbital is arbitrary and can differ between processes;
    # fix it, so that every MPI rank builds the same Hamiltonian.
    coeff = mf.mo_coeff
    first = np.argmax(np.abs(coeff) > 1e-6, axis=0)
    coeff = coeff * np.sign(coeff[first, np.arange(coeff.shape[1])])
    h1 = coeff.T @ mf.get_hcore() @ coeff
    h2 = ao2mo.restore(1, ao2mo.kernel(mol, coeff), mol.nao)
    return np.ascontiguousarray(h1), np.ascontiguousarray(h2)


def sector_strings(norb, electrons):
    return sorted(
        bitstring(occ, norb) for occ in itertools.combinations(range(norb), electrons)
    )


def penalised_operator(n_atoms, lam=LAMBDA):
    """H + lam S^2 of a hydrogen chain, one orbital per atom."""
    from fulqrum.convert import integrals_to_fq_fermionic_op

    h1, h2 = chain_integrals(n_atoms)
    op = integrals_to_fq_fermionic_op(h1, h2)
    if lam:
        op = op + s_squared(n_atoms) * lam
    return op


def subspace_hamiltonian(op, alpha, beta):
    """``op`` as a type-2 SubspaceHamiltonian on the strings (no constant terms)."""
    qubit_op = op.extended_jw_transformation()
    qubit_op, _ = qubit_op.remove_constant_terms()
    qubit_op.set_type(2)
    return fq.SubspaceHamiltonian(qubit_op, fq.Subspace([alpha, beta]))


def penalised_hamiltonian(n_atoms, nelec, lam=LAMBDA):
    """H + lam S^2 on the full sector, with its alpha and beta strings."""
    alpha, beta = sector_strings(n_atoms, nelec[0]), sector_strings(n_atoms, nelec[1])
    return (
        subspace_hamiltonian(penalised_operator(n_atoms, lam), alpha, beta),
        alpha,
        beta,
    )


def nudged_hamiltonian(n_atoms, nelec, lam=LAMBDA):
    """H + lam S^2 with one direction of a single excitation changed by 1e-8, with the full-sector strings.

    The subspace's own operator tables then fail their Hermiticity check and put every group in the generic tier,
    while the group check (unsupported_groups) still accepts the operator.
    """
    alpha, beta = sector_strings(n_atoms, nelec[0]), sector_strings(n_atoms, nelec[1])
    nudge = fq.FermionicOperator(2 * n_atoms, [("+-", [0, 2], 1e-8)])
    return (
        subspace_hamiltonian(penalised_operator(n_atoms, lam) + nudge, alpha, beta),
        alpha,
        beta,
    )


def placed(op, width, orbitals):
    """``op`` on len(orbitals) orbitals, with orbital k moved to orbitals[k] of ``width`` (block layout)."""
    modes = list(orbitals) + [width + p for p in orbitals]
    terms = [
        (kinds, [modes[index] for index in indices], complex(*coeff))
        for kinds, indices, coeff in op.to_dict()["terms"]
    ]
    return fq.FermionicOperator(2 * width, terms)


def placed_hamiltonians(nelec, width, orbitals, lam=LAMBDA):
    """H + lam S^2 of a chain with one atom per orbital in ``orbitals``, on len(orbitals) and on ``width``
    orbitals per sector. The two share the order of their strings, so their matrices are equal.

    Returns the narrow and wide SubspaceHamiltonians, and the wide alpha and beta strings.
    """
    n_atoms = len(orbitals)
    narrow, alpha, beta = penalised_hamiltonian(n_atoms, nelec, lam)

    def place(text):
        return bitstring(
            [orbitals[k] for k in range(n_atoms) if text[-1 - k] == "1"], width
        )

    wide_alpha, wide_beta = [place(s) for s in alpha], [place(s) for s in beta]
    op = placed(penalised_operator(n_atoms, lam), width, orbitals)
    return (
        narrow,
        subspace_hamiltonian(op, wide_alpha, wide_beta),
        wide_alpha,
        wide_beta,
    )


def pyscf_reference(n_atoms, nelec):
    """PySCF's fix_spin_ ground state at the lowest spin of the sector: energy, <S^2> and S(S + 1)."""
    from pyscf import fci

    spin = 0.5 * (nelec[0] - nelec[1])
    ss = spin * (spin + 1)
    h1, h2 = chain_integrals(n_atoms)
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=LAMBDA, ss=ss)
    solver.conv_tol = 1e-12
    energy, vector = solver.kernel(h1, h2, n_atoms, nelec)
    return energy, fci.spin_op.spin_square(vector, n_atoms, nelec)[0], ss


# ----------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("n_atoms,nelec", SECTORS)
def test_spin_penalty_groups_need_and_get_the_correction(n_atoms, nelec):
    hsub, _, _ = penalised_hamiltonian(n_atoms, nelec)
    pairs = n_atoms * (n_atoms - 1) // 2
    refused = unsupported_groups(hsub.spmv, n_atoms)
    assert len(refused) == pairs
    assert {reason for _g, _f, reason in refused} == {"direction_dependent_cross_value"}
    assert unsupported_groups(hsub.spmv, n_atoms, spin_flips=True) == []
    corrections = spin_flip_corrections(hsub.spmv, n_atoms)
    assert sorted(corrections) == list(itertools.combinations(range(n_atoms), 2))
    np.testing.assert_allclose(list(corrections.values()), -LAMBDA, rtol=0, atol=1e-12)


def test_alpha_beta_coefficients_come_from_the_checked_tables():
    hsub, _, _ = penalised_hamiltonian(4, (2, 2))
    nudged, _, _ = nudged_hamiltonian(4, (2, 2))
    diagnostics = nudged.spmv._cpu_diagnostics()
    assert diagnostics["tp_groups"] == 0 and diagnostics["residual_groups"] > 0
    assert unsupported_groups(nudged.spmv, 4, spin_flips=True) == []
    assert spin_flip_corrections(nudged.spmv, 4) == spin_flip_corrections(hsub.spmv, 4)
    # The subspace's tables hold no cross-sector values; the checked tables hold the usual ones.
    expected = cross_sector_table(hsub.spmv)
    assert np.abs(expected).max() > 0.1
    np.testing.assert_array_equal(cross_sector_table(nudged.spmv), 0.0)
    np.testing.assert_allclose(
        checked_cross_sector_table(nudged.spmv, 4), expected, rtol=0, atol=1e-14
    )
    np.testing.assert_array_equal(checked_cross_sector_table(hsub.spmv, 4), expected)


def test_operators_without_direction_dependence_have_no_corrections():
    hsub, _, _ = penalised_hamiltonian(4, (2, 2), lam=0.0)
    assert spin_flip_corrections(hsub.spmv, 4) == {}
    assert unsupported_groups(hsub.spmv, 4, spin_flips=True) == []


@pytest.mark.parametrize("kind", ["aabb_random", "aabb_partial"])
def test_other_direction_dependent_groups_stay_refused(kind):
    alpha, beta = ORDERINGS["block"]
    halves = [bitstring(occ, NORB) for occ in itertools.combinations(range(NORB), 2)]
    qubit_op = make_operator(kind, alpha, beta).extended_jw_transformation()
    spmv = fq.SubspaceHamiltonian(qubit_op, fq.Subspace([halves, halves])).spmv
    reasons = {r for _g, _f, r in unsupported_groups(spmv, NORB, spin_flips=True)}
    assert reasons == {"direction_dependent_cross_value"}


@pytest.mark.parametrize("width,words", [(6, 1), (6, 2), (128, 2)])
def test_move_table_matches_brute_force(width, words):
    orbitals = range(6) if width == 6 else (0, 1, 63, 64, 126, 127)
    every = [
        sum(1 << orbitals[k] for k in occ)
        for occ in itertools.combinations(range(len(orbitals)), 3)
    ]
    picks = np.random.RandomState(3).choice(len(every), 14, replace=False)
    keep = sorted(every[p] for p in picks)
    strings = with_words(pack_values(keep, width), words)
    assert strings.shape == ((14,) if words == 1 else (14, words))
    table = move_table(strings[2:9], strings, width)
    for r, row in enumerate(keep[2:9]):
        occupied = [p for p in range(width) if row >> p & 1]
        empty = [p for p in range(width) if not row >> p & 1]
        assert table.shape[1:] == (len(occupied), len(empty))
        for k, j in enumerate(occupied):
            for m, i in enumerate(empty):
                target = row ^ (1 << j) ^ (1 << i)
                if target not in keep:
                    assert table[r, k, m] == 0
                    continue
                lo, hi = min(i, j), max(i, j)
                between = bin(row & (((1 << hi) - 1) & ~((1 << (lo + 1)) - 1))).count(
                    "1"
                )
                assert table[r, k, m] == (-1) ** between * (keep.index(target) + 1)


def test_spin_flip_tables_take_the_word_count_of_the_strings():
    strings = pack_values([0b111, 0b1011, 0b1101, (1 << 127) | 0b11], 128)
    flip = build_spin_flip(
        {(2, 127): -LAMBDA},
        strings,
        strings,
        (1, 3),
        (0, 4),
        128,
        128,
        lambda array, dtype: np.asarray(array, dtype=dtype),
    )
    assert flip.key_words == 2 and flip.num_orbitals == 128
    assert (flip.alpha_electrons, flip.beta_electrons) == (3, 3)
    np.testing.assert_array_equal(
        flip.alpha_moves, move_table(strings[1:3], strings, 128)
    )
    with pytest.raises(ValueError, match="same number of words"):
        build_spin_flip(
            {(0, 1): -LAMBDA}, strings, strings[:, 0], (0, 1), (0, 1), 128, 128, None
        )


@pytest.mark.parametrize("width,orbitals,nelec", WIDE)
def test_spin_penalty_corrections_above_64_orbitals(width, orbitals, nelec):
    narrow, wide, _, _ = placed_hamiltonians(nelec, width, orbitals)
    assert unsupported_groups(wide.spmv, width, spin_flips=True) == []
    corrections = spin_flip_corrections(wide.spmv, width)
    assert sorted(corrections) == list(itertools.combinations(orbitals, 2))
    np.testing.assert_allclose(list(corrections.values()), -LAMBDA, rtol=0, atol=1e-12)
    x = np.random.RandomState(5).uniform(-1.0, 1.0, narrow.shape[0])
    np.testing.assert_allclose(wide @ x, narrow @ x, rtol=0, atol=1e-12)


def test_correction_table_uses_the_gpu_pair_order():
    norb = 5
    table = correction_table({(1, 3): 2.0, (4, 0): -1.0}, norb)
    gpu_pair = lambda low, high: low * (2 * norb - low - 1) // 2 + (high - low - 1)  # noqa: E731
    expected = np.zeros(norb * (norb - 1) // 2)
    expected[gpu_pair(1, 3)] = 2.0
    expected[gpu_pair(0, 4)] = -1.0
    np.testing.assert_array_equal(table, expected)


# ----------------------------------------------------------------------------- GPU


def _grids(size):
    return [(p, size // p) for p in range(1, size + 1) if size % p == 0]


def check_gpu_matvec(hsub, alpha, beta, ranks, words, reference):
    """The tile operator on every process grid of ``ranks`` in-process ranks against ``reference`` @ x."""
    pytest.importorskip("cupy")
    pytest.importorskip("mpi4py")
    from fulqrum.gpu.distributed.dist_matvec_tile_resident import (
        TileGPUResidentHamiltonian,
    )
    from fulqrum.test.conftest import assemble_tiles, run_local_ranks

    pairs = len(spin_flip_corrections(hsub.spmv, len(alpha[0])))
    x = np.random.RandomState(11).uniform(-1.0, 1.0, hsub.shape[0])
    expected = reference @ x
    for grid in _grids(ranks):

        def body(comm):
            gpu = TileGPUResidentHamiltonian(
                hsub, alpha, beta, comm=comm, process_grid=grid, comm_backend="inproc"
            )
            assert gpu.construction_timing.get("spin_flip_pairs") == pairs
            assert gpu.construction_timing.get("key_words") == [words, words]
            tile = x.reshape(gpu._n_b, gpu._n_a)[gpu._b0 : gpu._b1, gpu._a0 : gpu._a1]
            local = gpu._matvec(np.ascontiguousarray(tile).ravel())
            return (gpu._a0, gpu._a1, gpu._b0, gpu._b1), np.asarray(local)

        result = assemble_tiles(run_local_ranks(ranks, body), len(alpha), len(beta))
        error = np.linalg.norm(result - expected) / np.linalg.norm(expected)
        assert error < 1e-12, (grid, error)


@pytest.mark.gpu
@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("cliques", ["1", "0"])
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("n_atoms,nelec", SECTORS)
def test_gpu_matvec_with_spin_penalty_matches_cpu(
    monkeypatch, n_atoms, nelec, ranks, cliques, words
):
    monkeypatch.setenv("FQ_AABB_CLIQUE_ENABLE", cliques)
    monkeypatch.setenv("FQ_FORCE_KEY_WORDS", str(words))
    hsub, alpha, beta = penalised_hamiltonian(n_atoms, nelec)
    assert (
        len(spin_flip_corrections(hsub.spmv, n_atoms)) == n_atoms * (n_atoms - 1) // 2
    )
    check_gpu_matvec(hsub, alpha, beta, ranks, words, hsub)


@pytest.mark.gpu
@pytest.mark.parametrize("cliques", ["1", "0"])
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("width,orbitals,nelec", WIDE)
def test_gpu_matvec_with_spin_penalty_above_64_orbitals(
    monkeypatch, width, orbitals, nelec, ranks, cliques
):
    monkeypatch.setenv("FQ_AABB_CLIQUE_ENABLE", cliques)
    narrow, wide, alpha, beta = placed_hamiltonians(nelec, width, orbitals)
    check_gpu_matvec(wide, alpha, beta, ranks, 2, narrow)


@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("n_atoms,nelec", [(4, (2, 2)), (5, (3, 2))])
def test_gpu_matvec_with_spin_penalty_when_the_subspace_tables_are_generic(
    n_atoms, nelec, ranks
):
    hsub, alpha, beta = nudged_hamiltonian(n_atoms, nelec)
    assert hsub.spmv._cpu_diagnostics()["tp_groups"] == 0
    check_gpu_matvec(hsub, alpha, beta, ranks, 1, hsub)


def check_gpu_eigenpair(hsub, s2_op, alpha, beta, n_atoms, nelec, workers):
    """The lowest eigenpair of H + lambda S^2 on GPUHamiltonian against PySCF's fix_spin_."""
    cupy = pytest.importorskip("cupy")
    from scipy.sparse.linalg import eigsh

    from fulqrum.gpu import GPUHamiltonian

    e_pyscf, s2_pyscf, ss = pyscf_reference(n_atoms, nelec)
    device = int(cupy.cuda.runtime.getDevice())
    gpu = GPUHamiltonian(hsub, gpu_ids=(device,) * workers)
    values, vectors = eigsh(gpu, k=1, which="SA", tol=1e-12)
    vector = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    # PySCF's linear penalty is lambda (S^2 - ss); the operator here is H + lambda S^2.
    assert abs(values[0] - LAMBDA * ss - e_pyscf) < 1e-9

    s2_qubit = s2_op.extended_jw_transformation()
    s2_qubit.set_type(2)
    s2_sub = fq.SubspaceHamiltonian(s2_qubit, fq.Subspace([alpha, beta]))
    s2 = float(vector @ (s2_sub @ vector))
    assert abs(s2 - ss) < 1e-6
    assert abs(s2 - s2_pyscf) < 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("n_atoms,nelec", SECTORS)
def test_gpu_spin_penalty_eigenpairs_match_pyscf(n_atoms, nelec, workers):
    hsub, alpha, beta = penalised_hamiltonian(n_atoms, nelec)
    check_gpu_eigenpair(hsub, s_squared(n_atoms), alpha, beta, n_atoms, nelec, workers)


@pytest.mark.gpu
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("width,orbitals,nelec", WIDE)
def test_gpu_spin_penalty_eigenpairs_above_64_orbitals(width, orbitals, nelec, workers):
    _, wide, alpha, beta = placed_hamiltonians(nelec, width, orbitals)
    s2_op = placed(s_squared(len(orbitals)), width, orbitals)
    check_gpu_eigenpair(wide, s2_op, alpha, beta, len(orbitals), nelec, workers)


@pytest.mark.mpi
@pytest.mark.gpu
@pytest.mark.parametrize(
    "n_atoms,nelec,placement",
    [
        (6, (3, 3), None),
        (5, (3, 2), None),
        (6, (4, 2), None),
        (6, (4, 2), (128, (0, 1, 63, 64, 126, 127))),
    ],
)
def test_mpi_spin_penalty_matches_cpu_and_pyscf(n_atoms, nelec, placement):
    """One GPU per MPI rank (``mpirun -n 2`` or more): matvec and eigenpair of H + lambda S^2.

    With a placement (orbitals per sector, the chain's orbitals), the strings take two words.
    """
    MPI = pytest.importorskip("mpi4py.MPI")
    cupy = pytest.importorskip("cupy")
    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("needs at least 2 MPI ranks; run under mpirun")
    from fulqrum.gpu import DistributedMPIGPUHamiltonian, distributed_primme_eigsh
    from fulqrum.gpu.distributed import _collective
    from fulqrum.test.conftest import assemble_tiles

    _collective.reset_for_testing()
    local_rank = comm.Split_type(MPI.COMM_TYPE_SHARED).Get_rank()
    device = local_rank % cupy.cuda.runtime.getDeviceCount()
    cupy.cuda.Device(device).use()
    if placement is None:
        hsub, alpha, beta = penalised_hamiltonian(n_atoms, nelec)
        reference = hsub
    else:
        reference, hsub, alpha, beta = placed_hamiltonians(nelec, *placement)
    ham = DistributedMPIGPUHamiltonian(hsub, comm=comm, gpu_ids=(device,))
    pairs = n_atoms * (n_atoms - 1) // 2
    assert ham.construction_timing.get("spin_flip_pairs") == pairs

    x = np.random.RandomState(11).uniform(-1.0, 1.0, hsub.shape[0])
    tile = x.reshape(ham._n_b, ham._n_a)[ham._b0 : ham._b1, ham._a0 : ham._a1]
    local = np.asarray(ham._matvec(np.ascontiguousarray(tile).ravel()))
    pieces = comm.allgather(((ham._a0, ham._a1, ham._b0, ham._b1), local))
    result = assemble_tiles(pieces, len(alpha), len(beta))
    expected = reference @ x
    assert np.linalg.norm(result - expected) / np.linalg.norm(expected) < 1e-12

    e_pyscf, _, ss = pyscf_reference(n_atoms, nelec)
    diag = np.asarray(ham.diag_local)
    lowest = comm.allreduce(float(diag.min()) if diag.size else np.inf, op=MPI.MIN)
    v0 = np.zeros(diag.size)
    if diag.size and diag.min() == lowest:
        v0[int(diag.argmin())] = 1.0
    values, _ = distributed_primme_eigsh(
        ham,
        k=1,
        tol=1e-9,
        which="SA",
        precond_diag_local=diag,
        v0_local=v0,
        energy_tol=1e-13,
        gpu=True,
    )
    # PySCF's linear penalty is lambda (S^2 - ss); the operator here is H + lambda S^2.
    assert abs(float(np.asarray(values)[0]) - LAMBDA * ss - e_pyscf) < 1e-8
    comm.Barrier()
