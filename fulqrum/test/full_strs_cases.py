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

"""Lists and operators shared by the FullStrs tests."""

import itertools

import numpy as np

from fulqrum import FermionicOperator
from fulqrum.convert.integrals import integrals_to_fq_fermionic_op


def clustered_keys(rng, norb, num_alpha, num_beta, rows, pool):

    def pool_strings(count):
        spread = min(norb, count + 4)
        out = []
        for _ in range(pool):
            out.append(
                sum(1 << int(k) for k in rng.choice(spread, count, replace=False))
            )
        return np.array(out, dtype=np.uint64)

    alpha = pool_strings(num_alpha)[rng.integers(0, pool, rows)]
    beta = pool_strings(num_beta)[rng.integers(0, pool, rows)]
    return np.stack([alpha, beta], axis=1)


def random_operator(norb, seed, active=None):
    """Return the qubit operator of random 8-fold symmetric integrals in block layout."""
    rng = np.random.default_rng(seed)
    orbitals = np.arange(norb) if active is None else np.asarray(active)
    m = orbitals.size
    h_active = rng.normal(size=(m, m))
    h_active = 0.5 * (h_active + h_active.T)
    v_active = 0.1 * rng.normal(size=(m, m, m, m))
    v_active = v_active + v_active.transpose(1, 0, 2, 3)
    v_active = v_active + v_active.transpose(0, 1, 3, 2)
    v_active = v_active + v_active.transpose(2, 3, 0, 1)
    h = np.zeros((norb, norb))
    v = np.zeros((norb, norb, norb, norb))
    h[np.ix_(orbitals, orbitals)] = h_active
    v[np.ix_(orbitals, orbitals, orbitals, orbitals)] = v_active
    return integrals_to_fq_fermionic_op(h, v, constant=0.5).extended_jw_transformation()


def all_strings(norb, electrons):
    """Return every string with the given number of electrons."""
    return [
        sum(1 << k for k in occupied)
        for occupied in itertools.combinations(range(norb), electrons)
    ]


def clustered_case(seed, norb, num_alpha, num_beta):
    keys = clustered_keys(
        np.random.default_rng(seed), norb, num_alpha, num_beta, 3000, 60
    )
    return norb, np.unique(keys, axis=0)


def few_electron_case(norb, betas, share=1.0):
    """Return two alpha electrons on many orbitals, with the given beta strings."""
    keys = np.array(
        list(itertools.product(all_strings(norb, 2), betas)), dtype=np.uint64
    )
    return norb, keys[np.random.default_rng(5).random(len(keys)) < share]


CASES = {
    "half_filled": lambda: clustered_case(1, 10, 5, 4),
    "unequal_spins": lambda: clustered_case(2, 10, 7, 3),
    "few_electrons": lambda: clustered_case(3, 9, 2, 6),
    "no_beta_electrons": lambda: clustered_case(4, 8, 4, 0),
    "full_alpha": lambda: clustered_case(5, 6, 6, 3),
    "one_row": lambda: (6, np.array([[0b111, 0b11]], dtype=np.uint64)),
    "large_cliques": lambda: few_electron_case(26, [1, 2, 4]),
    "huge_cliques": lambda: few_electron_case(48, [1, 2, 4]),
    "wide_alpha_masks": lambda: few_electron_case(36, [1, 2, 4], 0.3),
    "wide_beta_masks": lambda: few_electron_case(8, [1 << k for k in range(40)], 0.7),
}
# Cases with their orbitals spread over more than 64 orbitals; see spread_case.
WIDE_CASES = [
    f"{case}_72"
    for case in ("half_filled", "unequal_spins", "large_cliques", "wide_alpha_masks")
]
# The most orbitals. Its tables take about 2 GB.
LARGEST_CASE = "half_filled_128"


def make_case(case, mixed=True):
    """Return the operator and the keys of a case.

    ``mixed=False`` gives an operator without two-body terms between the spins, so that the same-spin classes alone make
    the whole matrix-vector product.
    """
    if case not in CASES:
        name, norb = case.rsplit("_", 1)
        return spread_case(name, int(norb), mixed)
    norb, keys = CASES[case]()
    norb = max(norb, int(keys.max()).bit_length())
    active = np.unique(np.r_[: min(norb, 5), max(norb - 5, 0) : norb])
    if not mixed:
        return hermitian_operator(norb, 7, active, mixed=False), keys
    return random_operator(norb, 7, active=active), keys


def spread_case(case, wide_norb, mixed=True):
    """Return a case with its orbitals spread over ``wide_norb`` orbitals, as two-word keys."""
    norb, keys = CASES[case]()
    norb = max(norb, int(keys.max()).bit_length())
    position = np.arange(norb) * (wide_norb - 1) // (norb - 1)
    bits = keys[:, :, None] >> np.arange(norb, dtype=np.uint64) & np.uint64(1)
    words = np.zeros((len(keys), 2, 2), dtype=np.uint64)
    for k, at in enumerate(position):
        words[:, :, at // 64] |= bits[:, :, k] << np.uint64(at % 64)
    active = position[np.unique(np.r_[: min(norb, 5), max(norb - 5, 0) : norb])]
    return hermitian_operator(wide_norb, 7, active, mixed), words.reshape(-1, 4)


def hermitian_terms(norb, seed, orbitals=None, mixed=True):
    """Return the fermionic terms of a random real operator whose integrals differ by spin and have no other symmetry.

    Each term is ``(string, indices, value)``: ``"+-"`` is c+_p c_q and ``"++--"`` is c+_a c+_b c_c c_d, with the
    alpha spin orbital p at index p and the beta spin orbital p at index p + norb. Only ``orbitals``, all by default,
    have nonzero integrals. Without ``mixed``, the two-body terms act on one spin.
    """
    rng = np.random.default_rng(seed)
    orbitals = range(norb) if orbitals is None else [int(k) for k in orbitals]
    terms = []
    for p, q in itertools.product(orbitals, repeat=2):
        for shift in (0, norb):
            value = rng.normal()
            terms.append(("+-", [p + shift, q + shift], value))
            terms.append(("+-", [q + shift, p + shift], value))
    for p, q, r, s in itertools.product(orbitals, repeat=4):
        for one, two in ((0, 0), (0, norb), (norb, norb)) if mixed else ((0, 0), (norb, norb)):
            if one == two and (p == r or q == s):
                continue
            value = 0.1 * rng.normal()
            left, right = [p + one, r + two], [q + one, s + two]
            terms.append(("++--", left + right[::-1], value))
            terms.append(("++--", right + left[::-1], value))

    return terms


def hermitian_operator(norb, seed, orbitals=None, mixed=True):
    """Return the Jordan-Wigner qubit operator of ``hermitian_terms``."""
    terms = hermitian_terms(norb, seed, orbitals, mixed)

    return FermionicOperator(2 * norb, terms).extended_jw_transformation()


def _bits(positions):
    return sum(1 << int(k) for k in positions)


def _wide_keys(orbitals, rows):
    mask = (1 << 64) - 1
    if orbitals <= 64:
        return np.array(rows, dtype=np.uint64)

    return np.array([[a & mask, a >> 64, b & mask, b >> 64] for a, b in rows], dtype=np.uint64)


def dense_parent_terms(orbitals, electrons, betas, seed=21, parents=1):
    """Return the fermionic terms and the keys of ``dense_parent_case``."""
    rng = np.random.default_rng(seed)
    families = [sorted(rng.choice(orbitals, size=electrons + 1, replace=False).tolist()) for _ in range(parents)]
    other = sorted(rng.choice(orbitals, size=electrons + 1, replace=False).tolist())
    alphas = sorted({_bits(set(family) - {o}) for family in families for o in family})
    varying = other[:betas]
    beta_strings = sorted({_bits(set(other) - {o}) for o in varying})
    rows = [(a, b) for a in alphas for b in beta_strings if rng.random() < 0.6]
    active = sorted(set(sum((family[:4] + family[-4:] for family in families), []) + varying[:2] + varying[-2:]))

    return hermitian_terms(orbitals, 31, active), _wide_keys(orbitals, rows)


def dense_parent_case(orbitals, electrons, betas, seed=21, parents=1):
    """Return an operator and keys whose alpha strings are all the children of ``parents`` parents.

    The ``betas`` beta strings are children of another parent, so mixed cliques exist.
    """
    terms, keys = dense_parent_terms(orbitals, electrons, betas, seed, parents)

    return FermionicOperator(2 * orbitals, terms).extended_jw_transformation(), keys


def full_parent_case():
    """Return a 128-orbital case with 127 alpha electrons: one parent holds all 128 alpha strings, bit 127 included."""
    rng = np.random.default_rng(21)
    alphas = [_bits(set(range(128)) - {o}) for o in range(128)]
    betas = [_bits([o]) for o in range(40)]
    rows = [(a, b) for a in alphas for b in betas if rng.random() < 0.6]
    active = sorted({0, 1, 2, 3, 4, 5, 122, 123, 124, 125, 126, 127, 38, 39})

    return hermitian_operator(128, 31, active), _wide_keys(128, rows)


def many_beta_case():
    """Return a 128-orbital case in which all 128 one-electron beta strings share the empty parent."""
    rng = np.random.default_rng(21)
    alphas = [_bits([5, o]) for o in range(6, 26)]
    betas = [_bits([o]) for o in range(128)]
    rows = [(a, b) for a in alphas for b in betas if a in alphas[:2] or rng.random() < 0.6]
    active = sorted({5, 6, 7, 24, 25, 0, 1, 2, 3, 124, 125, 126, 127})

    return hermitian_operator(128, 31, active), _wide_keys(128, rows)


def class_relation(keys_a, keys_b, num_words, cls):
    """Return the boolean matrix of the pairs ``(i, j)`` of rows of ``keys_a`` and ``keys_b`` that class ``cls`` connects.

    Class 0 and 1 (alpha single, double): equal beta words and the alpha words differ in 2 or 4 bits. Classes 2 and 3
    are the same with the spins exchanged. Class 4 (mixed): the alpha words and the beta words each differ in 2 bits.
    Rows are ``num_words`` alpha words, then ``num_words`` beta words. Written without any library routine.
    """
    alpha = np.bitwise_count(keys_a[:, None, :num_words] ^ keys_b[None, :, :num_words]).sum(axis=2)
    beta = np.bitwise_count(keys_a[:, None, num_words:] ^ keys_b[None, :, num_words:]).sum(axis=2)
    if cls == 4:
        return (alpha == 2) & (beta == 2)
    same, moved = (beta, alpha) if cls < 2 else (alpha, beta)

    return (same == 0) & (moved == (2 if cls % 2 == 0 else 4))


def connected_pairs(keys, num_words, chunk=512):
    """Return, for each of the five classes, the sorted array of row pairs ``(i, j)``, ``i < j``, that the class connects."""
    keys = np.asarray(keys, dtype=np.uint64)
    out = []
    for cls in range(5):
        found = []
        for first in range(0, len(keys), chunk):
            rows, cols = np.nonzero(class_relation(keys[first : first + chunk], keys, num_words, cls))
            rows = rows + first
            keep = rows < cols
            found.append(np.column_stack((rows[keep], cols[keep])))
        pairs = np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)
        out.append(pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))] if len(pairs) else pairs)

    return out


def found_cliques(finder):
    """Return the cliques of each class that a ``CliqueFinder`` finds, as sorted tuples of its rows."""
    import cupy  # noqa: PLC0415

    stream = cupy.cuda.Stream(non_blocking=True)
    cliques = [[] for _ in range(5)]
    for cls, view in finder.clique_views(stream):
        base = finder._scratch.data.ptr
        offset = (view.offsets - base) // 4
        scratch = finder._scratch[: finder._scratch.size // 4 * 4].view(np.int32)
        offsets = scratch[offset : offset + view.num_cliques + 1].get(stream=stream)
        members = np.empty(view.num_members, dtype=np.int32)
        stream.synchronize()
        cupy.cuda.runtime.memcpy(
            members.ctypes.data, view.members, members.nbytes, cupy.cuda.runtime.memcpyDeviceToHost
        )
        assert offsets[0] == 0 and offsets[-1] == view.num_members
        for clique in np.split(members, offsets[1:-1]):
            cliques[cls].append(tuple(sorted(clique.tolist())))

    return cliques


def clique_pairs(cliques, keys, num_words):
    """Return, for each class, the row pairs ``(i, j)``, ``i < j``, inside its cliques that the device test accepts.

    The device test (``pair_counts``) is: alpha single, the alpha words differ; alpha double, they differ in 4 bits;
    beta likewise; mixed, both spins differ. A pair that sits in two cliques is listed twice, so uniqueness is a
    property of the returned arrays.
    """
    keys = np.asarray(keys, dtype=np.uint64)
    out = []
    for cls, rows_of in enumerate(cliques):
        found = []
        for clique in rows_of:
            members = np.array(clique, dtype=np.int64)
            first, second = np.triu_indices(len(members), k=1)
            low, high = members[first], members[second]
            diff = keys[low] ^ keys[high]
            alpha = np.bitwise_count(diff[:, :num_words]).sum(axis=1)
            beta = np.bitwise_count(diff[:, num_words:]).sum(axis=1)
            ok = [alpha != 0, alpha == 4, beta != 0, beta == 4, (alpha != 0) & (beta != 0)][cls]
            found.append(np.column_stack((low[ok], high[ok])))
        pairs = np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)
        out.append(pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))] if len(pairs) else pairs)

    return out


def labels_of(keys, norb):
    """Return the bit-string labels of ``(alpha, beta)`` rows, beta bits first."""
    return [format(int(beta), f"0{norb}b") + format(int(alpha), f"0{norb}b") for alpha, beta in keys]


def cpu_hamiltonian(op, keys, norb):
    """Return the core ``SubspaceHamiltonian`` on the rows of ``keys``, after a spot check of its row order."""
    import fulqrum as fq  # noqa: PLC0415

    labels = labels_of(keys, norb)
    hamiltonian = fq.SubspaceHamiltonian(op, fq.Subspace([list(labels)]))
    for index in np.linspace(0, len(labels) - 1, 7).astype(int):
        assert hamiltonian.get_n_th_bitstring(int(index)) == labels[index]

    return hamiltonian
