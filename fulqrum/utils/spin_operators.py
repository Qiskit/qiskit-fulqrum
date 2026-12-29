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

"""Spin operators and spin penalties.

The functions in this module build the spin operators ``S_z``, ``S_+``, ``S_-``, and
``S^2``, and add a spin penalty to a Hamiltonian, so that an eigensolver finds the
lowest state with a target total spin ``s``. The penalty is the penalty of the
``fci.addons.fix_spin_`` function of PySCF:

* The linear penalty ``lam * (S^2 - s(s+1))``, when ``s`` is the lowest spin of the
  electron sector, ``|num_a - num_b| / 2``.
* The quadratic penalty ``lam * (S^2 - s(s+1))^2``, for any other target spin.

Three functions build the penalized Hamiltonian:

* :func:`make_spin_penalized_fermionic_op` returns a ``FermionicOperator``.
* :func:`make_spin_penalized_operator` returns a
  ``scipy.sparse.linalg.LinearOperator`` that applies ``H`` and ``S^2`` after their
  projection onto a subspace.
* :func:`make_spin_penalized_csr` returns a ``scipy.sparse`` CSR matrix.

In a subspace that is closed under ``S^2``, such as a full electron sector, the three
functions give the same operator. In a truncated subspace, the three functions give
the same linear penalty, but different quadratic penalties.
:func:`make_spin_penalized_fermionic_op` squares ``S^2`` before the projection onto
the subspace. :func:`make_spin_penalized_operator` and
:func:`make_spin_penalized_csr` square ``S^2`` after the projection, as PySCF does in
a selected configuration interaction calculation.

The function :func:`spin_penalty_expectations` returns ``<S^2>`` and ``<H>`` of an
eigenvector of a penalized Hamiltonian.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from ..core.fermi_operator import FermionicOperator


def s_z_fermionic_op(num_orbitals):
    """Build the ``S_z`` operator on ``2 * num_orbitals`` modes.

    The alpha (spin-up) orbitals are the modes ``0`` to ``num_orbitals - 1``, and the
    beta (spin-down) orbitals are the next ``num_orbitals`` modes. The operators that
    ``integrals_to_fq_fermionic_op`` returns use the same order.

    Parameters:
        num_orbitals (int): Number of spatial orbitals ``N``.

    Returns:
        FermionicOperator: The operator ``S_z = (N_alpha - N_beta) / 2``.
    """
    n = num_orbitals
    terms = [("1", [p], 0.5) for p in range(n)]  # + 1/2 n_{pa}
    terms += [("1", [p + n], -0.5) for p in range(n)]  # - 1/2 n_{pb}
    return FermionicOperator(2 * n, terms)


def s_plus_fermionic_op(num_orbitals):
    """Build the spin-raising operator ``S_+`` on ``2 * num_orbitals`` modes.

    The alpha orbitals come first, as in :func:`s_z_fermionic_op`.

    Parameters:
        num_orbitals (int): Number of spatial orbitals ``N``.

    Returns:
        FermionicOperator: The operator ``S_+``, which is the sum over the orbitals
        ``p`` of ``a^dagger_{p, alpha} a_{p, beta}``.
    """
    n = num_orbitals
    return FermionicOperator(2 * n, [("+-", [p, p + n], 1.0) for p in range(n)])


def s_minus_fermionic_op(num_orbitals):
    """Build the spin-lowering operator ``S_-`` on ``2 * num_orbitals`` modes.

    The alpha orbitals come first, as in :func:`s_z_fermionic_op`.

    Parameters:
        num_orbitals (int): Number of spatial orbitals ``N``.

    Returns:
        FermionicOperator: The operator ``S_-``, which is the sum over the orbitals
        ``p`` of ``a^dagger_{p, beta} a_{p, alpha}``.
    """
    n = num_orbitals
    return FermionicOperator(2 * n, [("+-", [p + n, p], 1.0) for p in range(n)])


def s_squared_fermionic_op(num_orbitals):
    """Build the total-spin operator ``S^2`` on ``2 * num_orbitals`` modes.

    The eigenvalues of ``S^2`` are ``s(s+1)``, for the total spin ``s``. The alpha
    orbitals come first, as in :func:`s_z_fermionic_op`. To get ``S^2`` after the
    extended Jordan-Wigner transformation, use :func:`s_squared_qubit_op`.

    Parameters:
        num_orbitals (int): Number of spatial orbitals ``N``.

    Returns:
        FermionicOperator: The operator ``S^2 = S_- S_+ + S_z^2 + S_z``.
    """
    s_z = s_z_fermionic_op(num_orbitals)
    s_plus = s_plus_fermionic_op(num_orbitals)
    s_minus = s_minus_fermionic_op(num_orbitals)
    return s_minus @ s_plus + s_z @ s_z + s_z


def s_squared_qubit_op(num_orbitals, operator_type=2):
    """Build the ``S^2`` operator as a ``QubitOperator`` on ``2 * num_orbitals`` qubits.

    The operator is :func:`s_squared_fermionic_op` after the extended Jordan-Wigner
    transformation. To project the operator onto a subspace, use
    ``SubspaceHamiltonian``.

    Parameters:
        num_orbitals (int): Number of spatial orbitals ``N``.
        operator_type (int): Fulqrum operator type, ``1`` or ``2``. Both types give the
            same matrix on a subspace. The GPU operators need type ``2``, the default.

    Returns:
        QubitOperator: The ``S^2`` operator.
    """
    op = s_squared_fermionic_op(num_orbitals).extended_jw_transformation()
    op.set_type(operator_type)
    return op


def make_spin_penalized_fermionic_op(
    hamiltonian,
    num_orbitals,
    num_a,
    num_b,
    target_s=None,
    lam=0.2,
):
    """Add a spin penalty to a Hamiltonian, as a single ``FermionicOperator``.

    The penalty is linear when ``target_s`` is the lowest spin of the electron sector,
    and quadratic otherwise, as :func:`use_quadratic_penalty` describes. In a
    truncated subspace, the quadratic penalty of this function differs from the
    quadratic penalty of :func:`make_spin_penalized_operator` and PySCF, because this
    function squares ``S^2`` before the projection onto the subspace. For a quadratic
    penalty in a truncated subspace, use :func:`make_spin_penalized_operator`.

    Parameters:
        hamiltonian (FermionicOperator): The Hamiltonian.
        num_orbitals (int): Number of spatial orbitals ``N``.
        num_a (int): Number of spin-up (alpha) electrons.
        num_b (int): Number of spin-down (beta) electrons.
        target_s (float or None): Target total spin ``s``. The default, ``None``,
            targets the lowest spin of the sector, ``|num_a - num_b| / 2``, with the
            linear penalty.
        lam (float): Penalty weight ``lambda``, in the energy units of the
            Hamiltonian. Defaults to ``0.2``.

    Returns:
        FermionicOperator: The operator ``hamiltonian + lam * (S^2 - s(s+1))``, or
        ``hamiltonian + lam * (S^2 - s(s+1))^2`` for the quadratic penalty.
    """
    target_s = _target_spin(num_a, num_b, target_s)
    num_qubits = 2 * num_orbitals
    s2 = s_squared_fermionic_op(num_orbitals)
    ss = target_s * (target_s + 1.0)
    # (S^2 - ss I) as a fermionic operator (identity is the empty-string term).
    dev = s2 + FermionicOperator(num_qubits, [("", [], -ss)])
    penalty = dev @ dev if use_quadratic_penalty(num_a, num_b, target_s) else dev
    return hamiltonian + lam * penalty


def use_quadratic_penalty(num_a, num_b, target_s):
    """Return whether a target spin uses the quadratic spin penalty.

    The linear penalty ``lam * (S^2 - s(s+1))`` raises only the states with a spin
    higher than ``s``, so the linear penalty applies only when ``s`` is the lowest
    spin of the electron sector, ``|num_a - num_b| / 2``. Any other target spin uses
    the quadratic penalty ``lam * (S^2 - s(s+1))^2``. The ``fci.addons.fix_spin``
    function of PySCF uses the same rule.

    Parameters:
        num_a (int): Number of spin-up (alpha) electrons.
        num_b (int): Number of spin-down (beta) electrons.
        target_s (float): Target total spin ``s``.

    Returns:
        bool: ``True`` for the quadratic penalty, and ``False`` for the linear
        penalty.
    """
    sz = abs(num_a - num_b) * 0.5
    ss = target_s * (target_s + 1.0)
    # PySCF uses the linear form when ss < sz*(sz+1) + 0.1 (target is the lowest
    # spin of the sector); otherwise the quadratic form.
    return ss >= sz * (sz + 1.0) + 0.1


def make_spin_penalized_operator(
    h_operator,
    s2_operator,
    num_a,
    num_b,
    target_s=None,
    lam=0.2,
):
    """Add a spin penalty to a projected Hamiltonian, as a ``LinearOperator``.

    The operator applies ``h_operator`` and ``s2_operator`` separately, and applies
    ``s2_operator`` twice for the quadratic penalty. The quadratic penalty therefore
    squares ``S^2`` after the projection onto the subspace, as PySCF does in a
    selected configuration interaction calculation. For a quadratic penalty in a
    truncated subspace, use this function.

    Parameters:
        h_operator: The Hamiltonian, projected onto a subspace. Any operator with a
            ``matvec`` method and a ``shape`` works, for example a
            ``SubspaceHamiltonian`` or its sparse-matrix form from
            ``to_csr_linearoperator_fast()``.
        s2_operator: The ``S^2`` operator, projected onto the same subspace.
        num_a (int): Number of spin-up (alpha) electrons.
        num_b (int): Number of spin-down (beta) electrons.
        target_s (float or None): Target total spin ``s``, for example ``0`` for a
            singlet, ``0.5`` for a doublet, or ``1`` for a triplet. The default,
            ``None``, targets the lowest spin of the sector, ``|num_a - num_b| / 2``.
        lam (float): Penalty weight ``lambda``, in the energy units of the
            Hamiltonian. Defaults to ``0.2``. A higher weight imposes the spin more
            strongly.

    Returns:
        scipy.sparse.linalg.LinearOperator: The penalized Hamiltonian.

    Raises:
        ValueError: ``h_operator`` and ``s2_operator`` have different shapes.
    """
    target_s = _target_spin(num_a, num_b, target_s)
    if h_operator.shape != s2_operator.shape:
        raise ValueError(
            "h_operator and s2_operator must act on the same subspace; got shapes "
            f"{h_operator.shape} and {s2_operator.shape}."
        )

    ss = target_s * (target_s + 1.0)
    quadratic = use_quadratic_penalty(num_a, num_b, target_s)
    dim = h_operator.shape[0]
    # The penalty mixes a complex S^2 action into a possibly-real H; keep the
    # composite complex unless both inputs are real.
    is_real = getattr(h_operator, "dtype", np.dtype(complex)) == np.dtype(
        float
    ) and getattr(s2_operator, "dtype", np.dtype(complex)) == np.dtype(float)
    dtype = np.dtype(float) if is_real else np.dtype(complex)

    def matvec(x):
        x = np.asarray(x).reshape(dim)
        hv = h_operator.matvec(x)
        dev = s2_operator.matvec(x) - ss * x  # (S^2 - ss) v
        if quadratic:
            penalty = s2_operator.matvec(dev) - ss * dev  # (S^2 - ss)^2 v
        else:
            penalty = dev
        return np.asarray(hv).reshape(dim) + lam * penalty

    return LinearOperator((dim, dim), matvec=matvec, dtype=dtype)


def make_spin_penalized_csr(
    h_csr,
    s2_csr,
    num_a,
    num_b,
    target_s=None,
    lam=0.2,
):
    """Add a spin penalty to a projected Hamiltonian, as a sparse matrix.

    This function is the explicit form of :func:`make_spin_penalized_operator`. For
    the quadratic penalty, this function squares the ``S^2`` matrix, which can have
    many more nonzero entries than ``S^2``. The matrix-free
    :func:`make_spin_penalized_operator` does not form this product.

    Parameters:
        h_csr: The Hamiltonian, projected onto a subspace, as a ``scipy.sparse``
            matrix or a Fulqrum ``CSRLinearOperator``, for example from
            ``SubspaceHamiltonian.to_csr_linearoperator()``.
        s2_csr: The ``S^2`` operator, projected onto the same subspace, in the same
            form.
        num_a (int): Number of spin-up (alpha) electrons.
        num_b (int): Number of spin-down (beta) electrons.
        target_s (float or None): Target total spin ``s``. The default, ``None``,
            targets the lowest spin of the sector, ``|num_a - num_b| / 2``, with the
            linear penalty.
        lam (float): Penalty weight ``lambda``, in the energy units of the
            Hamiltonian. Defaults to ``0.2``.

    Returns:
        scipy.sparse.csr_matrix: The penalized Hamiltonian.

    Raises:
        ValueError: ``h_csr`` and ``s2_csr`` have different shapes.
    """
    target_s = _target_spin(num_a, num_b, target_s)
    # Accept either a raw scipy sparse matrix or a Fulqrum CSRLinearOperator.
    h_mat = h_csr.matrix if hasattr(h_csr, "matrix") else h_csr
    s2_mat = s2_csr.matrix if hasattr(s2_csr, "matrix") else s2_csr
    if h_mat.shape != s2_mat.shape:
        raise ValueError(
            "h_csr and s2_csr must act on the same subspace; got shapes "
            f"{h_mat.shape} and {s2_mat.shape}."
        )

    ss = target_s * (target_s + 1.0)
    quadratic = use_quadratic_penalty(num_a, num_b, target_s)

    identity = sp.identity(h_mat.shape[0], dtype=s2_mat.dtype, format="csr")
    dev = sp.csr_matrix(s2_mat) - ss * identity  # (S^2 - ss I)
    penalty = dev @ dev if quadratic else dev

    return (sp.csr_matrix(h_mat) + lam * penalty).tocsr()


def _target_spin(num_a, num_b, target_s):
    """Return the given target spin, or the lowest spin of the sector."""
    return abs(num_a - num_b) * 0.5 if target_s is None else target_s


def spin_penalty_expectations(
    eigenvalue,
    vector,
    subspace,
    num_a,
    num_b,
    target_s=None,
    lam=0.2,
):
    """Return ``<S^2>`` and ``<H>`` of an eigenvector of a penalized Hamiltonian.

    The eigenvalue of a penalized Hamiltonian ``H + lam * P``, where ``P`` is the
    linear or quadratic penalty, includes the penalty. This function returns
    ``<S^2>`` of the eigenvector, and ``<H> = eigenvalue - lam * <P>``.

    The function computes ``<P>`` with ``S^2`` projected onto the subspace. The value
    of ``<H>`` is therefore exact for the linear penalty, and for the quadratic
    penalty of :func:`make_spin_penalized_operator` and
    :func:`make_spin_penalized_csr`. For the quadratic penalty of
    :func:`make_spin_penalized_fermionic_op`, the value is exact only in a subspace
    that is closed under ``S^2``, such as a full electron sector.

    Parameters:
        eigenvalue (float): Eigenvalue of the penalized Hamiltonian for ``vector``.
        vector (ndarray): The eigenvector, in the order of the determinants of
            ``subspace``.
        subspace (Subspace): The subspace of the calculation.
        num_a (int): Number of spin-up (alpha) electrons.
        num_b (int): Number of spin-down (beta) electrons.
        target_s (float or None): Target total spin ``s`` of the penalty. The
            default, ``None``, targets the lowest spin of the sector.
        lam (float): Penalty weight ``lambda`` of the penalty. Defaults to ``0.2``.

    Returns:
        dict: The dictionary ``{"s2": <S^2>, "energy": <H>}``.
    """
    from ..core.linear_operator import SubspaceHamiltonian

    target_s = _target_spin(num_a, num_b, target_s)
    ss = target_s * (target_s + 1.0)
    s2 = SubspaceHamiltonian(s_squared_qubit_op(subspace.width // 2), subspace)
    v = np.asarray(vector).ravel()
    norm = np.vdot(v, v).real
    dev = np.asarray(s2.matvec(v)).ravel() - ss * v
    s2_value = np.vdot(v, dev).real / norm + ss
    if use_quadratic_penalty(num_a, num_b, target_s):
        penalty = np.vdot(dev, dev).real / norm
    else:
        penalty = s2_value - ss
    return {"s2": float(s2_value), "energy": float(eigenvalue - lam * penalty)}
