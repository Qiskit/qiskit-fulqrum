# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""PySCF conversion utilities"""

from pathlib import Path
import time
import numpy as np
from fulqrum.exceptions import FulqrumError
from ..core.qubit_operator cimport QubitOperator, QubitOperator_t
from ..core.fermi_operator cimport FermionicOperator, FermionicOperator_t

import logging
logger = logging.getLogger(__name__)

include "../core/includes/types.pxi"


def integrals_to_fq_fermionic_op(double_or_complex[:,::1] one_body_integrals, double_or_complex[:,:,:,::1] two_body_integrals, 
                                 complex constant=0, double EQ_TOLERANCE=1e-12, int optype=0):
    """Convert one- and two-body integrals as numpy arrays into Fulqrum
        fermionic operator.

    Parameters:
        one_body_integrals (np.ndarray): One body integrals.
        two_body_integrals (np.ndarray): Two body integrals. The integrals must
            be in chemist's notation (a_p^ a_q a_r^ a_s) as used by PySCF.
        constant (float or complex): A constant term such as nuclear repulsion energy.
        EQ_TOLERANCE (float): Equality tolerance.
        optype (int): Output operator type, 0 = FermionicOperator, 1 = QubitOperator

    Returns:
        FermionicOperator: Converted operator, optype=0
        QubitOperator: Converted operator, optype=1
    """
    two_body_integrals = np.ascontiguousarray(np.asarray(two_body_integrals).transpose(0, 2, 3, 1))
    # Go to flat arrays in prep for doing calculation in C++
    cdef double_or_complex[::1] flat_one_body_integrals = np.asarray(one_body_integrals).ravel()
    cdef double_or_complex[::1] flat_two_body_integrals = np.asarray(two_body_integrals).ravel()

    num_qubits = int(2 * np.sqrt(flat_one_body_integrals.shape[0]))
    cdef FermionicOperator fop
    cdef QubitOperator op
    if optype == 0:
        fop = FermionicOperator(num_qubits)
        if double_or_complex is double:
            pyscf_integrals_to_fermionic[double, FermionicOperator_t](&flat_one_body_integrals[0], &flat_two_body_integrals[0],
                                                flat_one_body_integrals.shape[0], flat_two_body_integrals.shape[0],
                                                fop.oper, 
                                                constant, EQ_TOLERANCE)
        else:
            pyscf_integrals_to_fermionic[complex, FermionicOperator_t](&flat_one_body_integrals[0], &flat_two_body_integrals[0],
                                                flat_one_body_integrals.shape[0], flat_two_body_integrals.shape[0],
                                                fop.oper, 
                                                constant, EQ_TOLERANCE)

        return fop
    elif optype == 1:
        op = QubitOperator(num_qubits)
        if double_or_complex is double:
            pyscf_integrals_to_fermionic[double, QubitOperator_t](&flat_one_body_integrals[0], &flat_two_body_integrals[0],
                                                flat_one_body_integrals.shape[0], flat_two_body_integrals.shape[0],
                                                op.oper, 
                                                constant, EQ_TOLERANCE)
        else:
            pyscf_integrals_to_fermionic[complex, QubitOperator_t](&flat_one_body_integrals[0], &flat_two_body_integrals[0],
                                                flat_one_body_integrals.shape[0], flat_two_body_integrals.shape[0],
                                                op.oper, 
                                                constant, EQ_TOLERANCE)
        op.set_type(2)
        return op
    else:
        raise FulqrumError("Invalid optype, should be 0 or 1")


def fcidump_to_fq_op(fcidump_path, int optype=0):
    """Load one- and two-body integrals as numpy arrays into a Fulqrum
        operator from FCIDUMP file.

    Parameters:
        fcidump_path (str | Path): The FCIDUMP file.
        optype (int): Output operator type, 0 = FermionicOperator, 1 = QubitOperator

    Returns:
        FermionicOperator: If optype = 0, default
        QubitOperator: If optype = 1
    """
    import pyscf
    from pyscf.tools.fcidump import read as read_fcidump
    logger.info("Starting import of FCIDump file")
    scf_start = time.perf_counter()
    data = read_fcidump(fcidump_path, verbose=False)
    hcore = data["H1"]
    num_spatial_orbitals = hcore.shape[0]
    eri = pyscf.ao2mo.restore(1, data["H2"], num_spatial_orbitals)
    nuclear_repulsion_energy = data.get("ECORE", 0.0)
    scf_stop = time.perf_counter()
    logger.info("PySCF load time: %s ms", round((scf_stop - scf_start) * 1000, 3))

    cdef FermionicOperator fout
    cdef QubitOperator out
    if optype == 0:
        st = time.perf_counter()
        fout = integrals_to_fq_fermionic_op(
            one_body_integrals=hcore,
            two_body_integrals=eri,
            constant=nuclear_repulsion_energy,
        )
        ft = time.perf_counter()
        logger.info("Integrals to FermionicOperator time: %s ms", round((ft - st) * 1000, 3))
        return fout
    elif optype == 1:
        st = time.perf_counter()
        out = integrals_to_fq_fermionic_op(
            one_body_integrals=hcore,
            two_body_integrals=eri,
            constant=nuclear_repulsion_energy,
            optype=1)
        ft = time.perf_counter()
        logger.info("Integrals to QubitOperator time: %s ms", round((ft - st) * 1000, 3))
        return out
    else:
        raise FulqrumError("Invalid optype")
