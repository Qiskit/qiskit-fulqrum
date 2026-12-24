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

"""Compile the actual PRIMME patch predicate without Fulqrum or GPU hardware."""

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=[True, False], ids=["spec-hook", "no-spec-hook"])
def dense_gate(request, tmp_path_factory):
    compiler = shutil.which("cc")

    if compiler is None or sys.platform != "linux":
        pytest.skip("Linux C compiler required for the native weak-hook check")

    patch = (ROOT / "patches/primme/fq_host_dense.patch").read_text()
    added = "\n".join(
        line[1:]
        for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    predicate = (
        added.split("if (", 1)[1]
        .split("fq_primme_host_dense_update_f64((const", 1)[0]
        .rstrip()
        .removesuffix("&&")
        .strip()
    )

    directory = tmp_path_factory.mktemp("dense-gate")
    source = directory / "gate.c"
    source.write_text(
        "#include <stddef.h>\n"
        "typedef struct { int numEvals, maxBasisSize, maxBlockSize; "
        "void *massMatrixMatvec; } Params;\n"
        "typedef struct { Params *primme; } Context;\n"
        "extern int fq_primme_spec_enabled(void) __attribute__((weak));\n"
        "static int requested;\n"
        + (
            "int fq_primme_spec_enabled(void) { return requested; }\n"
            if request.param
            else ""
        )
        + "int check_gate(long long mV, int roots, int basis, int block, int mass, "
        "int bv, int context, int available, int spec) {\n"
        "Params parameters = {roots, basis, block, mass ? (void *)1 : NULL};\n"
        "Context ctx = {context ? &parameters : NULL};\n"
        "const void *BV = bv ? (void *)1 : NULL;\n"
        "int fq_primme_host_dense_update_f64 = available;\n"
        "requested = spec;\n"
        "return (" + predicate + ");\n}\n"
    )
    output = directory / "gate.so"
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-Wall",
            "-Werror",
            str(source),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
    )

    library = ctypes.CDLL(str(output))
    library.check_gate.argtypes = [ctypes.c_longlong] + [ctypes.c_int] * 8
    library.check_gate.restype = ctypes.c_int
    return library.check_gate, request.param


@pytest.mark.parametrize("requested", [0, 1])
@pytest.mark.parametrize(
    "rows",
    [
        0,
        (1 << 14) - 1,
        1 << 14,
        (1 << 18) - 1,
        1 << 18,
        409599,
        409600,
        (1 << 20) - 1,
        1 << 20,
    ],
)
def test_measured_regime_boundaries(dense_gate, requested, rows):
    """Single-root, basis=4, block=1 uses the 16k threshold when spec hook is linked and inactive, else 409600."""
    gate, has_hook = dense_gate
    threshold = (1 << 14) if has_hook and not requested else 409600

    assert bool(gate(rows, 1, 4, 1, 0, 0, 1, 1, requested)) == (rows >= threshold)


@pytest.mark.parametrize("basis", [1, 2, 3, 5, 8, 12, 32, 64, 256])
@pytest.mark.parametrize("requested", [0, 1])
def test_other_basis_widths_keep_original_boundary(dense_gate, basis, requested):
    """Basis widths other than 4 retain the original 1M-row activation boundary."""
    gate, _ = dense_gate

    assert not gate((1 << 20) - 1, 1, basis, 1, 0, 0, 1, 1, requested)
    assert gate(1 << 20, 1, basis, 1, 0, 0, 1, 1, requested)


@pytest.mark.parametrize(
    "roots,block,mass,context",
    [
        (2, 1, 0, 1),
        (1, 2, 0, 1),
        (1, 1, 1, 1),
        (1, 1, 0, 0),
    ],
)
@pytest.mark.parametrize("requested", [0, 1])
def test_other_configurations_keep_original_boundary(
    dense_gate, roots, block, mass, context, requested
):
    """Multi-root, block > 1, generalized (massMatrixMatvec), or null-context solves retain the 1M-row boundary."""
    gate, _ = dense_gate

    assert not gate((1 << 20) - 1, roots, 4, block, mass, 0, context, 1, requested)
    assert gate(1 << 20, roots, 4, block, mass, 0, context, 1, requested)


@pytest.mark.parametrize("rows", [1 << 14, 409600, 1 << 20])
def test_existing_bv_and_missing_kernel_guards(dense_gate, rows):
    """Host dense update is suppressed whenever BV is non-null or the kernel symbol is unavailable."""
    gate, _ = dense_gate

    assert not gate(rows, 1, 4, 1, 0, 1, 1, 1, 0)
    assert not gate(rows, 1, 4, 1, 0, 0, 1, 0, 0)
