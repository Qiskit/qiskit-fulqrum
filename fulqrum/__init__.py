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

"""Fulqrum"""

__version__ = "1.0.0rc1"

import os
import shutil
import subprocess
import json
from pathlib import Path

from .core import (
    QubitOperator,
    Subspace,
    SubspaceHamiltonian,
    FermionicOperator,
    Bitset,
)

import fulqrum.core.constants as constants

__all__ = [
    "QubitOperator",
    "Subspace",
    "SubspaceHamiltonian",
    "FermionicOperator",
    "Bitset",
    "constants",
]


def _gpu_devices():
    """Find available cuda devices"""
    devices = []
    if shutil.which("nvidia-smi") is None:
        return devices
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    for device in result.stdout.split("\n"):
        if len(device):  # checks for empty string
            devices.append(device)
    return devices


def _fulqrum_gpu_build():
    """Determine if Fulqrum is built with GPU support"""
    dirname = os.path.dirname(__file__)
    pth_lib = Path(os.path.join(dirname, "gpu/distributed/libdist_matvec_cuda.so"))
    res_path = Path(os.path.join(dirname, "gpu/distributed/kernel_resources.json"))
    pth_res = res_path
    built_archs = []
    if pth_lib.exists() and pth_res.exists():
        with open(res_path, "r") as file:
            gpu_res = json.load(file)
            built_archs = gpu_res["archs"]
    return built_archs


def about():
    """About Fulqrum"""
    print("")
    print("███████ ██    ██ ██       ██████  ██████  ██    ██   ████    ████")
    print("██      ██    ██ ██      ██    ██ ██   ██ ██    ██  ██  ██  ██  ██")
    print("█████   ██    ██ ██      ██    ██ ██████  ██    ██ ██    ████    ██")
    print("██      ██    ██ ██      ██ ▄▄ ██ ██   ██ ██    ██ ██    ████    ██")
    print("██       ██████  ███████  ██████  ██   ██  ██████  ██    ████    ██")
    print("")
    print("(C) Copyright IBM 2024")
    print("Paul D. Nation and Abdullah Saki")
    print(f"Fulqrum version: {__version__}")
    built_archs = _fulqrum_gpu_build()
    if any(built_archs):
        print(f"GPU support: {', '.join(built_archs)}")
        print(f"GPU devices: {', '.join(_gpu_devices())}")


def get_include():
    import os

    dir_path = os.path.dirname(os.path.realpath(__file__))
    return dir_path + os.sep + "include"
