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


"""Walk the object graph of a Hamiltonian and list the arrays it holds."""

import dataclasses

import cupy
import numpy as np


def held_arrays(root):
    """Return ``{path: array}`` of the NumPy and CuPy arrays reachable from ``root``, each buffer once.

    The walk follows attributes of ``fulqrum`` objects, dictionaries, lists, tuples, dataclasses, bound
    methods and function closures.
    """
    found, seen, buffers = {}, set(), set()

    def visit(obj, path, depth):
        if depth > 10 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, (np.ndarray, cupy.ndarray)):
            base = obj
            while isinstance(base.base, type(obj)):
                base = base.base
            if id(base) not in buffers:
                buffers.add(id(base))
                found[path] = base
        elif isinstance(obj, dict):
            for key, value in obj.items():
                visit(value, f"{path}[{key!r}]", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for index, value in enumerate(obj):
                visit(value, f"{path}[{index}]", depth + 1)
        elif (
            callable(obj)
            and getattr(obj, "__self__", None) is not None
            and not isinstance(obj.__self__, type)
        ):
            visit(obj.__self__, f"{path}.__self__", depth + 1)
        elif callable(obj) and getattr(obj, "__closure__", None):
            for index, cell in enumerate(obj.__closure__):
                try:
                    visit(cell.cell_contents, f"{path}.__closure__[{index}]", depth + 1)
                except ValueError:
                    pass
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for field in dataclasses.fields(obj):
                visit(getattr(obj, field.name), f"{path}.{field.name}", depth + 1)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("fulqrum"):
            for key, value in vars(obj).items():
                visit(value, f"{path}.{key}", depth + 1)

    visit(root, "ham", 0)

    return found
