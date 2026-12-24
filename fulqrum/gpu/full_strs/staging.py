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

"""The pinned staging cap of the exchanges on a host-staged backend."""


def staging_cap(backend, buffer_bytes):
    """Return the cap on the pinned bytes of one exchange call, or 0 if the backend sends from device memory.

    The cap is one piece in flight and one copying, for the send and the receive buffer together.
    """
    if not backend.needs_pinned_staging:
        return 0
    from ..distributed.backends.host_mpi import SLOTS, pool_cap  # noqa: PLC0415

    return pool_cap(SLOTS * int(buffer_bytes))


def pool_options(cap):
    """Return the keyword arguments that pass ``cap`` to ``grouped_sendrecv_device``; none for a device backend."""
    return {"pool_cap": cap} if cap else {}
