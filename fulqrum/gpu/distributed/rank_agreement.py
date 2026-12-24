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


from __future__ import annotations

ERROR_TYPES = {
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "MemoryError": MemoryError,
}


def _agreed(error):
    """Mark an error that every rank raises together, so no rank waits for a peer after it."""
    error.agreed_on_every_rank = True

    return error


def raise_on_every_rank(comm, error, error_type=ValueError, what="check"):

    errors = comm.allgather(error)
    found = [f"rank {rank}: {text}" for rank, text in enumerate(errors) if text]
    if found:
        raise _agreed(error_type(f"{what} failed: " + "; ".join(found)))


_BASE_ORDER = ("MemoryError", "ValueError", "RuntimeError")


def _base_name(error):

    for name in _BASE_ORDER:
        if isinstance(error, ERROR_TYPES[name]):
            return name
    return "RuntimeError"


def _report(error):

    name = _base_name(error)
    if type(error) is ERROR_TYPES[name]:
        return name, str(error)
    return name, f"{error} ({type(error).__name__})"


def abort_job(comm, what, error):
    """Print the error of this rank and end the whole MPI job.

    Peers may wait for this rank inside a collective call, so they could never report the error.
    """
    import sys  # noqa: PLC0415
    import traceback  # noqa: PLC0415

    sys.stderr.write(
        f"rank {comm.Get_rank()}: {what} failed: {type(error).__name__}: {error}\n"
        "Aborting the MPI job so that the other ranks do not wait for this rank.\n"
    )
    traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()
    comm.Abort(1)


def run_on_every_rank(comm, what, function, abort_on_error=False):
    """Run ``function`` on every rank and raise the same error on every rank if one rank fails.

    With ``abort_on_error`` the step contains collective calls: an error that only this rank raised ends the whole
    job (``abort_job``), because peers may be waiting for this rank inside the step and would never report.
    """
    result, error = None, None
    try:
        result = function()
    except Exception as exc:  # noqa: BLE001
        if abort_on_error and comm.Get_size() > 1 and not getattr(exc, "agreed_on_every_rank", False):
            abort_job(comm, what, exc)
        error = exc
    try:
        reports = comm.allgather(None if error is None else _report(error))
    except Exception as exc:  # noqa: BLE001
        if error is not None:
            import sys  # noqa: PLC0415

            sys.stderr.write(
                f"rank {comm.Get_rank()}: {what} failed locally with {type(error).__name__}: {error}, "
                "and the agreement with the other ranks failed too\n"
            )
            raise exc from error
        raise
    found = [(rank, report) for rank, report in enumerate(reports) if report]
    if found:
        error_type = ERROR_TYPES[found[0][1][0]]
        message = "; ".join(f"rank {rank}: {text}" for rank, (_name, text) in found)
        raise _agreed(error_type(f"{what} failed: {message}")) from error
    return result


def check_same_choice(comm, choice, detail, what):

    reports = comm.allgather((choice, detail))
    if len({c for c, _ in reports}) > 1:
        raise _agreed(
            RuntimeError(
                f"{what} differs across ranks: "
                + "; ".join(f"rank {rank}: {d}" for rank, (_c, d) in enumerate(reports))
            )
        )
