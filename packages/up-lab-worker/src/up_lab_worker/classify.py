"""The final status of a run, from what the solving process reported."""

from dataclasses import dataclass

from up_lab_worker.process import Measurement
from up_lab_worker.schema import LimitKind, RunStatus, SolveOutput

MEMOUT_MARKERS = ("MemoryError", "std::bad_alloc", "Cannot allocate memory")


@dataclass(frozen=True)
class Outcome:
    status: RunStatus
    error: str | None
    limit_hit: LimitKind | None


def classify(solve: SolveOutput, measured: Measurement, stderr: str) -> Outcome:
    """
    :param solve: the last ``solve.json`` checkpoint of the solving process.
    :param measured: what the driver measured.
    :param stderr: the end of the solving process's standard error.
    :return: the status of the run, its error message and the limit hit.
    """
    status = solve["status"]
    if status is not None:
        limit: LimitKind | None = "memory" if status == "MEMOUT" else None
        return Outcome(status, solve["error"], limit)
    # the solving process ended without reporting a status
    if any(marker in stderr for marker in MEMOUT_MARKERS):
        return Outcome("MEMOUT", None, "memory")
    message = f"The solving process ended with return code {measured.returncode}"
    return Outcome("ERROR", stderr or message, None)
