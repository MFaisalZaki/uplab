"""The final status of a run, from what the solving process and the driver saw."""

from dataclasses import dataclass

from up_lab_worker.process import KILL_GRACE, Measurement
from up_lab_worker.schema import LimitKind, Limits, RunStatus, SolveOutput

MEMOUT_MARKERS = ("MemoryError", "std::bad_alloc", "Cannot allocate memory")


@dataclass(frozen=True)
class Outcome:
    status: RunStatus
    error: str | None
    limit_hit: LimitKind | None


def _crashed(measured: Measurement, limits: Limits, stderr: str) -> Outcome:
    """The solving process ended without reporting a status."""
    memory_mb = limits.get("memory_mb")
    near_limit = memory_mb is not None and measured.peak_memory_mb >= 0.9 * memory_mb
    if near_limit or any(marker in stderr for marker in MEMOUT_MARKERS):
        return Outcome("MEMOUT", None, "memory")
    message = f"The solving process ended with return code {measured.returncode}"
    return Outcome("ERROR", stderr or message, None)


def _engine_hit_cpu_limit(
    status: RunStatus, measured: Measurement, limits: Limits
) -> bool:
    """An engine whose own subprocess was stopped by the CPU limit."""
    time_limit = limits.get("time")
    return (
        status in ("ERROR", "UNSOLVABLE")
        and time_limit is not None
        and measured.cpu_time >= time_limit + KILL_GRACE
    )


def classify(
    solve: SolveOutput, measured: Measurement, limits: Limits, stderr: str
) -> Outcome:
    """
    :param solve: the last ``solve.json`` checkpoint of the solving process.
    :param measured: what the driver measured.
    :param limits: the limits of the run.
    :param stderr: the end of the solving process's standard error.
    :return: the status of the run, its error message and the limit hit.
    """
    if measured.limit_hit == "memory":
        return Outcome("MEMOUT", None, "memory")
    if measured.limit_hit is not None:
        return Outcome("TIMEOUT", None, measured.limit_hit)
    status = solve["status"]
    if status is None:
        return _crashed(measured, limits, stderr)
    if _engine_hit_cpu_limit(status, measured, limits):
        return Outcome("TIMEOUT", None, "cpu_time")
    return Outcome(status, solve["error"], "memory" if status == "MEMOUT" else None)
