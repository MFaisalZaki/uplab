"""Running the solving process under the limits of a run, and measuring it."""

import contextlib
import math
import os
import resource
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from up_lab_worker.schema import LimitKind

KILL_GRACE = 2.0
"""Seconds given to an engine after the time limit to return by itself."""

# macOS refuses RLIMIT_AS; there the driver watches the resident memory of
# the process group with `ps` and kills it when it exceeds the limit.
ENFORCES_ADDRESS_SPACE = sys.platform != "darwin"
WATCH_INTERVAL = 0.05
"""Seconds between two memory checks when the limit is watched."""


@dataclass(frozen=True)
class Measurement:
    """What the driver observed of the solving process."""

    returncode: int
    wall_time: float
    cpu_time: float
    peak_memory_mb: float
    started_at: datetime
    ended_at: datetime
    killed_at: LimitKind | None
    """The limit at which the driver killed the process, if it did."""

    @property
    def limit_hit(self) -> LimitKind | None:
        """The limit the driver or the operating system enforced, if any."""
        if self.killed_at is not None:
            return self.killed_at
        if self.returncode == -signal.SIGXCPU:
            return "cpu_time"
        return None


def _limiter(time_limit: float | None, memory_mb: int | None) -> Callable[[], None]:
    def set_limits() -> None:
        if memory_mb is not None and ENFORCES_ADDRESS_SPACE:
            size = int(memory_mb * 2**20)
            resource.setrlimit(resource.RLIMIT_AS, (size, size))
        if time_limit is not None:
            cpu = math.ceil(time_limit + KILL_GRACE)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))

    return set_limits


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def group_memory_mb(pgid: int) -> float:
    """
    :param pgid: a process group id.
    :return: the resident memory of the processes of the group, in megabytes
        (0 when ``ps`` cannot be run).
    """
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return 0.0
    kilobytes = 0
    for line in out.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == str(pgid):
            kilobytes += int(fields[1])
    return kilobytes / 1024


def _wait(
    process: subprocess.Popen[bytes],
    time_limit: float | None,
    memory_mb: int | None,
) -> LimitKind | None:
    """
    Waits for the process to end, at most until ``KILL_GRACE`` seconds after
    the time limit. Without RLIMIT_AS, also polls the memory of its group.

    :return: the limit reached before it ended, if any.
    """
    deadline = None if time_limit is None else time_limit + KILL_GRACE
    if memory_mb is None or ENFORCES_ADDRESS_SPACE:
        try:
            process.wait(deadline)
        except subprocess.TimeoutExpired:
            return "wall_time"
        return None
    end = None if deadline is None else time.monotonic() + deadline
    while process.poll() is None:
        if end is not None and time.monotonic() >= end:
            return "wall_time"
        if group_memory_mb(process.pid) > memory_mb:
            return "memory"
        time.sleep(WATCH_INTERVAL)
    return None


def _peak_memory_mb(usage: resource.struct_rusage) -> float:
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    return usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def run_limited(
    command: list[str],
    run_dir: Path,
    time_limit: float | None,
    memory_mb: int | None,
) -> Measurement:
    """
    Runs a command in a new session under CPU and memory limits, kills its
    process group ``KILL_GRACE`` seconds after the time limit (or, on macOS,
    when it exceeds the memory limit), and measures it. Its output goes to
    ``stdout.log`` and ``stderr.log`` of the run.

    :param command: the command to run.
    :param run_dir: the run directory.
    :param time_limit: seconds, or ``None`` for no limit.
    :param memory_mb: megabytes, or ``None`` for no limit.
    :return: the measurement.
    """
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started_at = datetime.now(UTC)
    start = time.time()
    with (
        open(run_dir / "stdout.log", "wb") as out,
        open(run_dir / "stderr.log", "wb") as err,
    ):
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
            preexec_fn=_limiter(time_limit, memory_mb),  # noqa: PLW1509
            env={**os.environ, "UP_LAB_START": repr(start)},
        )
        killed_at = _wait(process, time_limit, memory_mb)
        _kill_group(process.pid)  # also removes processes the solver left behind
        process.wait()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return Measurement(
        returncode=process.returncode,
        wall_time=time.time() - start,
        cpu_time=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        peak_memory_mb=_peak_memory_mb(after),
        started_at=started_at,
        ended_at=datetime.now(UTC),
        killed_at=killed_at,
    )
