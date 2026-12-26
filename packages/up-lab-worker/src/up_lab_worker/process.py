"""Running the solving process and measuring it.

The worker enforces no limits: on Slurm the job's ``--time`` and ``--mem``
do, and the controller records a run that Slurm stopped (see
``up_lab.executors.slurm.controller``). Locally runs have no limits.
"""

import contextlib
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Measurement:
    """What the driver observed of the solving process."""

    returncode: int
    wall_time: float
    cpu_time: float
    peak_memory_mb: float
    started_at: datetime
    ended_at: datetime


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _peak_memory_mb(usage: resource.struct_rusage) -> float:
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    return usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def run_measured(command: list[str], run_dir: Path) -> Measurement:
    """
    Runs a command in a new session until it ends, removes any process it
    left behind, and measures it. Its output goes to ``stdout.log`` and
    ``stderr.log`` of the run. It runs in a directory of its own, ``work`` in
    the run directory, removed afterwards: planners such as Fast Downward write
    files of fixed names to the current one, and runs execute in parallel.

    :param command: the command to run.
    :param run_dir: the run directory.
    :return: the measurement.
    """
    work = run_dir / "work"
    shutil.rmtree(work, ignore_errors=True)  # of a run that was killed
    work.mkdir()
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
            cwd=work,
            start_new_session=True,
            env={**os.environ, "UP_LAB_START": repr(start)},
        )
        process.wait()
        _kill_group(process.pid)  # processes the solver left behind
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    shutil.rmtree(work, ignore_errors=True)
    return Measurement(
        returncode=process.returncode,
        wall_time=time.time() - start,
        cpu_time=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        peak_memory_mb=_peak_memory_mb(after),
        started_at=started_at,
        ended_at=datetime.now(UTC),
    )
