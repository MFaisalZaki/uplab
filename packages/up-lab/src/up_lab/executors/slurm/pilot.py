"""
The only module that talks to Slurm, through slurmpilot.

slurmpilot runs ``sbatch`` and ``sacct`` on this machine (its ``local``
cluster): up-lab is run on the login node, and the experiment directory is
on a filesystem the compute nodes see. slurmpilot keeps one folder per job
under ``<exp-dir>/slurm/jobs``.
"""

import itertools
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slurmpilot import JobCreationInfo, SlurmPilot
from slurmpilot.config import Config
from slurmpilot.slurmpilot import LOCAL_CLUSTER, TERMINAL_STATES

from up_lab.config import SlurmConfig

DEFAULT_MAX_ARRAY_SIZE = 1000
CONTROLLER_ENV = "UPLAB_SLURM_CONTROLLER"

# An array task gets its line of `python_args` as arguments; the launcher
# turns a run id into the run's `run.sh` and replaces itself with it.
LAUNCHER = """import os, sys
run_sh = os.path.join({runs!r}, sys.argv[1], "run.sh")
os.execv(run_sh, [run_sh])
"""


class SbatchRefused(Exception):
    """``sbatch`` did not accept a job, e.g. because the queue is full."""


@dataclass(frozen=True)
class JobResources:
    """What one job (or one array task) asks Slurm for."""

    minutes: int
    memory_mb: int | None = None
    cpus: int = 1


def max_array_size() -> int:
    """
    :return: the largest job array the cluster accepts (``MaxArraySize - 1``
        from ``scontrol show config``), 1000 when it cannot be asked.
    """
    try:
        out = subprocess.run(
            ["scontrol", "show", "config"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return DEFAULT_MAX_ARRAY_SIZE
    match = re.search(r"^MaxArraySize\s*=\s*(\d+)", out, re.MULTILINE)
    return max(int(match.group(1)) - 1, 1) if match else DEFAULT_MAX_ARRAY_SIZE


class Pilot:
    """
    Submits the jobs of one experiment and asks for their state.

    :param exp_dir: the experiment directory.
    :param name: the experiment name, used in job names.
    :param slurm: the Slurm options applied to every job.
    """

    def __init__(self, exp_dir: Path, name: str, slurm: SlurmConfig):
        self.exp_dir = exp_dir
        self.root = exp_dir / "slurm"
        self.name = name
        self.slurm = slurm
        config = Config(local_path=self.root)
        self._pilot = SlurmPilot(config=config, clusters=[LOCAL_CLUSTER])

    def _jobname(self, kind: str) -> str:
        jobs = self.root / "jobs"
        start = len(list(jobs.iterdir())) if jobs.is_dir() else 0
        for n in itertools.count(start):
            name = f"uplab-{self.name}-{kind}-{n:04d}"
            if not (jobs / name).exists():
                return name
        raise AssertionError("unreachable")

    def _source(self, kind: str, filename: str, text: str) -> Path:
        """Writes the entrypoint slurmpilot copies into the job folder."""
        src = self.root / "src" / kind
        src.mkdir(parents=True, exist_ok=True)
        (src / filename).write_text(text)
        return src

    def _submit(self, job: JobCreationInfo) -> str:
        try:
            self._pilot.schedule_job(job)
        except RuntimeError as error:  # slurmpilot's report of a failed sbatch
            raise SbatchRefused(str(error)) from error
        return job.jobname

    def _job(self, kind: str, resources: JobResources, **more: Any) -> JobCreationInfo:
        options = [f"--qos={self.slurm.qos}"] if self.slurm.qos else []
        options += self.slurm.sbatch_args
        return JobCreationInfo(
            jobname=self._jobname(kind),
            cluster=LOCAL_CLUSTER,
            partition=self.slurm.partition,
            account=self.slurm.account,
            n_cpus=resources.cpus,
            mem=resources.memory_mb,
            max_runtime_minutes=resources.minutes,
            sbatch_arguments=" ".join(options) or None,
            **more,
        )

    def submit_array(self, run_ids: list[str], resources: JobResources) -> str:
        """
        Submits one job array, one run per array index.

        :param run_ids: the runs, in array order.
        :param resources: what each array task asks for.
        :return: the job name.
        :raises SbatchRefused: when ``sbatch`` does not accept the array.
        """
        launcher = LAUNCHER.format(runs=str(self.exp_dir / "runs"))
        job = self._job(
            "array",
            resources,
            src_dir=str(self._source("array", "launch.py", launcher)),
            entrypoint="launch.py",
            python_binary=sys.executable,
            python_args=run_ids,
            n_concurrent_jobs=self.slurm.array_parallelism,
        )
        return self._submit(job)

    def submit_controller(self) -> str:
        """
        Submits the controller job: ``uplab run`` with ``UPLAB_SLURM_CONTROLLER``.

        :return: the job name.
        :raises SbatchRefused: when ``sbatch`` does not accept the job.
        """
        command = [sys.executable, "-m", "up_lab.cli", "run", str(self.exp_dir)]
        script = f"export {CONTROLLER_ENV}=1\nexec {shlex.join(command)}\n"
        job = self._job(
            "controller",
            JobResources(minutes=self.slurm.controller_time),
            src_dir=str(self._source("controller", "controller.sh", script)),
            entrypoint="controller.sh",
        )
        return self._submit(job)

    def live(self, jobnames: list[str]) -> set[str]:
        """
        :param jobnames: names of submitted jobs.
        :return: those not known to have ended. A job ``sacct`` does not
            report (yet) counts as live, so that it is never submitted twice.
        """
        states = self._pilot.status(jobnames)
        return {
            name
            for name, state in zip(jobnames, states, strict=True)
            if state not in TERMINAL_STATES
        }
