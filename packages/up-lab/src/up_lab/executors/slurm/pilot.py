"""
The only module that talks to Slurm, through submitit.

submitit runs ``sbatch`` and ``sacct`` on this machine: up-lab is run on the
login node, and the experiment directory is on a filesystem the compute
nodes see. submitit keeps each job's script, logs and pickled call under
``<exp-dir>/slurm/jobs``.
"""

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import submitit
from submitit.core.utils import FailedJobError
from submitit.slurm.slurm import SlurmInfoWatcher

from up_lab.config import SlurmConfig
from up_lab.stages import ITEM, Resources, Stage

DEFAULT_MAX_ARRAY_SIZE = 1000
CONTROLLER_ENV = "UPLAB_SLURM_CONTROLLER"


class SbatchRefused(Exception):
    """``sbatch`` did not accept a job, e.g. because the queue is full."""


@dataclass(frozen=True)
class Command:
    """
    What one job (or array task) executes: a stage's command, its ``{item}``
    replaced by the task's item. submitit pickles it into the job folder and
    calls it on the compute node with up-lab's Python.
    """

    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)

    def __call__(self, item: str = "") -> int:
        argv = [part.replace(ITEM, item) for part in self.argv]
        return subprocess.run(argv, env=os.environ | self.env, check=True).returncode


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


def sbatch_options(args: list[str]) -> dict[str, Any]:
    """
    :param args: sbatch options as on the command line, e.g.
        ``["--constraint=avx2", "--exclusive"]``.
    :return: them as submitit's ``additional_parameters``.
    """
    options: dict[str, Any] = {}
    for arg in args:
        key, sep, value = arg.lstrip("-").partition("=")
        options[key] = value if sep else True
    return options


class Pilot:
    """
    Submits the jobs of one experiment and asks for their state.

    :param exp_dir: the experiment directory.
    :param name: the experiment name, used in job names.
    :param slurm: the Slurm options applied to every job.
    """

    def __init__(self, exp_dir: Path, name: str, slurm: SlurmConfig):
        self.exp_dir = exp_dir
        self.folder = exp_dir / "slurm" / "jobs" / "%j"
        self.name = name
        self.slurm = slurm
        self._watcher = SlurmInfoWatcher(delay_s=0)  # ours: asks sacct on demand

    def _executor(self, kind: str, resources: Resources) -> submitit.SlurmExecutor:
        executor = submitit.SlurmExecutor(folder=self.folder, max_num_timeout=0)
        parameters: dict[str, Any] = {
            "job_name": f"uplab-{self.name}-{kind}",
            "partition": self.slurm.partition,
            "qos": self.slurm.qos,
            "account": self.slurm.account,
            "time": resources.minutes,
            "cpus_per_task": resources.cpus,
            "mem": f"{resources.memory_mb}M" if resources.memory_mb else None,
            "array_parallelism": self.slurm.array_parallelism,
            "additional_parameters": sbatch_options(self.slurm.sbatch_args),
            "use_srun": False,  # one task per job; and the controller may sbatch
        }
        given = {k: v for k, v in parameters.items() if v is not None}
        executor.update_parameters(**given)
        return executor

    def submit_array(self, stage: Stage, items: list[str]) -> str:
        """
        Submits one job array of a stage, one item per array index.

        :param stage: the stage: its command and resources.
        :param items: its items, in array order.
        :return: the job id of the array.
        :raises SbatchRefused: when ``sbatch`` does not accept the array.
        """
        executor = self._executor(stage.name, stage.resources)
        try:
            jobs = executor.map_array(Command(stage.command), items)
        except FailedJobError as error:
            raise SbatchRefused(str(error).strip()) from error
        return str(jobs[0].job_id).split("_")[0]

    def submit_controller(self) -> str:
        """
        Submits the controller job: ``uplab run`` with ``UPLAB_SLURM_CONTROLLER``.

        :return: its job id.
        :raises SbatchRefused: when ``sbatch`` does not accept the job.
        """
        argv = (sys.executable, "-m", "up_lab.cli", "run", str(self.exp_dir))
        executor = self._executor(
            "controller", Resources(minutes=self.slurm.controller_time)
        )
        try:
            job = executor.submit(Command(argv, {CONTROLLER_ENV: "1"}))
        except FailedJobError as error:
            raise SbatchRefused(str(error).strip()) from error
        return str(job.job_id)

    def states(self, tasks: list[str]) -> dict[str, str]:
        """
        :param tasks: ids of submitted jobs or array tasks.
        :return: the ``sacct`` state of each, ``UNKNOWN`` for a task
            ``sacct`` does not report (yet).
        """
        for task in tasks:
            self._watcher.register_job(task)
        self._watcher.update()
        return {t: self._watcher.get_state(t, mode="cache") for t in tasks}


INCOMPLETE = ("READY", "PENDING", "RUNNING", "UNKNOWN", "REQUEUED", "COMPLETING")
"""States of a task that has not ended. ``UNKNOWN`` (not reported yet) is one,
so that a task is never submitted twice."""


def ended(state: str) -> bool:
    """:return: whether a task in this ``sacct`` state has ended."""
    return state.split(" ", maxsplit=1)[0].upper() not in (*INCOMPLETE, "PREEMPTED")
