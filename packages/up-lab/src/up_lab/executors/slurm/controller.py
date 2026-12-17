"""
The Slurm executor: a controller job submits job arrays, one run per array
index, refills the queue as slots free up, resubmits runs that ended without
a result, and runs ``collect`` when every run has ended.
"""

import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from up_lab.build import pending
from up_lab.config import ExperimentConfig, UPLabError
from up_lab.executors.slurm.ledger import Array, Ledger
from up_lab.executors.slurm.pilot import (
    CONTROLLER_ENV,
    JobResources,
    Pilot,
    SbatchRefused,
    max_array_size,
)


@dataclass(frozen=True)
class Queue:
    """The state of the runs with respect to Slurm."""

    queued: int
    """Unfinished runs in a live array."""
    todo: list[str]
    """Runs to submit."""
    lost: list[str]
    """Runs submitted ``max_submissions`` times that never left a result."""


def run_resources(config: ExperimentConfig) -> JobResources:
    """
    :param config: the experiment.
    :return: what an array task asks for: the run limits plus headroom, so
        that the worker's own limits fire first.
    """
    slurm, limits = config.executor.slurm, config.limits
    return JobResources(
        minutes=math.ceil((limits.time + slurm.time_headroom) / 60),
        memory_mb=limits.memory_mb + slurm.memory_headroom_mb,
        cpus=limits.cores,
    )


def survey(exp_dir: Path, ledger: Ledger, pilot: Pilot, max_submissions: int) -> Queue:
    """
    :param exp_dir: the experiment directory.
    :param ledger: the arrays submitted so far.
    :param pilot: asked which of them are live.
    :param max_submissions: submissions after which a run is given up.
    :return: what is queued, what to submit and what was given up.
    """
    unfinished = pending(exp_dir)
    open_runs = set(unfinished)
    unsettled = [a.jobname for a in ledger.arrays if open_runs.intersection(a.run_ids)]
    in_live = ledger.runs_in(pilot.live(unsettled)) if unsettled else set()
    attempts = ledger.attempts()
    waiting = [r for r in unfinished if r not in in_live]
    return Queue(
        queued=len(in_live & open_runs),
        todo=[r for r in waiting if attempts[r] < max_submissions],
        lost=[r for r in waiting if attempts[r] >= max_submissions],
    )


def fill(pilot: Pilot, ledger: Ledger, queue: Queue, config: ExperimentConfig) -> Queue:
    """
    Submits arrays of the runs to submit until all are queued, ``max_queued``
    is reached or ``sbatch`` refuses. The ledger is saved after each array.

    :return: the queue after the submissions.
    """
    slurm = config.executor.slurm
    size = slurm.max_array_size or max_array_size()
    resources = run_resources(config)
    queued, todo = queue.queued, list(queue.todo)
    while todo:
        room = size if slurm.max_queued is None else slurm.max_queued - queued
        chunk = todo[: min(size, room)]
        if not chunk:
            break
        try:
            jobname = pilot.submit_array(chunk, resources)
        except SbatchRefused as error:
            print(f"sbatch refused an array of {len(chunk)} runs: {error}")
            break
        ledger.add(Array(jobname, chunk))
        todo = todo[len(chunk) :]
        queued += len(chunk)
    return Queue(queued, todo, queue.lost)


def queue_controller(pilot: Pilot, ledger: Ledger) -> bool:
    """
    Queues the controller job and records it in the ledger.

    :return: whether ``sbatch`` accepted it.
    """
    try:
        jobname = pilot.submit_controller()
    except SbatchRefused as error:
        print(
            f"Could not queue the controller job ({error}).\n"
            f"Run it yourself, e.g. in tmux on the login node:\n"
            f"  {CONTROLLER_ENV}=1 uplab run {pilot.exp_dir}"
        )
        return False
    ledger.controller = jobname
    ledger.save()
    print(f"controller job {jobname} submits the runs and then collects")
    return True


def _forget_own_slurm_settings() -> None:
    # Jobs submitted from inside a job inherit its environment; the
    # controller's own SLURM_* settings (e.g. SLURM_MEM_PER_CPU) would
    # conflict with the options of the arrays.
    for name in [n for n in os.environ if n.startswith(("SLURM_", "SBATCH_"))]:
        del os.environ[name]


def _finish(exp_dir: Path, queue: Queue, max_submissions: int) -> None:
    if queue.lost:
        print(
            f"{len(queue.lost)} runs left no result after "
            f"{max_submissions} submissions: {' '.join(queue.lost)}"
        )
    from up_lab import records

    records.collect(exp_dir)


def control(exp_dir: Path, config: ExperimentConfig) -> None:
    """
    The controller loop: submit arrays, wait, refill; collect when no run is
    queued or left to submit. Inside a Slurm job it queues a new controller
    shortly before its own time limit and ends.

    :param exp_dir: the experiment directory.
    :param config: the experiment.
    """
    slurm = config.executor.slurm
    budget = slurm.controller_time * 60
    margin = min(max(300, 2 * slurm.poll_interval), budget / 2)
    deadline = time.monotonic() + budget - margin
    in_job = "SLURM_JOB_ID" in os.environ
    _forget_own_slurm_settings()
    pilot = Pilot(exp_dir, config.name, slurm)
    while True:
        ledger = Ledger.load(exp_dir)
        queue = survey(exp_dir, ledger, pilot, slurm.max_submissions)
        queue = fill(pilot, ledger, queue, config)
        print(
            f"{queue.queued} runs queued, {len(queue.todo)} not yet queued", flush=True
        )
        if not queue.queued and not queue.todo:
            _finish(exp_dir, queue, slurm.max_submissions)
            return
        if in_job and time.monotonic() >= deadline:
            queue_controller(pilot, ledger)
            return
        time.sleep(slurm.poll_interval)


def run_slurm(exp_dir: Path, config: ExperimentConfig) -> None:
    """
    Queues the controller job and returns. With the environment variable
    ``UPLAB_SLURM_CONTROLLER`` set, this call is the controller.

    :param exp_dir: the experiment directory.
    :param config: the experiment.
    """
    exp_dir = exp_dir.resolve()
    if os.environ.get(CONTROLLER_ENV):
        control(exp_dir, config)
        return
    if shutil.which("sbatch") is None:
        raise UPLabError("sbatch not found: run uplab on the Slurm login node")
    pilot = Pilot(exp_dir, config.name, config.executor.slurm)
    ledger = Ledger.load(exp_dir)
    if ledger.controller and pilot.live([ledger.controller]):
        print(f"controller job {ledger.controller} is already queued")
    elif not pending(exp_dir):
        print("every run has a result")
    else:
        queue_controller(pilot, ledger)
