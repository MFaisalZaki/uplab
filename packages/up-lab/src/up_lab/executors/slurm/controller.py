"""
The Slurm executor: a controller job runs every stage of the experiment as
job arrays, one item per array index. It refills the queue as slots free up,
submits the items whose inputs are ready, submits items that ended without
output again (up to ``max_submissions`` times), queues a new controller job
shortly before its own time limit, and runs ``collect`` when every item of
every stage has ended.
"""

import os
import shutil
import time
from pathlib import Path

from up_lab.config import ExperimentConfig, UPLabError
from up_lab.executors.local import report
from up_lab.executors.slurm.ledger import Array, Ledger
from up_lab.executors.slurm.pilot import (
    CONTROLLER_ENV,
    Pilot,
    SbatchRefused,
    ended,
    max_array_size,
)
from up_lab.executors.slurm.stopped import record_stop
from up_lab.stages import (
    Layout,
    Stage,
    States,
    Tracker,
    counts,
    ready,
    stages,
    survey,
    unfinished,
)


class Watch:
    """
    What the controller knows across its polls: the array tasks known to
    have ended (``sacct`` is not asked about them again) and the outputs
    found.
    """

    def __init__(self, exp_dir: Path, found: list[Stage], max_submissions: int):
        self.exp_dir, self.found = exp_dir, found
        self.layout = Layout.read(exp_dir)
        self.ended: set[str] = set()
        self.tracker = Tracker(max_attempts=max_submissions)

    def survey(self, ledger: Ledger, pilot: Pilot) -> States:
        """:return: the state of every item of every stage now."""
        tasks = ledger.tasks()
        found = self._poll(tasks, pilot)
        live = {task for task, state in found.items() if not ended(state)}
        for task in set(found) - live:
            self._ended(*tasks[task], found[task])
        self.ended.update(set(found) - live)
        self.tracker.live = {tasks[task] for task in live}
        self.tracker.attempts = ledger.attempts()
        return survey(self.exp_dir, self.found, self.tracker, self.layout)

    def _poll(self, tasks: dict[str, tuple[str, str]], pilot: Pilot) -> dict[str, str]:
        """The ``sacct`` states of the tasks not known to have ended."""
        asked = [task for task in tasks if task not in self.ended]
        return pilot.states(asked) if asked else {}

    def _ended(self, stage: str, item: str, state: str) -> None:
        """An array task that ended: recorded if Slurm stopped it at a limit."""
        if record_stop(self.exp_dir, stage, item, state):
            print(f"{stage} {item}: Slurm stopped it ({state})")


def _queued(states: States) -> int:
    return sum(of.get("queued", 0) for of in counts(states).values())


def fill(
    pilot: Pilot,
    ledger: Ledger,
    states: States,
    found: list[Stage],
    config: ExperimentConfig,
) -> int:
    """
    Submits arrays of the ready items, earlier stages first, until all are
    queued, ``max_queued`` is reached or ``sbatch`` refuses. The ledger is
    saved after each array.

    :return: the number of items queued after the submissions.
    """
    slurm = config.executor.slurm
    size = slurm.max_array_size or max_array_size()
    queued = _queued(states)
    for stage, items in ready(states, found):
        start = 0
        while start < len(items):
            room = size if slurm.max_queued is None else slurm.max_queued - queued
            chunk = items[start : start + min(size, room)]
            if not chunk:
                return queued
            try:
                job_id = pilot.submit_array(stage, chunk)
            except SbatchRefused as error:
                print(f"sbatch refused {len(chunk)} {stage.name} items: {error}")
                return queued
            ledger.add(Array(job_id, stage.name, chunk))
            start += len(chunk)
            queued += len(chunk)
    return queued


def queue_controller(pilot: Pilot, ledger: Ledger) -> bool:
    """
    Queues the controller job and records it in the ledger.

    :return: whether ``sbatch`` accepted it.
    """
    try:
        job_id = pilot.submit_controller()
    except SbatchRefused as error:
        print(
            f"Could not queue the controller job ({error}).\n"
            f"Run it yourself, e.g. in tmux on the login node:\n"
            f"  {CONTROLLER_ENV}=1 uplab run {pilot.exp_dir}"
        )
        return False
    ledger.controller = job_id
    ledger.save()
    print(f"controller job {job_id} runs the stages and then collects")
    return True


def _forget_own_slurm_settings() -> None:
    # Jobs submitted from inside a job inherit its environment; the
    # controller's own SLURM_* settings (e.g. SLURM_MEM_PER_CPU) would
    # conflict with the options of the arrays.
    for name in [n for n in os.environ if n.startswith(("SLURM_", "SBATCH_"))]:
        del os.environ[name]


def _finish(exp_dir: Path, states: States, max_submissions: int) -> None:
    per_stage = counts(states)
    report(per_stage)
    lost = sum(of.get("lost", 0) for of in per_stage.values())
    if lost:
        print(f"{lost} items left no output after {max_submissions} submissions")
    from up_lab import records

    records.collect(exp_dir)


def control(exp_dir: Path, config: ExperimentConfig) -> None:
    """
    The controller loop: submit arrays, wait, refill; collect when no item
    of any stage is queued or can still run. Inside a Slurm job it queues a
    new controller shortly before its own time limit and ends.

    :param exp_dir: the experiment directory.
    :param config: the experiment.
    """
    slurm = config.executor.slurm
    budget = slurm.controller_time * 60
    margin = min(max(300, 2 * slurm.poll_interval), budget / 2)
    deadline = time.monotonic() + budget - margin
    in_job = "SLURM_JOB_ID" in os.environ
    _forget_own_slurm_settings()
    found = stages(exp_dir, config)
    pilot = Pilot(exp_dir, config.name, slurm)
    watch = Watch(exp_dir, found, slurm.max_submissions)
    while True:
        ledger = Ledger.load(exp_dir)
        states = watch.survey(ledger, pilot)
        if not unfinished(states):
            _finish(exp_dir, states, slurm.max_submissions)
            return
        queued = fill(pilot, ledger, states, found, config)
        print(f"{queued} items queued", flush=True)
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
    controller = ledger.controller
    if controller and not ended(pilot.states([controller])[controller]):
        print(f"controller job {ledger.controller} is already queued")
    elif not unfinished(survey(exp_dir, stages(exp_dir, config), Tracker())):
        print("every stage is done")
    else:
        queue_controller(pilot, ledger)
