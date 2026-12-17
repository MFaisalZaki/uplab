"""Local executor: every stage of the experiment in a pool of subprocesses."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from up_lab.config import ExperimentConfig
from up_lab.stages import (
    Layout,
    Stage,
    Tracker,
    counts,
    output_state,
    ready,
    stages,
    survey,
)


def log_path(exp_dir: Path, stage: Stage, item: str) -> Path:
    """:return: where the output of an item that left no result is kept."""
    if stage.over == "group":
        return exp_dir / "stages" / stage.name / "logs" / f"{item}.log"
    return exp_dir / "runs" / item / f"{stage.name}.log"


def _run(exp_dir: Path, stage: Stage, item: str) -> bool:
    done = subprocess.run(  # noqa: PLW1510 the outputs say what happened
        stage.argv(item),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if output_state(exp_dir, stage, item) is not None:
        return True
    log = log_path(exp_dir, stage, item)  # it could not even start: keep what it said
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(done.stdout)
    return False


def run_local(exp_dir: Path, config: ExperimentConfig) -> None:
    """
    Runs the ready items of every stage, ``executor.workers`` at a time,
    until none is left; an item that leaves no output is not run again.

    :param exp_dir: the experiment directory.
    :param config: the experiment.
    """
    found = stages(exp_dir, config)
    layout = Layout.read(exp_dir)
    tracker = Tracker(max_attempts=1)
    with ThreadPoolExecutor(max_workers=config.executor.workers) as pool:
        while batch := ready(survey(exp_dir, found, tracker, layout), found):
            jobs = [(stage, item) for stage, items in batch for item in items]
            for stage, item in jobs:
                tracker.attempts[(stage.name, item)] += 1
            list(pool.map(lambda job: _run(exp_dir, *job), jobs))
    report(counts(survey(exp_dir, found, tracker, layout)))


def report(per_stage: dict) -> None:
    """Prints how many items of each stage ended in each state."""
    for name, of in per_stage.items():
        states = ", ".join(f"{n} {state}" for state, n in sorted(of.items()))
        print(f"{name:20} {states}")
    if any(of.get("lost") for of in per_stage.values()):
        print("items left no output: see <stage>.log in the run directories")
