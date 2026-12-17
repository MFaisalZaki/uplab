"""
The stages of an experiment and the state of their items.

Every experiment has the built-in stages ``plan`` (a run's ``run.sh``) and
``validate`` (its ``validation.json``), followed by the ``stages:`` of its
configuration. A stage's items are runs, or for a group stage the groups of
runs on one task, request and seed. An item is ready once the items it needs
of the stages in ``after`` are done; a group stage waits until those stages
have nothing left to do.

The executors run the ready items: the local one in a process pool, the
Slurm controller as job arrays. Both use :func:`survey` to know what is done,
running, ready, waiting, or skipped because what it needs failed.
"""

import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from up_lab.build import read_index
from up_lab.config import PLAN, VALIDATE, ExperimentConfig, StageConfig, UPLabError
from up_lab_worker.schema import STAGE_SCHEMA, StageSpec
from up_lab_worker.stage import OUTPUT, group_id

State = Literal["done", "failed", "queued", "ready", "lost", "waiting", "skipped"]
SETTLED: tuple[State, ...] = ("done", "failed", "lost", "skipped")
"""States an item does not leave while an executor runs."""
ITEM = "{item}"
"""Replaced in a stage's command by the item: a run id or a group id."""


@dataclass(frozen=True)
class Resources:
    """What one item asks Slurm for."""

    minutes: int
    memory_mb: int | None = None
    cpus: int = 1


@dataclass(frozen=True)
class Stage:
    """A stage as the executors see it."""

    name: str
    over: Literal["run", "group"]
    after: tuple[str, ...]
    command: tuple[str, ...]
    """The program and its arguments; :data:`ITEM` stands for the item."""
    resources: Resources
    hash: str | None = None
    """Of the stage's definition, for stages that write ``stages/<name>/``."""

    def argv(self, item: str) -> list[str]:
        """:return: the command of one item."""
        return [part.replace(ITEM, item) for part in self.command]


def stage_hashes(config: ExperimentConfig) -> dict[str, str]:
    """
    :return: per configured stage, the hash of what decides its output: its
        function, options, environment, and the hashes of the stages it
        needs, so that redoing a stage redoes those after it. Limits are
        left out.
    """
    hashes: dict[str, str] = {}
    for stage in config.stages:
        fields = stage.model_dump(include={"function", "over", "after", "options"})
        fields |= {"environment": stage.environment, "python": stage.python}
        fields["inputs"] = [hashes[name] for name in stage.after if name in hashes]
        text = json.dumps(fields, sort_keys=True, default=str)
        hashes[stage.name] = hashlib.sha256(text.encode()).hexdigest()[:12]
    return hashes


def _minutes(seconds: float) -> int:
    return max(math.ceil(seconds / 60), 1)


def _builtin(exp_dir: Path, config: ExperimentConfig) -> list[Stage]:
    runs, limits = exp_dir / "runs", config.limits
    slurm = config.executor.slurm
    plan = Stage(
        PLAN,
        "run",
        (),
        (f"{runs}/{ITEM}/run.sh",),
        # the run's limits plus headroom, so that the worker's own fire first
        Resources(
            _minutes(limits.time + slurm.time_headroom),
            limits.memory_mb + slurm.memory_headroom_mb,
            limits.cores,
        ),
    )
    check = config.validation.limits
    validate = Stage(
        VALIDATE,
        "run",
        (PLAN,),
        (sys.executable, "-m", "up_lab.records.validation", f"{runs}/{ITEM}"),
        Resources(_minutes(check.time), check.memory_mb, check.cores),
    )
    return [plan, validate]


def _stage_python(exp_dir: Path, stage: StageConfig) -> str:
    lock_file = exp_dir / "lock.json"
    lock = json.loads(lock_file.read_text()) if lock_file.exists() else {}
    entry = (lock.get("stages") or {}).get(stage.name)
    if entry is None:
        raise UPLabError(f"stage {stage.name!r} has no environment: run uplab resolve")
    return entry["python"]


def write_spec(exp_dir: Path, stage: StageConfig, hashed: str) -> Path:
    """
    Writes ``stages/<name>/stage.json``, what the stage runner reads.

    :param hashed: the stage's hash, from :func:`stage_hashes`.
    :return: its path.
    """
    spec: StageSpec = {
        "schema": STAGE_SCHEMA,
        "name": stage.name,
        "function": stage.function or "",
        "over": stage.over,
        "after": list(stage.after),
        "options": stage.options,
        "hash": hashed,
        "exp_dir": str(exp_dir),
    }
    path = exp_dir / OUTPUT / stage.name / "stage.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    return path


def stages(exp_dir: Path, config: ExperimentConfig) -> list[Stage]:
    """
    :param exp_dir: the experiment directory, resolved.
    :param config: the experiment.
    :return: plan, validate and the configured stages, in order; the
        configured ones get their ``stage.json``.
    """
    found = _builtin(exp_dir, config)
    hashes = stage_hashes(config)
    for stage in config.stages:
        python = _stage_python(exp_dir, stage)
        hashed = hashes[stage.name]
        spec = write_spec(exp_dir, stage, hashed)
        command = (python, "-m", "up_lab_worker.stage", str(spec), ITEM)
        limits = stage.limits
        resources = Resources(_minutes(limits.time), limits.memory_mb, limits.cores)
        found.append(
            Stage(
                stage.name, stage.over, tuple(stage.after), command, resources, hashed
            )
        )
    return found


# --- states ---------------------------------------------------------------


@dataclass
class Layout:
    """The runs of the experiment and their groups."""

    runs: list[str]
    group_of: dict[str, str]
    groups: dict[str, list[str]]

    @classmethod
    def read(cls, exp_dir: Path) -> "Layout":
        runs: list[str] = []
        group_of: dict[str, str] = {}
        groups: dict[str, list[str]] = {}
        for line in read_index(exp_dir):
            run = line["run_id"]
            group = group_id(line["task"], line["request"], line["seed"])
            runs.append(run)
            group_of[run] = group
            groups.setdefault(group, []).append(run)
        return cls(runs, group_of, groups)

    def items(self, stage: Stage) -> list[str]:
        return self.runs if stage.over == "run" else list(self.groups)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


_BUILTIN_OUTPUTS = {PLAN: "result.json", VALIDATE: "validation.json"}
"""The file of a run whose presence means a built-in stage is done for it."""


def _output_path(exp_dir: Path, stage: Stage, item: str) -> Path:
    if stage.over == "group":
        return exp_dir / OUTPUT / stage.name / "groups" / f"{item}.json"
    return exp_dir / "runs" / item / OUTPUT / stage.name / "result.json"


def output_state(exp_dir: Path, stage: Stage, item: str) -> State | None:
    """
    :return: ``done`` or ``failed`` when the item's output is there (and of
        the stage's current definition), else ``None``.
    """
    if stage.name in _BUILTIN_OUTPUTS:
        done = (exp_dir / "runs" / item / _BUILTIN_OUTPUTS[stage.name]).exists()
        return "done" if done else None
    output = _read(_output_path(exp_dir, stage, item))
    if output is None or output.get("hash") != stage.hash:
        return None
    return "failed" if output.get("status") == "failed" else "done"


@dataclass
class Tracker:
    """What an executor knows of the items beyond their files."""

    live: set[tuple[str, str]] = field(default_factory=set)
    """(stage, item) in a job that has not ended."""
    attempts: Counter[tuple[str, str]] = field(default_factory=Counter)
    max_attempts: int | None = None
    settled: dict[tuple[str, str], State] = field(default_factory=dict)
    """Outputs found earlier: they are not read again."""


States = dict[str, dict[str, State]]


def _needed(stage: Stage, item: str, states: States, layout: Layout) -> list[State]:
    """The states of what an item needs of the stages in ``after``."""
    runs = [item] if stage.over == "run" else layout.groups[item]
    found = []
    for name in stage.after:
        of = states[name]
        for run in runs:
            found.append(
                of[layout.group_of[run]] if layout.group_of[run] in of else of[run]
            )
    return found


def _ready_or_waiting(
    stage: Stage, item: str, states: States, layout: Layout
) -> State | None:
    """``waiting``, ``skipped``, or ``None`` when the item can be run."""
    needed = _needed(stage, item, states, layout)
    if stage.over == "group":
        return _group_ready(stage, needed, states)
    if any(s in ("queued", "ready", "waiting") for s in needed):
        return "waiting"
    return None if all(s == "done" for s in needed) else "skipped"


def _group_ready(stage: Stage, needed: list[State], states: States) -> State | None:
    """
    A group waits until every item of the stages it needs has settled (a
    barrier), then runs when at least one of its runs has them done.
    """
    upstream = [states[name].values() for name in stage.after]
    if any(s not in SETTLED for values in upstream for s in values):
        return "waiting"
    return None if "done" in needed or not needed else "skipped"


def _state(
    exp_dir: Path,
    stage: Stage,
    item: str,
    *,
    states: States,
    layout: Layout,
    tracker: Tracker,
) -> State:
    key = (stage.name, item)
    if key in tracker.settled:
        return tracker.settled[key]
    found = output_state(exp_dir, stage, item)
    if found is not None:
        tracker.settled[key] = found
        return found
    if key in tracker.live:
        return "queued"
    blocked = _ready_or_waiting(stage, item, states, layout)
    if blocked is not None:
        return blocked
    limit = tracker.max_attempts
    return "lost" if limit is not None and tracker.attempts[key] >= limit else "ready"


def survey(
    exp_dir: Path, found: list[Stage], tracker: Tracker, layout: Layout | None = None
) -> States:
    """
    :param exp_dir: the experiment directory.
    :param found: the stages, in order.
    :param tracker: what the executor knows of jobs and attempts.
    :param layout: the runs and groups; read from the index when not given.
    :return: the state of every item, per stage name.
    """
    layout = layout or Layout.read(exp_dir)
    states: States = {}
    for stage in found:
        states[stage.name] = {
            item: _state(
                exp_dir, stage, item, states=states, layout=layout, tracker=tracker
            )
            for item in layout.items(stage)
        }
    return states


def counts(states: States) -> dict[str, Counter[State]]:
    """:return: how many items of each stage are in each state."""
    return {name: Counter(of.values()) for name, of in states.items()}


def ready(states: States, found: Iterable[Stage]) -> list[tuple[Stage, list[str]]]:
    """:return: the items to run now, per stage, in stage order."""
    found = list(found)
    picked = [
        (s, [i for i, st in states[s.name].items() if st == "ready"]) for s in found
    ]
    return [(stage, items) for stage, items in picked if items]


def unfinished(states: States) -> bool:
    """:return: whether some item may still run."""
    return any(s not in SETTLED for of in states.values() for s in of.values())
