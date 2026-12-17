"""
Stages: steps that process the runs of an experiment after they are planned.

A stage is a Python function, named in ``experiment.yaml`` as
``module:function``. up-lab runs it in the stage's own environment through
``python -m up_lab_worker.stage``, once per run or once per group of runs:

* over runs, it gets a :class:`StageRun` and returns a :class:`StageResult`;
* over groups (the runs of every variant on one task, request and seed), it
  gets the list of the group's :class:`StageRun` and returns a
  :class:`StageResult` per run id.

The values of a result are stored with the run or its plans (source: the
stage's name) and exported as the columns ``<stage>.<name>`` of
``runs.csv`` and ``plans.csv``. A function of single plans is turned into a
stage function with :func:`per_plan`::

    @per_plan
    def distinct_actions(run: StageRun, plan: PlanEntry) -> dict[str, Any]:
        return {"count": len({str(a) for a in plan.actions})}
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unified_planning.model import AbstractProblem
from unified_planning.plans import Plan, SequentialPlan, TimeTriggeredPlan

from up_lab_worker.schema import RunSpec, StageOutput

__all__ = [
    "PlanEntry",
    "StageResult",
    "StageRun",
    "group_id",
    "per_plan",
    "substitute",
]

Values = dict[str, Any]
OUTPUT = "stages"

_PLACEHOLDER = re.compile(r"\$\{(task|request|variant)\.([\w-]+)\}|\$\{(seed)\}")


def group_id(task: str, request: str, seed: int) -> str:
    """
    :return: the id of the group of runs on one task, request and seed.
    """
    key = json.dumps([task, request, seed])
    return "g" + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:12]


def _lookup(run: RunSpec, scope: str | None, name: str) -> Any:
    if scope is None:
        return run["seed"]
    if scope == "task":
        attributes = run["task"].get("attributes") or {}
        return attributes[name] if name in attributes else run["task"].get(name)
    section: dict[str, Any] = dict(run[scope])  # type: ignore[literal-required]
    return section.get(name)


def substitute(value: Any, run: RunSpec) -> Any:
    """
    Replaces placeholders in a stage's options with the run's values:
    ``${task.<attribute or field>}``, ``${request.<field>}``,
    ``${variant.<field>}`` and ``${seed}``. A string that is one placeholder
    becomes the value itself (a list, a number, or ``None`` when the run has
    none); placeholders inside longer strings are replaced by their text.

    :param value: the options, or a part of them.
    :param run: the run's ``run.json``.
    :return: the options of this run.
    """
    if isinstance(value, dict):
        return {key: substitute(item, run) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute(item, run) for item in value]
    if not isinstance(value, str):
        return value
    whole = _PLACEHOLDER.fullmatch(value)
    if whole:
        return _lookup(run, whole[1], whole[2])
    return _PLACEHOLDER.sub(lambda m: str(_lookup(run, m[1], m[2])), value)


@dataclass(frozen=True)
class PlanEntry:
    """One plan of a run, as up-lab's validation found it."""

    index: int
    """The plan's number in the run, from 1."""
    file: Path
    plan: Plan | None
    """The plan read against the problem; ``None`` if it could not be read."""
    valid: bool | None
    cost: int | float | None
    duplicate_of: int | None
    """The index of an earlier, equal plan."""

    @property
    def actions(self) -> list[Any]:
        """The action instances of the plan, in order; empty if unread."""
        if isinstance(self.plan, SequentialPlan):
            return list(self.plan.actions)
        if isinstance(self.plan, TimeTriggeredPlan):
            return [action for _, action, _ in self.plan.timed_actions]
        return []


@dataclass(frozen=True)
class StageRun:
    """What a stage function receives for one run."""

    stage: str
    """The stage's name."""
    options: dict[str, Any]
    """The stage's options, with this run's values substituted."""
    run: RunSpec
    run_dir: Path
    problem: AbstractProblem | None
    """The task's problem; ``None`` if it could not be loaded."""
    plans: list[PlanEntry]

    def output_dir(self) -> Path:
        """:return: the stage's own directory of the run, for its files."""
        path = self.run_dir / OUTPUT / self.stage
        path.mkdir(parents=True, exist_ok=True)
        return path

    def previous(self, stage: str) -> StageOutput | None:
        """
        :param stage: an earlier stage of the experiment.
        :return: its output for this run, ``None`` if there is none.
        """
        path = self.run_dir / OUTPUT / stage / "result.json"
        return json.loads(path.read_text()) if path.exists() else None


@dataclass
class StageResult:
    """What a stage function returns for one run."""

    run: Values = field(default_factory=dict)
    """Values of the run, e.g. a diversity indicator of its plans."""
    plans: dict[int, Values] = field(default_factory=dict)
    """Values per plan index."""


RunFunction = Callable[[StageRun], StageResult]
GroupFunction = Callable[[list[StageRun]], dict[str, StageResult]]


def per_plan(function: Callable[[StageRun, PlanEntry], Values]) -> RunFunction:
    """
    Turns a function of one plan into a stage function over runs.

    :param function: called for every plan that could be read against the
        problem, with the run and the plan; returns the plan's values.
    :return: the stage function.
    """

    def stage(run: StageRun) -> StageResult:
        plans = {p.index: function(run, p) for p in run.plans if p.plan is not None}
        return StageResult(plans=plans)

    stage.__doc__ = function.__doc__
    return stage
