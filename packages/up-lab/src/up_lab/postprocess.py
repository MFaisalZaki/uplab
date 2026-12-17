"""
Post-processing of the plans of a run, by the plugins of the hook
``uplab_plan_processors`` listed under ``postprocess:`` in the experiment.

A processor is called once per run, during ``uplab collect``, with a
:class:`RunPlans`, and returns a :class:`Processed`: values for the run and
values per plan. The values are stored as metrics of the run or the plan
(source: the processor's name) and exported as the columns
``<processor>.<name>`` of ``runs.csv`` and ``plans.csv``. Files go to
:meth:`RunPlans.output_dir`, ``runs/<run-id>/postprocess/<processor>/``.

A processor of single plans is written as a function of one plan and turned
into a processor with :func:`per_plan`::

    @per_plan
    def distinct_actions(run: RunPlans, plan: PlanEntry) -> dict[str, Any]:
        return {"distinct_actions": len({str(a) for a in plan.actions})}
"""

import shutil
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unified_planning.model import AbstractProblem
from unified_planning.plans import Plan, SequentialPlan, TimeTriggeredPlan

from up_lab.config import UPLabError
from up_lab.model import RunSpec
from up_lab.plugins import hook

OUTPUT = "postprocess"

Values = dict[str, Any]


@dataclass(frozen=True)
class PlanEntry:
    """One plan of the run, as validation found it."""

    index: int
    """The plan's number in the run, from 1."""
    file: Path
    """The plan file."""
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
class RunPlans:
    """What a processor receives: one run, its problem and its plans."""

    name: str
    """The processor's name in ``postprocess:``."""
    options: dict[str, Any]
    """The processor's ``options:``."""
    run: RunSpec
    run_dir: Path
    problem: AbstractProblem | None
    """The task's problem; ``None`` if it could not be loaded."""
    plans: list[PlanEntry]

    def output_dir(self) -> Path:
        """:return: the processor's own directory of the run, created."""
        path = self.run_dir / OUTPUT / self.name
        path.mkdir(parents=True, exist_ok=True)
        return path


@dataclass
class Processed:
    """What a processor returns."""

    run: Values = field(default_factory=dict)
    """Values of the run, e.g. a diversity measure of its plans."""
    plans: dict[int, Values] = field(default_factory=dict)
    """Values per plan index."""


Processor = Callable[[RunPlans], Processed]


def per_plan(function: Callable[[RunPlans, PlanEntry], Values]) -> Processor:
    """
    Turns a function of one plan into a processor.

    :param function: called for every plan that could be read against the
        problem, with the run and the plan; returns the plan's values.
    :return: the processor.
    """

    def processor(run: RunPlans) -> Processed:
        plans = {p.index: function(run, p) for p in run.plans if p.plan is not None}
        return Processed(plans=plans)

    processor.__doc__ = function.__doc__
    return processor


def processors(configs: list[Mapping[str, Any]]) -> dict[str, Processor]:
    """
    :param configs: the ``postprocess:`` entries of the experiment.
    :return: the processor of each entry, by name.
    :raises UPLabError: if a name has no plugin.
    """
    available = hook("uplab_plan_processors")
    unknown = sorted({c["name"] for c in configs} - set(available))
    if unknown:
        raise UPLabError(
            f"Unknown plan processors: {unknown}; available: {sorted(available)}"
        )
    return {c["name"]: available[c["name"]] for c in configs}


def _result(processed: Processed) -> dict[str, Any]:
    if not isinstance(processed, Processed):
        raise TypeError(f"returned {type(processed).__name__}, not Processed")
    return {
        "run": dict(processed.run),
        "plans": {str(index): dict(v) for index, v in processed.plans.items()},
    }


def run_processors(
    configs: list[Mapping[str, Any]],
    *,
    run: RunSpec,
    run_dir: Path,
    problem: AbstractProblem | None,
    plans: list[PlanEntry],
) -> dict[str, Any]:
    """
    Runs the configured processors on one run, after removing what earlier
    runs of them wrote. A processor that fails gets the run value ``error``.

    :param configs: the ``postprocess:`` entries of the experiment.
    :return: ``{name: {"run": {...}, "plans": {"<index>": {...}}}}``, as
        stored in ``validation.json``.
    """
    shutil.rmtree(run_dir / OUTPUT, ignore_errors=True)
    found = processors(configs)
    results = {}
    for config in configs:
        name = config["name"]
        context = RunPlans(
            name, dict(config.get("options") or {}), run, run_dir, problem, plans
        )
        try:
            results[name] = _result(found[name](context))
        except Exception as error:  # a plugin's failure: recorded, not fatal
            warnings.warn(f"{run_dir.name}: {name} failed: {error}", stacklevel=2)
            results[name] = {"run": {"error": str(error)}, "plans": {}}
    return results
