"""Validation of the plans of one run, outside the planner's process."""

import json
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from unified_planning.engines import ValidationResultStatus
from unified_planning.engines.mixins import PlanValidatorMixin
from unified_planning.exceptions import UPException
from unified_planning.model import AbstractProblem, Problem, UPState
from unified_planning.model.walkers import StateEvaluator
from unified_planning.plans import (
    ActionInstance,
    Plan,
    SequentialPlan,
    TimeTriggeredPlan,
)
from unified_planning.shortcuts import PlanValidator, get_environment

from up_lab.model import RunSpec
from up_lab.plugins import hook
from up_lab.postprocess import PlanEntry, run_processors
from up_lab_worker.plans import canonical_plan, read_plan
from up_lab_worker.problems import load_problem

__all__ = ["SCHEMA", "load_problem", "plan_cost", "validate_run"]

SCHEMA = "uplab/validation/1"


def _number(value: int | float | Fraction) -> int | float:
    return int(value) if value == int(value) else float(value)


def _actions(plan: Plan) -> list[ActionInstance] | None:
    if isinstance(plan, SequentialPlan):
        return list(plan.actions)
    if isinstance(plan, TimeTriggeredPlan):
        return [action for _, action, _ in plan.timed_actions]
    return None


def _action_costs(
    problem: Problem, metric: Any, actions: list[ActionInstance]
) -> int | float | None:
    evaluator = StateEvaluator(problem)
    state = UPState(problem.initial_values, problem)
    manager = problem.environment.expression_manager
    total = Fraction(0)
    for instance in actions:
        cost = metric.get_action_cost(instance.action)
        if cost is None:
            continue
        parameters = [manager.ParameterExp(p) for p in instance.action.parameters]
        bindings = dict(zip(parameters, instance.actual_parameters, strict=False))
        try:
            total += evaluator.evaluate(
                cost.substitute(bindings), state
            ).constant_value()
        except UPException:  # the cost reads an undefined value
            return None
    return _number(total)


def _makespan(plan: TimeTriggeredPlan) -> int | float:
    ends = [start + (dur or 0) for start, _, dur in plan.timed_actions]
    return _number(max(ends, default=Fraction(0)))


def plan_cost(problem: AbstractProblem, plan: Plan) -> int | float | None:
    """
    Recomputes the cost of a plan from the first quality metric of the problem.

    :param problem: the original problem.
    :param plan: a plan of the problem.
    :return: the sum of the action costs (evaluated in the initial state, so
        costs may depend on static fluents), the makespan, or the number of
        actions when the metric is plan length or absent; ``None`` for any
        other metric or plan kind.
    """
    actions = _actions(plan)
    metrics = getattr(problem, "quality_metrics", [])
    metric = metrics[0] if metrics else None
    if actions is None:
        return None
    if metric is None or metric.is_minimize_sequential_plan_length():
        return len(actions)
    if metric.is_minimize_makespan() and isinstance(plan, TimeTriggeredPlan):
        return _makespan(plan)
    if metric.is_minimize_action_costs() and isinstance(problem, Problem):
        return _action_costs(problem, metric, actions)
    return None


def _validate(problem: AbstractProblem, plan: Plan) -> tuple[bool | None, str | None]:
    # Benchmarks often leave numeric fluents undefined (e.g. distances of
    # unconnected places), which no UP validator declares to support: select
    # the validator without that feature. A plan that reads an undefined
    # value makes the validator fail and stays unvalidated.
    kind = problem.kind.clone()
    kind.unset_initial_state("UNDEFINED_INITIAL_NUMERIC")
    try:
        with PlanValidator(problem_kind=kind, plan_kind=plan.kind) as engine:
            engine.skip_checks = True
            result = cast(PlanValidatorMixin, engine).validate(problem, plan)
            return result.status == ValidationResultStatus.VALID, engine.name
    except Exception:  # no validator applies, or it failed: unvalidated
        return None, None


def _parsed(run: RunSpec, run_dir: Path) -> dict[str, Any]:
    variant, log = run["variant"], run_dir / "stdout.log"
    if variant.get("compile_only") or not variant["pipeline"] or not log.exists():
        return {}
    parser = hook("uplab_log_parsers").get(variant["pipeline"][-1]["engine"])
    if parser is None:
        return {}
    return dict(parser(log.read_text(errors="replace")))


@dataclass
class _Checked:
    """One plan of the run, as far as it could be checked."""

    valid: bool | None
    cost: int | float | None
    length: int | None
    key: Hashable
    """Equal for the same plan, to find duplicates."""
    validator: str | None = None
    plan: Plan | None = None


def _check(problem: AbstractProblem | None, path: Path, length: int | None) -> _Checked:
    unchecked = _Checked(
        None, None, length, path.read_text() if path.exists() else None
    )
    if problem is None:
        return unchecked
    try:
        plan = read_plan(problem, path)
    except Exception:  # unreadable: unvalidated
        return unchecked
    valid, validator = _validate(problem, plan)
    actions = _actions(plan)
    return _Checked(
        valid=valid,
        cost=plan_cost(problem, plan),
        length=len(actions) if actions is not None else length,
        key=canonical_plan(plan),
        validator=validator,
        plan=plan,
    )


def _load(run: RunSpec, run_dir: Path) -> AbstractProblem | None:
    try:
        return load_problem(run["task"])
    except Exception as error:  # the plans stay unvalidated
        warnings.warn(f"{run_dir.name}: cannot load the problem: {error}", stacklevel=3)
        return None


def _entry(path: Path, checked: _Checked, plan: dict[str, Any]) -> PlanEntry:
    return PlanEntry(
        index=plan["index"],
        file=path,
        plan=checked.plan,
        valid=checked.valid,
        cost=checked.cost,
        duplicate_of=plan["duplicate_of"],
    )


def _summary(plans: list[dict[str, Any]]) -> dict[str, Any]:
    good = [p for p in plans if p["valid"]]
    costs = [p["cost"] for p in good if p["cost"] is not None]
    return {
        "valid": len(good),
        "invalid": sum(p["valid"] is False for p in plans),
        "unvalidated": sum(p["valid"] is None for p in plans),
        "distinct_valid": sum(p["duplicate_of"] is None for p in good),
        "best_cost": min(costs, default=None),
    }


def _entries(run_dir: Path) -> list[dict[str, Any]]:
    plans_file = run_dir / "plans.jsonl"
    lines = plans_file.read_text().splitlines() if plans_file.exists() else []
    return [json.loads(line) for line in lines if line.strip()]


def validate_run(
    run_dir: str | Path, postprocess: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """
    Validates the plans of a done run, runs the plan processors on them and
    writes its ``validation.json``.

    :param run_dir: the run directory.
    :param postprocess: the ``postprocess:`` entries of the experiment.
    :return: the content of ``validation.json``.
    """
    run_dir = Path(run_dir)
    run: RunSpec = json.loads((run_dir / "run.json").read_text())
    entries = _entries(run_dir)
    environment = get_environment()
    environment.credits_stream = None
    environment.error_used_name = False  # as in the worker
    problem = _load(run, run_dir) if entries else None
    bound = run["request"]["quality_bound"]
    reference = run["task"].get("reference_cost")
    validator = None
    first: dict[Hashable, int] = {}
    plans, found = [], []
    for entry in entries:
        checked = _check(problem, run_dir / entry["file"], entry.get("length"))
        validator = checked.validator or validator
        duplicate_of = first.setdefault(checked.key, entry["index"])
        within = None
        if checked.cost is not None and bound is not None and reference is not None:
            within = checked.cost <= bound * reference
        plans.append(
            {
                "index": entry["index"],
                "valid": checked.valid,
                "cost": checked.cost,
                "length": checked.length,
                "duplicate_of": None
                if duplicate_of == entry["index"]
                else duplicate_of,
                "within_bound": within,
            }
        )
        found.append(_entry(run_dir / entry["file"], checked, plans[-1]))
    # Also with no processor: removes the output of earlier ones.
    processed = run_processors(
        list(postprocess), run=run, run_dir=run_dir, problem=problem, plans=found
    )
    validation = {
        "schema": SCHEMA,
        "run_id": run["run_id"],
        "validator": validator,
        "plans": plans,
        "summary": _summary(plans),
        "parsed": _parsed(run, run_dir),
        "postprocess_config": [dict(config) for config in postprocess],
        "postprocess": processed,
    }
    (run_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    return validation
