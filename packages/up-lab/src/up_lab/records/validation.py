"""Validation of the plans of one run, outside the planner's process."""

import json
import sys
import warnings
from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from unified_planning.engines import ValidationResultStatus
from unified_planning.engines.mixins import PlanValidatorMixin
from unified_planning.model import AbstractProblem
from unified_planning.plans import (
    Plan,
)
from unified_planning.shortcuts import PlanValidator, get_environment

from up_lab.model import RunSpec
from up_lab.plugins import hook
from up_lab_worker.files import write_json
from up_lab_worker.plans import canonical_plan, plan_actions, read_plan
from up_lab_worker.problems import load_problem

__all__ = ["SCHEMA", "load_problem", "validate_run"]

SCHEMA = "uplab/validation/1"


def _number(value: int | float | Fraction) -> int | float:
    return int(value) if value == int(value) else float(value)


@dataclass(frozen=True)
class _Verdict:
    valid: bool | None
    """``None`` when no UP validator could check the plan."""
    cost: int | float | None
    validator: str | None


def _cost(problem: AbstractProblem, plan: Plan, evaluations: dict[Any, Any]) -> Any:
    """The value of the problem's first quality metric, as UP's validator
    evaluated it; the number of actions when the problem has no metric or only
    utilities, which are not a cost."""
    metrics = [
        m
        for m in getattr(problem, "quality_metrics", [])
        if not (m.is_oversubscription() or m.is_temporal_oversubscription())
    ]
    if not metrics:
        actions = plan_actions(plan)
        return None if actions is None else len(actions)
    value = evaluations.get(metrics[0])
    return None if value is None else _number(value)


def _validate(problem: AbstractProblem, plan: Plan) -> _Verdict:
    """
    Validates a plan with UP's plan validator, which also evaluates the
    problem's quality metrics: a valid plan's cost is the first one's value.
    """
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
    except Exception:  # no validator applies, or it failed: unvalidated
        return _Verdict(None, None, None)
    if result.status != ValidationResultStatus.VALID:
        return _Verdict(False, None, engine.name)
    cost = _cost(problem, plan, dict(result.metric_evaluations or {}))
    return _Verdict(True, cost, engine.name)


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
    verdict = _validate(problem, plan)
    actions = plan_actions(plan)
    return _Checked(
        valid=verdict.valid,
        cost=verdict.cost,
        length=len(actions) if actions is not None else length,
        key=canonical_plan(plan),
        validator=verdict.validator,
    )


def _load(run: RunSpec, run_dir: Path) -> AbstractProblem | None:
    try:
        return load_problem(run["task"])
    except Exception as error:  # the plans stay unvalidated
        warnings.warn(f"{run_dir.name}: cannot load the problem: {error}", stacklevel=3)
        return None


def _summary(plans: list[dict[str, Any]]) -> dict[str, Any]:
    verdicts = Counter(p["valid"] for p in plans)
    good = [p for p in plans if p["valid"]]
    costs = [p["cost"] for p in good if p["cost"] is not None]
    return {
        "valid": verdicts[True],
        "invalid": verdicts[False],
        "unvalidated": verdicts[None],
        "distinct_valid": sum(p["duplicate_of"] is None for p in good),
        "best_cost": min(costs, default=None),
    }


def _entries(run_dir: Path) -> list[dict[str, Any]]:
    plans_file = run_dir / "plans.jsonl"
    lines = plans_file.read_text().splitlines() if plans_file.exists() else []
    return [json.loads(line) for line in lines if line.strip()]


def _cost_limit(run: RunSpec) -> float | None:
    """``quality_bound`` times the task's reference cost, if both are known."""
    bound = run["request"]["quality_bound"]
    reference = run["task"].get("reference_cost")
    return None if bound is None or reference is None else bound * reference


def _plan_entry(
    index: int, checked: _Checked, duplicate_of: int, limit: float | None
) -> dict[str, Any]:
    within = None
    if checked.cost is not None and limit is not None:
        within = checked.cost <= limit
    return {
        "index": index,
        "valid": checked.valid,
        "cost": checked.cost,
        "length": checked.length,
        "duplicate_of": None if duplicate_of == index else duplicate_of,
        "within_bound": within,
    }


def validate_run(run_dir: str | Path) -> dict[str, Any]:
    """
    Validates the plans of a done run and writes its ``validation.json``.

    :param run_dir: the run directory.
    :return: the content of ``validation.json``.
    """
    run_dir = Path(run_dir)
    run: RunSpec = json.loads((run_dir / "run.json").read_text())
    entries = _entries(run_dir)
    environment = get_environment()
    environment.credits_stream = None
    environment.error_used_name = False  # as in the worker
    problem = _load(run, run_dir) if entries else None
    limit = _cost_limit(run)
    validator = None
    first: dict[Hashable, int] = {}
    plans = []
    for entry in entries:
        checked = _check(problem, run_dir / entry["file"], entry.get("length"))
        validator = checked.validator or validator
        duplicate_of = first.setdefault(checked.key, entry["index"])
        plans.append(_plan_entry(entry["index"], checked, duplicate_of, limit))
    validation = {
        "schema": SCHEMA,
        "run_id": run["run_id"],
        "validator": validator,
        "plans": plans,
        "summary": _summary(plans),
        "parsed": _parsed(run, run_dir),
    }
    # written whole or not at all: its presence means the run is validated
    write_json(run_dir / "validation.json", validation)
    return validation


if __name__ == "__main__":  # the stage ``validate``: one run directory
    validate_run(sys.argv[1])
