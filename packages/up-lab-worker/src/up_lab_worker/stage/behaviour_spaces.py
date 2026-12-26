"""
The built-in stage ``behaviour-spaces``: diversity of each run's plan set
with Behaviour Spaces (https://github.com/MFaisalZaki/BehaviourSpaces4DiversityPlanning).

Options::

    dimensions:                    # Behaviour Spaces keys, or [key, addinfo]
      - go
      - [rc, {resources: "${task.resources}", min-count: 1}]
      - [cbin, {optimal-cost: "${task.reference_cost}", q: "${request.quality_bound}"}]
    kappa: 3                       # neighbours of B-Novelty

The addinfo is what Behaviour Spaces takes, written in YAML:

* ``resources`` (``rc``, ``ru``): ``{kinds: [truck]}`` for every object of
  those types (or, untyped, unary predicates true initially), a list of
  object names, ``{file: name}`` with declarations next to the domain file,
  or declaration strings ``(:resource name min max delta)``;
* ``functions`` (``fn``): ``{fluents: {fuel: [min, max, delta]}}`` for that
  fluent of every object, ``{file: name}`` or declaration strings;
* ``utility-goals`` (``uv``): ``{"pred(a, b)": value}``, parsed against the
  task; without it, the utilities of an oversubscription task.

A dimension with an input that has no value for the run's task (``null``
after substitution, or no objects or fluents of the given kinds) is left out for
that run; ``dimensions`` among the results says which were used.

Run values: ``b_coverage``, ``b_maxsum``, ``b_maxmin``, ``b_novelty``,
``dimensions``, ``dropped``. Plan values: ``behaviour`` and one value per
dimension. Only valid plans that are not duplicates are scored.
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from up_lab_worker.stage import PlanEntry, StageResult, StageRun

SEPARATOR = " $$ "


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_missing(v) for v in value.values())
    if isinstance(value, list):
        return any(_missing(v) for v in value)
    return False


def objects_of_kinds(problem: Any, kinds: list[str]) -> list[str]:
    """
    :return: the sorted names of the objects of the given types (with their
        subtypes) or, in an untyped domain, of the unary predicates that hold
        initially, as in ``(truck truck0)``.
    """
    wanted = {kind.lower() for kind in kinds}
    return sorted(_typed(problem, wanted) | _marked(problem, wanted))


def _typed(problem: Any, wanted: set[str]) -> set[str]:
    return {
        o.name
        for user_type in problem.user_types
        if user_type.name.lower() in wanted
        for o in problem.objects(user_type)
    }


def _marked(problem: Any, wanted: set[str]) -> set[str]:
    names = set()
    for fluent, value in problem.explicit_initial_values.items():
        unary = fluent.is_fluent_exp() and len(fluent.args) == 1
        marks = unary and fluent.arg(0).is_object_exp() and value.is_true()
        if marks and fluent.fluent().name.lower() in wanted:
            names.add(fluent.arg(0).object().name)
    return names


def _lines(value: Any, task: dict[str, Any]) -> list[str]:
    if isinstance(value, dict) and "file" in value:
        path = Path(task["domain_file"]).parent / value["file"]
        return [line for line in path.read_text().splitlines() if line.strip()]
    return [str(line) for line in value]


def _resources(value: Any, problem: Any, task: dict[str, Any]) -> list[str]:
    if isinstance(value, dict) and "kinds" in value:
        names = objects_of_kinds(problem, value["kinds"])
    else:
        names = _lines(value, task)
    return [n if n.startswith("(:") else f"(:resource {n} 0 1 1)" for n in names]


def functions_of_fluents(problem: Any, fluents: dict[str, list[int]]) -> list[str]:
    """
    :return: a declaration ``(:function name min max delta)`` per grounding of
        the given numeric fluents, named as Behaviour Spaces names them:
        ``energy_rover0`` for ``(energy rover0)``.
    """
    from unified_planning.model.fluent import get_all_fluent_exp

    return [
        f"(:function {'_'.join([name, *map(str, grounding.args)])} {bins})"
        for name, (low, high, width) in fluents.items()
        for bins in [f"{low} {high} {width}"]
        if problem.has_fluent(name)
        for grounding in get_all_fluent_exp(problem, problem.fluent(name))
    ]


def _functions(value: Any, problem: Any, task: dict[str, Any]) -> list[str]:
    if isinstance(value, dict) and "fluents" in value:
        return functions_of_fluents(problem, value["fluents"])
    return _lines(value, task)


def _task_utilities(problem: Any) -> dict[Any, Any]:
    """The utilities of an oversubscription task, by goal."""
    metrics = [m for m in problem.quality_metrics if m.is_oversubscription()]
    return dict(metrics[0].goals) if metrics else {}


def _utilities(value: dict[str, Any], problem: Any) -> dict[Any, Any]:
    goals = {}
    for text, utility in value.items():
        match = re.fullmatch(r"\s*([\w-]+)\s*\(([^)]*)\)\s*", text)
        if not match:
            raise ValueError(f"utility goal {text!r} is not of the form name(a, b)")
        name, args = match.groups()
        objects = [problem.object(a.strip()) for a in args.split(",") if a.strip()]
        goals[problem.fluent(name)(*objects)] = utility
    return goals


_CONVERTERS: dict[tuple[str, str], Callable[[Any, Any, Any], Any]] = {
    ("rc", "resources"): _resources,
    ("ru", "resources"): _resources,
    ("fn", "functions"): _functions,
    ("uv", "utility-goals"): lambda value, problem, _task: _utilities(value, problem),
}
"""Per dimension key and addinfo field: from its YAML value to what Behaviour
Spaces takes, given the problem and the task."""


def _convert(key: str, addinfo: dict[str, Any], problem: Any, task: Any) -> Any:
    """Turns YAML values into the dimension's addinfo; None when it has no input."""
    addinfo = dict(addinfo)
    for (dimension, field), convert in _CONVERTERS.items():
        if dimension == key and field in addinfo:
            addinfo[field] = convert(addinfo[field], problem, task)
    if [] in (addinfo.get("resources"), addinfo.get("functions")):
        return None  # no object or fluent of those named
    return addinfo


def dimensions(run: StageRun) -> tuple[list[tuple[str, Any]], list[str]]:
    """
    :return: the run's dimensions as Behaviour Spaces takes them, and the
        keys of those left out for lack of input.
    """
    used, dropped = [], []
    for entry in run.options.get("dimensions", []):
        key, addinfo = (entry, None) if isinstance(entry, str) else entry
        has_input, addinfo = _input(key, addinfo, run)
        if has_input:
            used.append((key, addinfo))
        else:
            dropped.append(key)
    return used, dropped


def _input(key: str, addinfo: Any, run: StageRun) -> tuple[bool, Any]:
    """Whether a dimension can be used for the run, and its addinfo."""
    if key == "uv" and addinfo is None:
        utilities = _task_utilities(run.problem)
        return bool(utilities), {"utility-goals": utilities}
    if addinfo is None:
        return True, None
    if not _missing(addinfo):
        addinfo = _convert(key, addinfo, run.problem, run.run["task"])
    return addinfo is not None and not _missing(addinfo), addinfo


def score(run: StageRun) -> StageResult:
    """The four indicators of the run's valid, distinct plans, and their behaviours."""
    # in the stage's environment only
    from behaviour_spaces import BehaviourSpace  # pyright: ignore[reportMissingImports]

    if run.problem is None:
        raise ValueError("the task could not be loaded")
    used, dropped = dimensions(run)
    space = BehaviourSpace(run.problem, used)
    entries = _scored(run.plans)
    plans = [entry.plan for entry in entries]  # kept alive: cached by identity
    keys = [key for key, _ in used]
    values: dict[str, Any] = {
        "dimensions": ";".join(keys),
        "dropped": ";".join(dropped),
        "plans": len(plans),
        **_indicators(space, plans, run.options.get("kappa", 3)),
    }
    return StageResult(run=values, plans=_behaviours(entries, plans, keys))


def _scored(plans: list[PlanEntry]) -> list[PlanEntry]:
    """The plans scored: valid, read, and not a duplicate of an earlier one."""
    return [p for p in plans if p.valid and p.duplicate_of is None and p.plan]


def _indicators(space: Any, plans: list[Any], kappa: int) -> dict[str, Any]:
    if not plans:
        return {"b_coverage": 0, "b_maxsum": 0.0, "b_maxmin": 0.0, "b_novelty": 0.0}
    return {
        "b_coverage": space.b_coverage(plans),
        "b_maxsum": space.b_maxsum(plans),
        "b_maxmin": space.b_maxmin(plans),
        "b_novelty": space.b_novelty(plans, kappa=kappa),
    }


def _behaviours(
    entries: list[PlanEntry], plans: list[Any], keys: list[str]
) -> dict[int, dict[str, Any]]:
    """Per plan: its behaviour string and, per dimension key, its value."""
    found: dict[int, dict[str, Any]] = {}
    for entry, plan in zip(entries, plans, strict=True):
        behaviour = getattr(plan, "behaviour", "")
        tokens = behaviour.split(SEPARATOR) if keys else []
        # a token is "<dimension>:<value>"; the column is named after the key
        values = {k: t.partition(":")[2] for k, t in zip(keys, tokens, strict=True)}
        found[entry.index] = {"behaviour": behaviour, **values}
    return found
