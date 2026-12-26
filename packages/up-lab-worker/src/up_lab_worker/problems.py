"""Loading the problem of a task; shared by the worker and by validation."""

import importlib
import sys
from typing import TYPE_CHECKING

from unified_planning.exceptions import UPException

if TYPE_CHECKING:
    from unified_planning.model import AbstractProblem, FNode

    from up_lab_worker.schema import Oversubscription, Task


class UPLabTaskError(UPException):
    """Raised when a task cannot be loaded as described."""


def load_problem(task: "Task") -> "AbstractProblem":
    """
    Loads the problem of a task.

    :param task: the ``task`` object of a ``run.json``.
    :return: the parsed or constructed problem; with ``oversubscription``, the
        goals of the task as its utilities, see :func:`soften_goals`.
    """
    problem = _load(task)
    utilities = task.get("oversubscription")
    return soften_goals(problem, utilities) if utilities else problem


def soften_goals(
    problem: "AbstractProblem", utilities: "Oversubscription"
) -> "AbstractProblem":
    """
    Turns a classical task into an oversubscription one: no goal has to be
    reached, and each has a utility for a plan that ends with it.

    :param problem: a problem with goals.
    :param utilities: what the goals are worth.
    :return: a copy without goals, whose only quality metric is the
        ``Oversubscription`` of the former ones. Action costs are dropped with
        the other metrics, as Unified Planning validates one metric at most.
    """
    from unified_planning.model import Problem
    from unified_planning.model.metrics import Oversubscription

    if not isinstance(problem, Problem):
        raise UPLabTaskError("only classical and numeric tasks can be oversubscribed")
    goals = dict.fromkeys(g for goal in problem.goals for g in _conjuncts(goal))
    if not goals:
        raise UPLabTaskError("a task without goals cannot be oversubscribed")
    first, step = utilities["first"], utilities["step"]
    soft = problem.clone()
    soft.clear_goals()
    soft.clear_quality_metrics()
    soft.add_quality_metric(
        Oversubscription({g: first + i * step for i, g in enumerate(goals)})
    )
    return soft


def _conjuncts(goal: "FNode") -> "list[FNode]":
    if goal.is_and():
        return [g for arg in goal.args for g in _conjuncts(arg)]
    return [goal]


def _load(task: "Task") -> "AbstractProblem":
    match task["format"]:
        case "pddl":
            from unified_planning.io import PDDLReader

            domain, problem = task.get("domain_file"), task.get("problem_file")
            if not domain:
                raise UPLabTaskError(f"PDDL task {task.get('id')} has no domain file")
            return PDDLReader().parse_problem(domain, problem)
        case "anml":
            from unified_planning.io import ANMLReader

            files = [task.get("domain_file"), task.get("problem_file")]
            return ANMLReader().parse_problem([f for f in files if f])
        case "python":
            return _from_factory(task)
        case other:
            raise UPLabTaskError(f"Unknown task format '{other}'")


def _from_factory(task: "Task") -> "AbstractProblem":
    path = task.get("python_path")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    module_name, _, function_name = (task.get("factory") or "").partition(":")
    factory = getattr(importlib.import_module(module_name), function_name)
    return factory(**(task.get("factory_args") or {}))


def problem_size(problem: "AbstractProblem") -> dict[str, int | None]:
    """
    :param problem: a problem.
    :return: its number of actions, fluents and objects, ``None`` where the
        problem kind has no such notion.
    """
    attributes = {"actions": "actions", "fluents": "fluents", "objects": "all_objects"}
    sizes: dict[str, int | None] = {}
    for key, attribute in attributes.items():
        value = getattr(problem, attribute, None)
        sizes[key] = None if value is None else len(value)
    return sizes
