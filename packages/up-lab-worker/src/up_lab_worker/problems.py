"""Loading the problem of a task; shared by the worker and by validation."""

import importlib
import sys
from typing import TYPE_CHECKING

from unified_planning.exceptions import UPException

if TYPE_CHECKING:
    from unified_planning.model import AbstractProblem

    from up_lab_worker.schema import Task


class UPLabTaskError(UPException):
    """Raised when a task cannot be loaded as described."""


def load_problem(task: "Task") -> "AbstractProblem":
    """
    Loads the problem of a task.

    :param task: the ``task`` object of a ``run.json``.
    :return: the parsed or constructed problem.
    """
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
