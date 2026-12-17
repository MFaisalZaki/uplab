"""Text plan files: one action per line, readable back against the problem."""

import re
from collections.abc import Hashable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

from unified_planning.exceptions import UPException
from unified_planning.model import AbstractProblem, FNode, Problem
from unified_planning.plans import (
    ActionInstance,
    Plan,
    SequentialPlan,
    TimeTriggeredPlan,
)


class UPPlanFileError(UPException):
    """Raised when a plan file cannot be read back against a problem."""


_TIMED = re.compile(r"^(\S+)\s*:\s*(.+?)(?:\s*\[\s*(\S+)\s*\])?$")
_ACTION = re.compile(r"^([^\s()]+)\s*(?:\((.*)\))?$")


def _number(value: Fraction) -> str:
    text = str(float(value))
    return text if Fraction(text) == value else str(value)


def _action(instance: ActionInstance) -> str:
    args = []
    for param in instance.actual_parameters:
        if param.is_object_exp():
            args.append(param.object().name)
        elif param.is_bool_constant():
            args.append("true" if param.bool_constant_value() else "false")
        else:
            args.append(str(param))
    return f"{instance.action.name}({', '.join(args)})"


def _expressible(plan: Plan) -> bool:
    if isinstance(plan, SequentialPlan):
        instances = plan.actions
    elif isinstance(plan, TimeTriggeredPlan):
        instances = [instance for _, instance, _ in plan.timed_actions]
    else:
        return False
    return all(i.agent is None and i.motion_paths is None for i in instances)


def plan_lines(plan: Plan) -> list[str]:
    """
    Returns the lines of the plan file of the given plan.

    :param plan: The `Plan` to write.
    :return: One line per action, or the lines of `str(plan)` for plan kinds
        the format cannot express.
    """
    if isinstance(plan, SequentialPlan) and _expressible(plan):
        return [_action(instance) for instance in plan.actions]
    if not isinstance(plan, TimeTriggeredPlan) or not _expressible(plan):
        return str(plan).splitlines()
    lines = []
    for start, instance, duration in sorted(
        plan.timed_actions, key=lambda x: (x[0], _action(x[1]))
    ):
        line = f"{_number(start)}: {_action(instance)}"
        lines.append(line if duration is None else f"{line} [{_number(duration)}]")
    return lines


def canonical_plan(plan: Plan) -> Hashable:
    """
    Returns a hashable canonical form of the given plan, used to detect duplicates.

    :param plan: The `Plan` to canonicalize.
    :return: A hashable value, equal for plans written to identical plan files.
    """
    return (plan.kind.name, tuple(plan_lines(plan)))


def write_plan(plan: Plan, path: str | Path) -> None:
    """
    Writes the given plan to a text file.

    :param plan: The `Plan` to write.
    :param path: The path of the file to write.
    """
    lines = plan_lines(plan)
    Path(path).write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _argument(problem: Problem, parameter: Any, text: str) -> FNode:
    """The expression of one argument, of the type of its parameter."""
    manager = problem.environment.expression_manager
    kind = parameter.type
    if kind.is_user_type():
        return manager.ObjectExp(problem.object(text))
    if kind.is_bool_type():
        return manager.Bool({"true": True, "false": False}[text.lower()])
    if kind.is_int_type():
        return manager.Int(int(text))
    return manager.Real(Fraction(text))


def _read_action(problem: Problem, text: str, where: str) -> ActionInstance:
    match = _ACTION.match(text.strip())
    if match is None:
        raise UPPlanFileError(f"{where}: cannot parse '{text}'")
    name, arguments = match.group(1), (match.group(2) or "").strip()
    if not problem.has_action(name):
        raise UPPlanFileError(f"{where}: unknown action '{name}'")
    action = problem.action(name)
    names = [a.strip() for a in arguments.split(",")] if arguments else []
    if len(names) != len(action.parameters):
        raise UPPlanFileError(f"{where}: wrong number of arguments for '{name}'")
    params = []
    for parameter, arg in zip(action.parameters, names, strict=True):
        try:
            params.append(_argument(problem, parameter, arg))
        except (UPException, KeyError, ValueError, ZeroDivisionError) as error:
            message = f"{where}: bad argument '{arg}' for '{name}'"
            raise UPPlanFileError(message) from error
    try:
        return ActionInstance(action, tuple(params))
    except (UPException, AssertionError) as error:
        raise UPPlanFileError(f"{where}: {error}") from error


def _fraction(text: str | None) -> Fraction | None:
    try:
        return None if text is None else Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


TimedAction = tuple[Fraction, ActionInstance, Fraction | None]


def _read_line(problem: Problem, line: str, where: str) -> ActionInstance | TimedAction:
    """An untimed action, or a timed one ``start: action [duration]``."""
    match = _TIMED.match(line)
    start = None if match is None else _fraction(match.group(1))
    if match is None or start is None:
        return _read_action(problem, line, where)
    duration = _fraction(match.group(3))
    if match.group(3) is not None and duration is None:
        raise UPPlanFileError(f"{where}: bad duration '{match.group(3)}'")
    return start, _read_action(problem, match.group(2), where), duration


def _read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise UPPlanFileError(f"{path}: {error}") from error


def _read_actions(
    problem: Problem, path: str | Path
) -> Iterator[ActionInstance | TimedAction]:
    for number, raw in enumerate(_read_text(path).splitlines(), start=1):
        line = raw.strip()
        if line and not line.startswith(";"):
            yield _read_line(problem, line, f"{path}:{number}")


def read_plan(problem: AbstractProblem, path: str | Path) -> Plan:
    """
    Reads a plan file written by :func:`write_plan`.

    :param problem: The `Problem` the plan refers to.
    :param path: The path of the plan file.
    :return: A `SequentialPlan`, or a `TimeTriggeredPlan` if the lines are timed.
    :raises: :exc:`UPPlanFileError` if the file cannot be read against the problem.
    """
    if not isinstance(problem, Problem):
        raise UPPlanFileError(
            f"{path}: plans of {type(problem).__name__} are not readable"
        )
    sequential: list[ActionInstance] = []
    timed: list[TimedAction] = []
    for action in _read_actions(problem, path):
        if isinstance(action, tuple):
            timed.append(action)
        else:
            sequential.append(action)
    if timed and sequential:
        raise UPPlanFileError(f"{path}: mixes timed and untimed actions")
    if timed or (not sequential and problem.kind.has_continuous_time()):
        return TimeTriggeredPlan(timed, problem.environment)
    return SequentialPlan(sequential, problem.environment)
