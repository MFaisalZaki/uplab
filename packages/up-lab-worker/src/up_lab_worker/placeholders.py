"""
``${name}`` placeholders in planner parameters and stage options.

The names of a run are ``seed``, ``task.<field or attribute>`` (an attribute
wins over a field of the same name), ``request.<field>`` and
``variant.<field>``. A string that is one placeholder becomes the value
itself (a list, a number, ...); placeholders inside a longer string are
replaced by the value's text. An unknown ``task.``, ``request.`` or
``variant.`` name has the value ``None``; any other unknown placeholder is
left as it is.
"""

import re
from collections.abc import Mapping
from typing import Any

PLACEHOLDER = re.compile(r"\$\{([\w.-]+)\}")
_SCOPES = ("task.", "request.", "variant.")


def run_values(
    task: Mapping[str, Any],
    variant: Mapping[str, Any],
    request: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """:return: the placeholder names of a run and their values."""
    values: dict[str, Any] = {"seed": seed}
    for scope, fields in (("request", request), ("variant", variant), ("task", task)):
        values.update({f"{scope}.{k}": v for k, v in fields.items()})
    attributes = task.get("attributes") or {}
    values.update({f"task.{k}": v for k, v in attributes.items()})
    return values


def _value(values: Mapping[str, Any], match: re.Match[str]) -> Any:
    name = match[1]
    if name in values:
        return values[name]
    return None if name.startswith(_SCOPES) else match[0]


def substitute(value: Any, values: Mapping[str, Any]) -> Any:
    """
    :param value: parameters or options: nested dicts, lists and strings.
    :param values: placeholder names and their values.
    :return: the value with its placeholders replaced.
    """
    if isinstance(value, dict):
        return {key: substitute(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute(item, values) for item in value]
    if not isinstance(value, str):
        return value
    whole = PLACEHOLDER.fullmatch(value)
    if whole:
        return _value(values, whole)
    return PLACEHOLDER.sub(lambda m: str(_value(values, m)), value)
