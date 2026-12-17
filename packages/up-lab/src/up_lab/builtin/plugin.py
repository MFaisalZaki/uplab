"""The built-in analyses and renderers, registered like any plugin."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pyoxigraph as ox

from up_lab.builtin import analyses, renderers
from up_lab.hookspecs import hookimpl

BUILTIN_ANALYSES = {
    "reference-cost": analyses.reference_cost,
    "scores": analyses.scores,
}
"""Analyses that ``analyze`` always runs first, in this order."""


@hookimpl
def uplab_analyses() -> dict[str, Callable[..., Iterable[ox.Triple]]]:
    """
    :return: the built-in analyses.
    """
    return dict(BUILTIN_ANALYSES)


@hookimpl
def uplab_renderers() -> dict[str, Callable[..., list[Path]]]:
    """
    :return: the built-in renderers.
    """
    return dict(renderers.renderers())


@hookimpl
def uplab_queries() -> dict[str, str]:
    """
    :return: nothing: the built-in queries are the files of ``up_lab/queries``.
    """
    return {}


@hookimpl
def uplab_log_parsers() -> dict[str, Callable[[str], dict[str, Any]]]:
    """
    :return: no log parser is built in; plugins add them per engine name.
    """
    return {}
