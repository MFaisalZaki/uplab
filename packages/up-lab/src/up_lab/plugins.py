"""Plugin manager: built-ins, then entry points of the group ``up_lab``."""

import importlib
from collections.abc import Callable
from functools import cache
from typing import Any

import pluggy

from up_lab import hookspecs
from up_lab.hookspecs import PROJECT, hookimpl


class _CorePlugin:
    """Built-in benchmark layouts."""

    @hookimpl
    def uplab_benchmark_layouts(self) -> dict[str, Callable]:
        from up_lab import benchmarks

        return {"pddl": benchmarks.pddl_layout, "anml": benchmarks.anml_layout}


@cache
def manager() -> pluggy.PluginManager:
    """
    :return: the plugin manager with built-in and installed plugins.
    """
    pm = pluggy.PluginManager(PROJECT)
    pm.add_hookspecs(hookspecs)
    pm.register(_CorePlugin(), name="up_lab.core")
    try:
        pm.register(importlib.import_module("up_lab.builtin.plugin"))
    except ModuleNotFoundError as error:
        if error.name != "up_lab.builtin.plugin":
            raise
    pm.load_setuptools_entrypoints(PROJECT)
    return pm


def hook(name: str) -> dict[str, Any]:
    """
    Merges what every plugin returns for a hook; plugins registered later
    (installed ones) override built-ins of the same name.

    :param name: a hook name, e.g. ``uplab_analyses``.
    :return: the merged mapping from names to callables (query texts for
        ``uplab_queries``).
    """
    merged: dict[str, Any] = {}
    # pluggy returns results last-registered first.
    for result in reversed(getattr(manager().hook, name)()):
        merged.update(result or {})
    return merged
