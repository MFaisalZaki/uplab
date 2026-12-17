from collections.abc import Callable
from typing import Any

import pytest

from up_lab import plugins
from up_lab.config import UPLabError
from up_lab.hookspecs import hookimpl


class Plugin:
    def __init__(self) -> None:
        self.calls: list = []

    @hookimpl
    def uplab_benchmark_layouts(self) -> dict[str, Callable]:
        return {"anml": lambda root: None, "flat": lambda root: []}


def test_hook_merges_plugins(make_exp: Callable[..., Any]) -> None:
    builtin = plugins.hook("uplab_benchmark_layouts")
    assert list(builtin)[:2] == ["pddl", "anml"]
    assert isinstance(plugins.hook("uplab_log_parsers"), dict)
    plugin = Plugin()
    plugins.manager().register(plugin)
    try:
        layouts = plugins.hook("uplab_benchmark_layouts")
        assert {"pddl", "anml", "flat"} <= set(layouts)
        assert layouts["anml"] is not builtin["anml"]  # later plugins override
    finally:
        plugins.manager().unregister(plugin)


def test_only_local_and_slurm_executors(make_exp: Callable[..., Any]) -> None:
    with pytest.raises(UPLabError, match="executor"):
        make_exp(executor={"kind": "recording"})
