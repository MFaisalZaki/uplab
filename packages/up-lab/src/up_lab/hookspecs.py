"""Plugin hooks of up-lab; each returns a ``dict`` of named callables (or texts)."""

from collections.abc import Callable

import pluggy

PROJECT = "up_lab"

hookspec = pluggy.HookspecMarker(PROJECT)
hookimpl = pluggy.HookimplMarker(PROJECT)


@hookspec
def uplab_benchmark_layouts() -> dict[str, Callable]:  # type: ignore[empty-body]
    """
    :return: layout detectors ``(root: Path) -> list[dict] | None`` giving
        task dicts as in the benchmark manifest, or ``None`` on no match.
    """


@hookspec
def uplab_analyses() -> dict[str, Callable]:  # type: ignore[empty-body]
    """
    :return: analyses ``(store, exp_dir: Path, options: dict) ->
        Iterable[pyoxigraph.Triple]``.
    """


@hookspec
def uplab_renderers() -> dict[str, Callable]:  # type: ignore[empty-body]
    """
    :return: renderers ``(df: DataFrame, stem: Path, options: dict) ->
        list[Path]``.
    """


@hookspec
def uplab_queries() -> dict[str, str]:  # type: ignore[empty-body]
    """
    :return: SPARQL queries by name, usable in reports as ``builtin:<name>``
        (up-lab's own queries take precedence) or ``plugin:<name>``.
    """


@hookspec
def uplab_log_parsers() -> dict[str, Callable]:  # type: ignore[empty-body]
    """
    :return: log parsers ``(stdout: str) -> dict``, keyed by engine name.
    """


@hookspec
def uplab_plan_processors() -> dict[str, Callable]:  # type: ignore[empty-body]
    """
    :return: plan processors ``(RunPlans) -> Processed`` by name, run during
        ``collect`` when listed under ``postprocess:``; see
        :mod:`up_lab.postprocess`.
    """
