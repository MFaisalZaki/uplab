"""Analyses: derived triples, each analysis in its own named graph."""

from pathlib import Path
from typing import Any

import pyoxigraph as ox

from up_lab.builtin.plugin import BUILTIN_ANALYSES
from up_lab.config import UPLabError, select
from up_lab.plugins import hook
from up_lab.store import experiment_config, graph_iri, load_query, open_store, run_query


def _run(
    name: str,
    options: dict[str, Any],
    analyses: dict[str, Any],
    store: ox.Store,
    exp_dir: Path,
) -> tuple[list[ox.Triple], str]:
    """The triples of one analysis, and the label of its graph."""
    if name.endswith(".rq"):
        result = run_query(store, load_query(name, exp_dir))
        if not isinstance(result, ox.QueryTriples):
            raise UPLabError(f"Analysis {name} is not a CONSTRUCT query.")
        return list(result), Path(name).stem
    if name in analyses:
        return list(analyses[name](store, exp_dir, options)), name
    raise UPLabError(f"Unknown analysis: {name}")


def analyze(exp_dir: str | Path, names: list[str] | None = None) -> dict[str, int]:
    """
    Runs the built-in analyses, then the configured ones; the triples of each
    replace its named graph `urn:uplab:graph:<experiment>:analysis:<name>`.
    A built-in listed in `analyses:` still runs first, with the options given.

    An analysis whose name ends in `.rq` is a file with a `CONSTRUCT` query
    (its graph is named after the file stem); any other name is a callable
    of the `uplab_analyses` hook.

    :param exp_dir: The experiment directory.
    :param names: Run only the analyses with these names.
    :return: The number of triples stored per analysis.
    """
    exp_dir = Path(exp_dir)
    config = experiment_config(exp_dir)
    todo: dict[str, dict[str, Any]] = {n: {} for n in BUILTIN_ANALYSES}
    todo.update({a["name"]: a.get("options") or {} for a in config["analyses"]})
    analyses = hook("uplab_analyses")
    store = open_store(exp_dir)
    counts = {}
    for name, options in select(todo, names, "analyses").items():
        triples, label = _run(name, options, analyses, store, exp_dir)
        graph = graph_iri(config["name"], label)
        store.remove_graph(graph)
        store.extend(ox.Quad(t.subject, t.predicate, t.object, graph) for t in triples)
        counts[name] = len(triples)
    store.flush()
    return counts
