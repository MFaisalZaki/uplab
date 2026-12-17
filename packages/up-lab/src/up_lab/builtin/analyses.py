"""Built-in analyses: reference costs and per-run scores."""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyoxigraph as ox

from up_lab.store import UPLAB, XSD, query

Row = dict[str, Any]


def triple(subject: str, name: str, value: Any) -> ox.Triple:
    """
    Builds a triple with a `uplab:` property and a typed literal.

    :param subject: The subject IRI.
    :param name: The local name of the property.
    :param value: A bool, int, float or str.
    :return: The triple.
    """
    if isinstance(value, bool):
        literal = ox.Literal(str(value).lower(), datatype=ox.NamedNode(XSD + "boolean"))
    elif isinstance(value, int):
        literal = ox.Literal(str(value), datatype=ox.NamedNode(XSD + "integer"))
    elif isinstance(value, float):
        literal = ox.Literal(repr(value), datatype=ox.NamedNode(XSD + "double"))
    else:
        literal = ox.Literal(str(value))
    return ox.Triple(ox.NamedNode(subject), ox.NamedNode(UPLAB + name), literal)


def _rows(store: ox.Store, sparql: str) -> list[dict[str, Any]]:
    """Query solutions as dictionaries, unbound variables as `None`."""
    rows = query(store, sparql).astype(object).to_dict("records")
    return [{k: None if pd.isna(v) else v for k, v in row.items()} for row in rows]


def reference_cost(
    store: ox.Store, exp_dir: Path, options: dict[str, Any]
) -> Iterator[ox.Triple]:
    """
    Reference cost of every task: the one of the benchmark manifest if
    present, else the best valid cost over all runs of the experiment.

    :param store: The store.
    :param exp_dir: The experiment directory.
    :param options: Unused.
    :return: `uplab:effectiveReferenceCost` and `uplab:referenceCostSource`
        (`manifest` or `best-known`) for each task with a known cost.
    """
    sparql = """
        SELECT ?task (SAMPLE(?manifest) AS ?given) (MIN(?cost) AS ?best) WHERE {
          ?task a uplab:Task .
          OPTIONAL { ?task uplab:referenceCost ?manifest }
          OPTIONAL { ?run uplab:task ?task ; uplab:bestCost ?cost }
        } GROUP BY ?task"""
    for row in _rows(store, sparql):
        source = "manifest" if row["given"] is not None else "best-known"
        cost = row["given"] if row["given"] is not None else row["best"]
        if cost is not None:
            yield triple(row["task"], "effectiveReferenceCost", float(cost))
            yield triple(row["task"], "referenceCostSource", source)


def _covered(row: Row) -> bool:
    return row["outcome"] == "SOLVED" or (
        row["outcome"] == "TIMEOUT" and bool(row["valid"])
    )


def _quality(row: Row, covered: bool) -> float | None:
    if not covered:
        return 0.0
    if row["best"] is None or row["ref"] is None:
        return None
    return min(1.0, row["ref"] / row["best"] if row["best"] > 0 else 1.0)


def _agile(row: Row, covered: bool, base: float | None) -> float | None:
    if not covered:
        return 0.0
    time = row["first"] if row["first"] is not None else row["cpu"]
    if time is None:
        return None
    if time <= 1:
        return 1.0
    return None if base is None or base <= 1 else _log_score(time, base)


def _log_score(time: float, base: float) -> float:
    """``1 - log(t) / log(T)``, at least 0: the IPC agile score."""
    return max(0.0, 1 - math.log(time) / math.log(base))


def _par10(row: Row, covered: bool) -> float | None:
    if covered:
        return None if row["cpu"] is None else float(row["cpu"])
    return None if row["limit"] is None else 10.0 * row["limit"]


def scores(
    store: ox.Store, exp_dir: Path, options: dict[str, Any]
) -> Iterator[ox.Triple]:
    """
    Per-run scores; needs the graph of the `reference-cost` analysis.

    - `uplab:coverage`: 1 if the outcome is `SOLVED`, or `TIMEOUT` with at
      least one valid plan (anytime and plan-set runs), else 0; with
      `uplab:coverageUnvalidated true` when no plan could be validated.
    - `uplab:qualityScore`: IPC satisficing score, reference cost / best
      valid cost (at most 1), 0 if not covered, absent if a cost is unknown.
    - `uplab:agileScore`: IPC-2018 agile score on the CPU time `t` to the
      first plan with base `T`: 1 if `t <= 1`, else `1 - log(t)/log(T)`;
      0 if not covered.
    - `uplab:par10`: CPU time, or 10 x the time limit if not covered.

    :param store: The store.
    :param exp_dir: The experiment directory.
    :param options: `agile_base`: the `T` of the agile score in seconds
        (default: the time limit of the run; the IPC uses 300).
    :return: The score triples of every run.
    """
    sparql = """
        SELECT ?run ?outcome ?valid ?best ?ref ?first ?cpu ?limit WHERE {
          ?run a uplab:Run ; uplab:outcome ?outcome ; uplab:task ?task .
          OPTIONAL { ?run uplab:plansValid ?valid }
          OPTIONAL { ?run uplab:bestCost ?best }
          OPTIONAL { ?task uplab:effectiveReferenceCost ?ref }
          OPTIONAL { ?run uplab:firstPlanCpuTime ?first }
          OPTIONAL { ?run uplab:cpuTime ?cpu }
          OPTIONAL { ?run uplab:timeLimit ?limit }
        }"""
    for row in _rows(store, sparql):
        run, covered = row["run"], _covered(row)
        yield triple(run, "coverage", int(covered))
        if covered and not row["valid"]:
            yield triple(run, "coverageUnvalidated", True)
        base = options.get("agile_base") or row["limit"]
        values = {
            "qualityScore": _quality(row, covered),
            "agileScore": _agile(row, covered, base),
            "par10": _par10(row, covered),
        }
        for name, value in values.items():
            if value is not None:
                yield triple(run, name, value)
