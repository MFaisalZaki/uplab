"""
Flat tables of an experiment's results (``uplab export``): every run, plan,
task and engine metric in the store, for analysis outside up-lab.
"""

import re
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyoxigraph as ox

from up_lab.config import UPLabError
from up_lab.store import open_store, query, run_query, to_python

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
PROV = "http://www.w3.org/ns/prov#"
UPLAB = "urn:uplab:ns#"

# Links that repeat another column (prov:used is the task, wasAssociatedWith
# the variant) and the metrics, which have a table of their own.
_SKIP = {RDF_TYPE, PROV + "used", PROV + "wasAssociatedWith", UPLAB + "metric"}

# Every property of every resource of a class; a linked resource stands for
# its name (a variant, a domain) or its index (a plan).
_PROPERTIES = """SELECT DISTINCT ?s ?p ?value WHERE {
  ?s a uplab:%s ; ?p ?o .
  OPTIONAL { ?o uplab:name ?name }
  OPTIONAL { ?o uplab:index ?index }
  BIND(COALESCE(?name, ?index, ?o) AS ?value) }"""

# Metrics of runs (engine, log parser, plan processors) and of plans (plan
# processors); ?plan is unbound for those of a run.
# The details of a metric are joined inside each branch: joined after the UNION,
# they take time quadratic in the number of metrics.
_METRICS = """SELECT DISTINCT ?run ?plan ?source ?metric ?value WHERE {
  { ?r a uplab:Run ; uplab:name ?run ; uplab:metric ?m .
    ?m uplab:name ?metric ; uplab:metricSource ?source ; uplab:value ?value }
  UNION
  { ?p a uplab:Plan ; uplab:index ?plan ; uplab:metric ?m ;
       prov:wasGeneratedBy/uplab:name ?run .
    ?m uplab:name ?metric ; uplab:metricSource ?source ; uplab:value ?value } }
  ORDER BY ?run ?plan ?source ?metric"""

_RUN_KEYS = ["run", "benchmark", "domain", "problem", "task", "variant", "request"]
_PLAN_KEYS = [*_RUN_KEYS, "seed", "index"]
_TASK_KEYS = ["task", "benchmark", "domain", "problem"]


def _column(iri: str) -> str:
    """The column of a property: its local name in snake case."""
    local = iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", local).lower()


def _one(values: pd.Series) -> Any:
    """The value of a property; several values (e.g. problem kinds) joined."""
    if len(values) == 1:
        return values.iloc[0]
    return ";".join(sorted(str(value) for value in values))


def _table(store: ox.Store, cls: str) -> pd.DataFrame:
    """One row per resource of `cls`, one column per property."""
    triples = query(store, _PROPERTIES % cls)
    triples = triples[~triples["p"].isin(list(_SKIP))]
    if triples.empty:
        return pd.DataFrame()
    columns = [_column(iri) for iri in triples["p"]]
    values = triples.assign(column=columns).groupby(["s", "column"])["value"]
    wide = cast(pd.DataFrame, values.agg(_one).unstack("column"))
    wide.columns.name = None
    return wide.reset_index(drop=True).infer_objects()


def _ordered(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The key columns first, then the rest by name."""
    lead = [key for key in keys if key in df.columns]
    rest = sorted(column for column in df.columns if column not in lead)
    return cast(pd.DataFrame, df[lead + rest])


def _metrics(store: ox.Store) -> pd.DataFrame:
    columns = ["run", "plan", "source", "metric", "value"]
    rows = [[to_python(row[c]) for c in columns] for row in run_query(store, _METRICS)]
    # `value` mixes integers, floats and text: keep each value's own type.
    metrics = pd.DataFrame(rows, columns=columns, dtype=object)
    return metrics.astype({"plan": "Int64"})


def _with_metrics(
    table: pd.DataFrame, metrics: pd.DataFrame, keys: list[str]
) -> pd.DataFrame:
    """`table` with a column ``<source>.<metric>`` per metric, at the end."""
    if metrics.empty:
        return table
    named = metrics.assign(column=metrics["source"] + "." + metrics["metric"])
    wide = named.groupby([*keys, "column"])["value"].first().unstack("column")
    wide.columns.name = None
    wide = wide.reset_index().infer_objects()
    if "plan" in keys:
        wide = wide.rename(columns={"plan": "index"}).astype({"index": "int64"})
    on = ["index" if key == "plan" else key for key in keys]
    return table.merge(wide, on=on, how="left")


def _tasks(store: ox.Store) -> pd.DataFrame:
    tasks = _table(store, "Task").rename(columns={"name": "task"})
    if tasks.empty:
        return tasks
    tasks["benchmark"] = tasks["task"].str.split("/").str[0]
    return _ordered(tasks, _TASK_KEYS).sort_values("task", ignore_index=True)


def _runs(store: ox.Store, tasks: pd.DataFrame) -> pd.DataFrame:
    runs = _table(store, "Run").rename(columns={"name": "run"})
    where = tasks[["task", "benchmark", "domain", "problem"]]
    runs = runs.merge(where, on="task", how="left")
    order = ["task", "variant", "request", "seed"]
    return _ordered(runs, _RUN_KEYS).sort_values(order, ignore_index=True)


def _actions(path: Path) -> str | None:
    """The plan file's text: one action per line."""
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def _plans(store: ox.Store, runs: pd.DataFrame, exp_dir: Path) -> pd.DataFrame:
    plans = _table(store, "Plan").rename(columns={"was_generated_by": "run"})
    if plans.empty:
        return pd.DataFrame(columns=[*_PLAN_KEYS, "actions"])
    plans = plans.rename(columns={"kind": "plan_kind"})
    where = runs[["run", *_RUN_KEYS[1:], "seed"]]
    plans = plans.merge(where, on="run", how="left")
    files = [
        f"runs/{run}/{file}" for run, file in zip(plans.run, plans.file, strict=True)
    ]
    plans["file"] = files
    plans["actions"] = [_actions(exp_dir / file) for file in files]
    order = ["task", "variant", "request", "seed", "index"]
    return _ordered(plans, _PLAN_KEYS).sort_values(order, ignore_index=True)


def tables(exp_dir: str | Path) -> dict[str, pd.DataFrame]:
    """
    Reads the results of an experiment into flat tables.

    :param exp_dir: The experiment directory, after ``uplab collect``.
    :return: ``runs`` (one row per run, every recorded field), ``plans`` (one
        row per plan, with its run's coordinates and its actions, one per
        line), ``tasks`` and ``metrics`` (one row per metric: what the engine,
        a log parser or a plan processor reported for a run or a plan). Each
        metric is also a column ``<source>.<metric>`` of ``runs`` or ``plans``.
    :raises UPLabError: if the store has no runs.
    """
    exp_dir = Path(exp_dir)
    store = open_store(exp_dir, read_only=True)
    tasks = _tasks(store)
    if tasks.empty:
        raise UPLabError(f"No results in {exp_dir}: run 'uplab collect' first")
    runs, metrics = _runs(store, tasks), _metrics(store)
    of_plan = metrics["plan"].notna()
    of_runs = cast(pd.DataFrame, metrics.loc[~of_plan])
    of_plans = cast(pd.DataFrame, metrics.loc[of_plan])
    return {
        "runs": _with_metrics(runs, of_runs, ["run"]),
        "plans": _with_metrics(_plans(store, runs, exp_dir), of_plans, ["run", "plan"]),
        "tasks": tasks,
        "metrics": metrics,
    }


def export(exp_dir: str | Path) -> list[Path]:
    """
    Writes :func:`tables` as CSV files to `<exp-dir>/exports/<table>.csv`.

    :param exp_dir: The experiment directory, after ``uplab collect``.
    :return: The written files.
    """
    exp_dir = Path(exp_dir)
    frames = tables(exp_dir)
    (exp_dir / "exports").mkdir(exist_ok=True)
    written = []
    for name, frame in frames.items():
        path = exp_dir / "exports" / f"{name}.csv"
        frame.to_csv(path, index=False)
        written.append(path)
    return written
