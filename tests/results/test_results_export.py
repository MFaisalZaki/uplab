import time
from itertools import product
from pathlib import Path

import pandas as pd
import pyoxigraph as ox
import pytest

from up_lab.config import UPLabError
from up_lab.export import _metrics, export, tables
from up_lab.store import PROV, UPLAB, open_store


def test_runs_have_every_field_and_plain_names(exp: Path):
    runs = tables(exp)["runs"]
    assert len(runs) == 8
    assert list(runs.columns[:7]) == [
        "run",
        "benchmark",
        "domain",
        "problem",
        "task",
        "variant",
        "request",
    ]
    good = runs[(runs["task"] == "local/route/p1") & (runs["variant"] == "good")]
    sat = good[good["request"] == "sat"].iloc[0]
    assert (sat["benchmark"], sat["domain"], sat["problem"]) == ("local", "route", "p1")
    assert sat["outcome"] == "SOLVED"
    assert sat["best_cost"] == 2
    assert sat["problem_kind"] == "ACTION_BASED;FLAT_TYPING"  # several values
    assert pd.api.types.is_float_dtype(runs["cpu_time"])
    assert pd.api.types.is_integer_dtype(runs["seed"])
    # analysis results are columns too: FAST_RQ in the fixture adds uplab:fast
    assert "fast" in runs.columns
    assert "quality_score" in runs.columns


def test_plans_carry_their_run_and_actions(exp: Path):
    plans = tables(exp)["plans"]
    assert len(plans) == 8
    planset = plans[(plans["task"] == "local/route/p1") & (plans["request"] == "set")]
    assert planset["index"].tolist() == [1, 2, 3]
    assert planset["cost"].tolist() == [2, 5, 2]
    assert planset["actions"].tolist()[:2] == ["move(a, b)\nmove(b, c)", "move(a, c)"]
    third = planset.iloc[2]
    assert third["duplicate"] and third["duplicate_of"] == 1
    assert third["file"] == f"runs/{third['run']}/plans/00003.plan"
    assert (exp / third["file"]).is_file()
    invalid = plans[(plans["task"] == "local/route/p2") & (plans["variant"] == "bad")]
    assert invalid["valid"].tolist() == [False]


def test_tasks_and_metrics(exp: Path):
    result = tables(exp)
    tasks = result["tasks"]
    assert tasks["task"].tolist() == [
        "local/plain/q1",
        "local/route/p1",
        "local/route/p2",
    ]
    assert tasks["domain"].tolist() == ["plain", "route", "route"]
    metrics = result["metrics"]
    assert list(metrics.columns) == ["run", "plan", "source", "metric", "value"]
    assert metrics[["source", "metric", "value"]].values.tolist() == [
        ["engine", "expanded", 7]
    ]
    assert metrics["plan"].isna().all()  # a metric of the run
    runs = result["runs"]
    expanded = runs.set_index("run")["engine.expanded"]
    assert expanded[metrics["run"].iloc[0]] == 7
    assert expanded.isna().sum() == 7


def _add(
    store: ox.Store, node: str, **values: str | int | ox.NamedNode
) -> ox.NamedNode:
    """Adds `node` with the given properties of the uplab vocabulary."""
    subject = ox.NamedNode(f"urn:{node}")
    for name, value in values.items():
        predicate = ox.NamedNode(UPLAB + name)
        term = value if isinstance(value, ox.NamedNode) else ox.Literal(value)
        store.add(ox.Quad(subject, predicate, term))
    return subject


def _typed(store: ox.Store, node: ox.NamedNode, cls: str) -> None:
    rdf_type = ox.NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
    store.add(ox.Quad(node, rdf_type, ox.NamedNode(UPLAB + cls)))


def test_metrics_of_runs_and_of_many_plans():
    """The time grows with the number of metrics, not with its square."""
    store = ox.Store()
    generated_by = ox.NamedNode(PROV + "wasGeneratedBy")
    expected = []
    for r in range(4):
        found = _add(store, f"m{r}", name="found", metricSource="engine", value=r)
        run = _add(store, f"r{r}", name=f"r{r}", metric=found)
        _typed(store, run, "Run")
        expected.append([f"r{r}", None, "engine", "found", r])
    for r, p in product(range(4), range(1, 1001)):
        size = _add(store, f"m{r}-{p}", name="size", metricSource="stage", value=p % 7)
        plan = _add(store, f"r{r}-{p}", index=p, metric=size)
        _typed(store, plan, "Plan")
        store.add(ox.Quad(plan, generated_by, ox.NamedNode(f"urn:r{r}")))
        expected.append([f"r{r}", p, "stage", "size", p % 7])

    started = time.perf_counter()
    metrics = _metrics(store)
    assert time.perf_counter() - started < 2  # a few hundredths of a second

    rows = metrics.astype(object).where(metrics.notna(), None).values.tolist()
    assert sorted(rows, key=str) == sorted(expected, key=str)


def test_export_writes_csv_files(exp_copy: Path):
    written = export(exp_copy)
    assert [p.name for p in written] == [
        "runs.csv",
        "plans.csv",
        "tasks.csv",
        "metrics.csv",
    ]
    assert all(p.parent == exp_copy / "exports" for p in written)
    plans = pd.read_csv(exp_copy / "exports" / "plans.csv")
    assert len(plans) == 8
    assert "move(a, b)\nmove(b, c)" in plans["actions"].tolist()
    assert len(pd.read_csv(exp_copy / "exports" / "runs.csv")) == 8


def test_export_needs_collected_results(tmp_path: Path):
    with pytest.raises(UPLabError, match="collect"):
        tables(tmp_path)  # no store at all
    open_store(tmp_path)  # creates an empty store, closed again at once
    with pytest.raises(UPLabError, match="collect"):
        tables(tmp_path)
