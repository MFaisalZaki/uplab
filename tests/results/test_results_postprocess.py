import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from up_lab import plugins
from up_lab.config import UPLabError, load_config
from up_lab.export import tables
from up_lab.hookspecs import hookimpl
from up_lab.postprocess import PlanEntry, Processed, RunPlans, per_plan
from up_lab.records import collect


@per_plan
def lengths(run: RunPlans, plan: PlanEntry) -> dict[str, Any]:
    scale = run.options.get("scale", 1)
    return {"actions": len(plan.actions) * scale, "first": str(plan.actions[0])}


def plan_set(run: RunPlans) -> Processed:
    summary = run.output_dir() / "summary.txt"
    summary.write_text(f"{len(run.plans)} plans\n")
    distinct = sum(p.duplicate_of is None for p in run.plans)
    return Processed(
        run={"plans": len(run.plans), "distinct": distinct, "file": str(summary)},
    )


def broken(run: RunPlans) -> Processed:
    raise RuntimeError("no luck")


class _Processors:
    @hookimpl
    def uplab_plan_processors(self) -> dict[str, Any]:
        return {"lengths": lengths, "plan-set": plan_set, "broken": broken}


@pytest.fixture
def registered() -> Iterator[None]:
    plugin = _Processors()
    plugins.manager().register(plugin)
    yield
    plugins.manager().unregister(plugin)


def configure(exp_dir: Path, postprocess: list[dict[str, Any]]) -> None:
    path = exp_dir / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    config["postprocess"] = postprocess
    path.write_text(yaml.safe_dump(config))


PROCESSORS = [
    {"name": "lengths", "options": {"scale": 10}},
    {"name": "plan-set"},
    {"name": "broken"},
]


def find_run(frame: Any, task: str, variant: str, request: str) -> Any:
    where = (
        (frame["task"] == task)
        & (frame["variant"] == variant)
        & (frame["request"] == request)
    )
    return frame[where]


def test_processors_run_in_collect_and_are_exported(exp_copy: Path, registered):
    configure(exp_copy, PROCESSORS)
    with pytest.warns(UserWarning, match="broken failed: no luck"):
        assert collect(exp_copy) == 8
    result = tables(exp_copy)

    plans = find_run(result["plans"], "local/route/p1", "good", "set")
    assert plans["lengths.actions"].tolist() == [20, 10, 20]  # options apply
    assert pd.api.types.is_integer_dtype(plans["lengths.actions"])
    assert plans["lengths.first"].tolist() == ["move(a, b)", "move(a, c)", "move(a, b)"]

    run = find_run(result["runs"], "local/route/p1", "good", "set").iloc[0]
    assert (run["plan-set.plans"], run["plan-set.distinct"]) == (3, 2)
    assert run["broken.error"] == "no luck"
    summary = Path(run["plan-set.file"])
    assert (
        summary == exp_copy / "runs" / run["run"] / "postprocess/plan-set/summary.txt"
    )
    assert summary.read_text() == "3 plans\n"

    metrics = result["metrics"]
    assert list(metrics.columns) == ["run", "plan", "source", "metric", "value"]
    of_plans = metrics[metrics["source"] == "lengths"]
    assert of_plans["plan"].notna().all()
    assert metrics[metrics["source"] == "plan-set"]["plan"].isna().all()

    validation = json.loads(
        (exp_copy / "runs" / run["run"] / "validation.json").read_text()
    )
    assert validation["postprocess"]["lengths"]["plans"]["2"] == {
        "actions": 10,
        "first": "move(a, c)",
    }


def test_changed_processors_are_rerun(exp_copy: Path, registered):
    configure(exp_copy, [{"name": "plan-set"}])
    collect(exp_copy)
    written = list(exp_copy.glob("runs/*/postprocess/plan-set/summary.txt"))
    assert written
    configure(exp_copy, [])
    collect(exp_copy)
    assert not list(exp_copy.glob("runs/*/postprocess"))
    runs = tables(exp_copy)["runs"]
    assert not [c for c in runs.columns if c.startswith("plan-set.")]


def test_unknown_processor_fails_before_any_work(exp_copy: Path, registered):
    configure(exp_copy, [{"name": "nope"}])
    validations = sorted(exp_copy.glob("runs/*/validation.json"))
    before = [p.read_text() for p in validations]
    with pytest.raises(UPLabError, match=r"Unknown plan processors: \['nope'\]"):
        collect(exp_copy)
    assert [p.read_text() for p in validations] == before


def test_processor_names_are_unique(tmp_path: Path, exp: Path):
    config = yaml.safe_load((exp / "experiment.yaml").read_text())
    config["postprocess"] = [{"name": "a"}, {"name": "a"}]
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(UPLabError, match="duplicate names in postprocess"):
        load_config(path)
