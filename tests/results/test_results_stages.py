"""Stages on the fixture experiment, run by the local executor."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from up_lab.experiment import Experiment
from up_lab.stages import Layout

HERE = Path(__file__).parent
STAGES = [
    {
        "name": "count",
        "function": "stage_functions:count_plans",
        "options": {
            "scale": "${request.k}",
            "missing": "${task.nothing}",
            "label": "k=${request.k}",
        },
    },
    {"name": "first", "function": "stage_functions:first_action"},
    {
        "name": "compare",
        "function": "stage_functions:compare",
        "over": "group",
        "after": ["count"],
    },
    {"name": "broken", "function": "stage_functions:broken"},
    {
        "name": "downstream",
        "function": "stage_functions:count_plans",
        "after": ["broken"],
    },
]


def _configure(exp_dir: Path, stages: list[dict[str, Any]]) -> None:
    path = exp_dir / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    config["stages"] = stages
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    lock = {"benchmarks": {}, "planners": {}, "stages": {}}
    env = {"python": sys.executable, "source": [], "freeze_sha256": "", "packages": {}}
    lock["stages"] = {stage["name"]: env for stage in stages}
    (exp_dir / "lock.json").write_text(json.dumps(lock))


@pytest.fixture
def staged(exp_copy: Path, monkeypatch: Any) -> Experiment:
    """The fixture experiment with stages, an index, and three runs not validated."""
    runs = sorted((exp_copy / "runs").iterdir())
    index = []
    for run_dir in runs:
        run = json.loads((run_dir / "run.json").read_text())
        index.append(
            {
                "run_id": run["run_id"],
                "task": run["task"]["id"],
                "variant": run["variant"]["name"],
                "request": run["request"]["name"],
                "seed": run["seed"],
            }
        )
    (exp_copy / "runs" / "index.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in index)
    )
    for run_dir in runs[:3]:
        (run_dir / "validation.json").unlink()
    _configure(exp_copy, STAGES)
    path = os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])
    monkeypatch.setenv("PYTHONPATH", path)  # the runner imports stage_functions
    return Experiment.open(exp_copy)


def _output(exp: Experiment, run_id: str, stage: str) -> dict[str, Any]:
    path = exp.exp_dir / "runs" / run_id / "stages" / stage / "result.json"
    return json.loads(path.read_text())


def _run_of(exp: Experiment, task: str, variant: str, request: str) -> str:
    for line in (exp.exp_dir / "runs" / "index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if (entry["task"], entry["variant"], entry["request"]) == (
            task,
            variant,
            request,
        ):
            return entry["run_id"]
    raise AssertionError("no such run")


def test_stages_wait_for_their_inputs(staged: Experiment) -> None:
    status = staged.stage_status()
    assert status["plan"] == {"done": 8}
    assert status["validate"] == {"done": 5, "ready": 3}
    assert status["count"] == {"ready": 5, "waiting": 3}
    assert status["compare"] == {"waiting": 4}  # a group waits for all of count
    assert status["downstream"] == {"waiting": 8}


def test_stages_run_in_order(staged: Experiment, capsys: Any) -> None:
    staged.run()
    status = staged.stage_status()
    assert status["validate"] == {"done": 8}
    assert status["count"] == {"done": 8} and status["first"] == {"done": 8}
    assert status["compare"] == {"done": 4}  # (task, request) pairs, two variants each
    assert status["broken"] == {"failed": 8}
    assert status["downstream"] == {"skipped": 8}  # what it needs failed
    assert "broken               8 failed" in capsys.readouterr().out

    run_set = _run_of(staged, "local/route/p1", "good", "set")
    count = _output(staged, run_set, "count")
    # 3 valid plans (one a duplicate of another), times k = 3
    assert count["status"] == "done"
    assert count["run"] == {"valid": 9, "missing": None, "label": "k=3"}
    assert count["plans"] == {
        "1": {"length": 2},
        "2": {"length": 1},
        "3": {"length": 2},
    }
    assert (
        staged.exp_dir / "runs" / run_set / "stages" / "count" / "seen.txt"
    ).exists()
    assert _output(staged, run_set, "first")["plans"]["2"] == {"first": "move(a, c)"}

    compare = _output(staged, run_set, "compare")
    layout = Layout.read(staged.exp_dir)
    assert compare["item"] == layout.group_of[run_set]
    assert compare["run"] == {"members": 2, "most_plans": True}
    broken = _output(staged, run_set, "broken")
    assert broken["status"] == "failed" and "always fails" in broken["error"]


def test_collect_exports_stage_values(staged: Experiment) -> None:
    staged.run()
    staged.collect()
    tables = staged.tables()
    runs, plans = tables["runs"].set_index("run"), tables["plans"]
    run_set = _run_of(staged, "local/route/p1", "good", "set")
    assert runs.loc[run_set, "count.valid"] == 9
    assert runs.loc[run_set, "count.label"] == "k=3"
    assert runs.loc[run_set, "compare.members"] == 2
    assert not [c for c in runs.columns if c.startswith(("broken.", "downstream."))]
    lengths = plans[plans["run"] == run_set].set_index("index")["count.length"]
    assert lengths.to_dict() == {1: 2, 2: 1, 3: 2}


def test_changed_options_redo_the_stage_and_those_after_it(staged: Experiment) -> None:
    staged.run()
    stages = [dict(s) for s in STAGES]
    stages[0]["options"] = {**stages[0]["options"], "scale": 10}
    _configure(staged.exp_dir, stages)
    changed = Experiment.open(staged.exp_dir)
    status = changed.stage_status()
    assert status["count"] == {"ready": 8}
    assert status["compare"] == {"waiting": 4}  # it needs count: redone too
    assert status["first"] == {"done": 8}  # unchanged

    changed.run()
    run_set = _run_of(changed, "local/route/p1", "good", "set")
    assert _output(changed, run_set, "count")["run"]["valid"] == 30
    assert changed.stage_status()["compare"] == {"done": 4}
