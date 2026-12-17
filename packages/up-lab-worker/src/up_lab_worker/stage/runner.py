"""
The stage runner: runs one stage on one run or group of runs.

    python -m up_lab_worker.stage STAGE_JSON ITEM

``STAGE_JSON`` is the stage's ``stages/<name>/stage.json`` and ``ITEM`` a
run id or, for a group stage, a group id. The runner loads the runs' task and
validated plans, calls the stage function and writes each run's
``stages/<name>/result.json``; a group also gets
``stages/<name>/groups/<group-id>.json`` in the experiment directory.

A function that raises leaves a result with status ``failed`` and the
traceback: up-lab does not run it again. Only a runner that dies without
writing anything (killed by Slurm, out of memory) is run again.
"""

import importlib
import json
import shutil
import traceback
from pathlib import Path
from typing import Any, cast

from unified_planning.model import AbstractProblem
from unified_planning.shortcuts import get_environment

from up_lab_worker.files import write_json
from up_lab_worker.placeholders import run_values, substitute
from up_lab_worker.plans import read_plan
from up_lab_worker.problems import load_problem
from up_lab_worker.schema import (
    STAGE_RESULT_SCHEMA,
    RunSpec,
    StageOutput,
    StageSpec,
)
from up_lab_worker.stage import (
    OUTPUT,
    GroupFunction,
    PlanEntry,
    RunFunction,
    StageResult,
    StageRun,
    group_id,
)


def _function(spec: StageSpec) -> Any:
    module, _, attribute = spec["function"].partition(":")
    return getattr(importlib.import_module(module), attribute)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def members(exp_dir: Path, spec: StageSpec, item: str) -> list[str]:
    """
    :return: the runs of an item: the run itself, or the group's runs that
        were validated.
    """
    if spec["over"] == "run":
        return [item]
    runs = exp_dir / "runs"
    lines = (runs / "index.jsonl").read_text().splitlines()
    found = []
    for line in map(json.loads, filter(str.strip, lines)):
        in_group = group_id(line["task"], line["request"], line["seed"]) == item
        if in_group and (runs / line["run_id"] / "validation.json").exists():
            found.append(line["run_id"])
    return found


def _plan(problem: AbstractProblem | None, path: Path) -> Any:
    if problem is None:
        return None
    try:
        return read_plan(problem, path)
    except Exception:  # an unreadable plan is passed as None
        return None


def _plans(run_dir: Path, problem: AbstractProblem | None) -> list[PlanEntry]:
    found = {}
    plans_file = run_dir / "plans.jsonl"
    if plans_file.exists():
        for line in filter(str.strip, plans_file.read_text().splitlines()):
            entry = json.loads(line)
            found[entry["index"]] = run_dir / entry["file"]
    validation = _read_json(run_dir / "validation.json")
    return [
        PlanEntry(
            index=p["index"],
            file=found[p["index"]],
            plan=_plan(problem, found[p["index"]]),
            valid=p["valid"],
            cost=p["cost"],
            duplicate_of=p["duplicate_of"],
        )
        for p in validation["plans"]
        if p["index"] in found
    ]


def _problem(run: RunSpec, cache: dict[str, Any]) -> AbstractProblem | None:
    task_id = run["task"]["id"]
    if task_id not in cache:
        try:
            cache[task_id] = load_problem(run["task"])
        except Exception:  # passed as None; the function decides
            cache[task_id] = None
    return cache[task_id]


def stage_run(spec: StageSpec, run_dir: Path, cache: dict[str, Any]) -> StageRun:
    """
    :return: what the stage function gets for one run; the output directory
        is emptied first.
    """
    run: RunSpec = _read_json(run_dir / "run.json")
    shutil.rmtree(run_dir / OUTPUT / spec["name"], ignore_errors=True)
    problem = _problem(run, cache)
    return StageRun(
        stage=spec["name"],
        options=substitute(
            spec["options"],
            run_values(run["task"], run["variant"], run["request"], run["seed"]),
        ),
        run=run,
        run_dir=run_dir,
        problem=problem,
        plans=_plans(run_dir, problem),
    )


def _output(spec: StageSpec, item: str, result: StageResult) -> StageOutput:
    if not isinstance(result, StageResult):
        raise TypeError(f"returned {type(result).__name__}, not StageResult")
    return {
        "schema": STAGE_RESULT_SCHEMA,
        "stage": spec["name"],
        "hash": spec["hash"],
        "item": item,
        "status": "done",
        "error": None,
        "run": dict(result.run),
        "plans": {str(index): dict(v) for index, v in result.plans.items()},
    }


def _failed(spec: StageSpec, item: str, error: str) -> StageOutput:
    return {
        "schema": STAGE_RESULT_SCHEMA,
        "stage": spec["name"],
        "hash": spec["hash"],
        "item": item,
        "status": "failed",
        "error": error,
        "run": {},
        "plans": {},
    }


def _call(spec: StageSpec, item: str, runs: list[StageRun]) -> dict[str, StageOutput]:
    if spec["over"] == "run":
        result = cast(RunFunction, _function(spec))(runs[0])
        return {item: _output(spec, item, result)}
    results = cast(GroupFunction, _function(spec))(runs)
    return {
        run.run["run_id"]: _output(
            spec, item, results.get(run.run["run_id"], StageResult())
        )
        for run in runs
    }


def run_stage(stage_json: str | Path, item: str) -> bool:
    """
    Runs the stage on one item and writes its outputs.

    :param stage_json: the stage's ``stage.json``.
    :param item: a run id, or a group id for a group stage.
    :return: whether the stage function succeeded.
    """
    spec: StageSpec = _read_json(Path(stage_json))
    exp_dir = Path(spec["exp_dir"])
    environment = get_environment()
    environment.credits_stream = None
    environment.error_used_name = False  # as the worker and validation read tasks
    run_ids = members(exp_dir, spec, item)
    try:
        cache: dict[str, Any] = {}
        runs = [stage_run(spec, exp_dir / "runs" / r, cache) for r in run_ids]
        outputs = _call(spec, item, runs)
    except Exception:  # the function's failure is the stage's result
        record_failure(stage_json, item, traceback.format_exc())
        return False
    _write(spec, item, outputs, ok=True)
    return True


def record_failure(stage_json: str | Path, item: str, error: str) -> None:
    """
    Writes the outputs of a stage that failed on an item, for every run of
    the item: what a raising function leaves, and what the Slurm controller
    writes for an item Slurm stopped.

    :param stage_json: the stage's ``stage.json``.
    :param item: a run id, or a group id for a group stage.
    :param error: why it failed.
    """
    spec: StageSpec = _read_json(Path(stage_json))
    run_ids = members(Path(spec["exp_dir"]), spec, item)
    failure = _failed(spec, item, error)
    _write(spec, item, dict.fromkeys(run_ids, failure), ok=False)


def _write(
    spec: StageSpec, item: str, outputs: dict[str, StageOutput], ok: bool
) -> None:
    exp_dir = Path(spec["exp_dir"])
    for run_id, output in outputs.items():
        write_json(
            exp_dir / "runs" / run_id / OUTPUT / spec["name"] / "result.json", output
        )
    if spec["over"] == "group":
        marker = {
            "hash": spec["hash"],
            "status": "done" if ok else "failed",
            "runs": list(outputs),
        }
        write_json(exp_dir / OUTPUT / spec["name"] / "groups" / f"{item}.json", marker)
