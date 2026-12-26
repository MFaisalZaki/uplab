"""The driver of a run: ``python -m up_lab_worker <run-dir>``."""

import contextlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from up_lab_worker.classify import classify
from up_lab_worker.files import write_json
from up_lab_worker.machine import machine_info
from up_lab_worker.process import Measurement, run_measured
from up_lab_worker.schema import (
    RESULT_SCHEMA,
    Result,
    RunSpec,
    SolveOutput,
    Times,
    empty_solve_output,
)

OUTPUTS = ("solve.json", "plans.jsonl", "events.jsonl", "result.json")


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _plan_records(run_dir: Path) -> list[dict[str, Any]]:
    records = []
    with contextlib.suppress(OSError):
        for line in (run_dir / "plans.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:  # a line cut by a kill
                break
    return records


def _tail(path: Path, size: int = 4000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-size:].strip()
    except OSError:
        return ""


def _clean(run_dir: Path) -> None:
    """Removes the outputs of an earlier attempt of the run."""
    for name in OUTPUTS:
        (run_dir / name).unlink(missing_ok=True)
    for old in run_dir.glob("plans/*.plan"):
        old.unlink()


def _stamp(record: dict[str, Any]) -> Times:
    return {"wall": record.get("wall_time"), "cpu": record.get("cpu_time")}  # type: ignore[typeddict-item]


def empty_result(run: dict[str, Any]) -> Result:
    """
    :param run: the ``run.json`` (possibly empty when it could not be read).
    :return: a ``result.json`` with every key present and unknown values.
    """
    now = datetime.now(UTC).isoformat(timespec="seconds")
    solve = empty_solve_output()
    return {
        "schema": RESULT_SCHEMA,
        "run_id": run.get("run_id"),
        "status": "ERROR",
        "up_status": None,
        "exit_code": None,
        "signal": None,
        "error": None,
        "started_at": now,
        "ended_at": now,
        "resources": {"wall_time": None, "cpu_time": None, "peak_memory_mb": None},
        "phases": {**solve["phases"], "first_plan": None, "last_plan": None},
        "problem": None,
        "plans": {"count": 0, **solve["plans"]},
        "engine": solve["engine"],
        "machine": machine_info(),
    }


def _log_limit(run_dir: Path, wall_time: float, kind: str) -> None:
    record = {"t": round(wall_time, 6), "event": "limit", "kind": kind}
    with open(run_dir / "events.jsonl", "a", encoding="utf-8") as events:
        events.write(json.dumps(record) + "\n")


def _phases(solve: SolveOutput, plans: list[dict[str, Any]]) -> Any:
    phases = solve["phases"]
    return {
        "parse": phases["parse"],
        "compile": phases["compile"] or [],
        "solve": phases["solve"],
        "first_plan": _stamp(plans[0]) if plans else None,
        "last_plan": _stamp(plans[-1]) if plans else None,
    }


def _result(
    run: RunSpec, solve: SolveOutput, measured: Measurement, run_dir: Path
) -> Result:
    outcome = classify(solve, measured, _tail(run_dir / "stderr.log"))
    if outcome.limit_hit is not None:
        _log_limit(run_dir, measured.wall_time, outcome.limit_hit)
    plans = _plan_records(run_dir)
    code = measured.returncode
    return {
        **empty_result(cast(dict[str, Any], run)),
        "status": outcome.status,
        "up_status": solve["up_status"],
        "exit_code": code if code >= 0 else None,
        "signal": -code if code < 0 else None,
        "error": outcome.error,
        "started_at": measured.started_at.isoformat(timespec="seconds"),
        "ended_at": measured.ended_at.isoformat(timespec="seconds"),
        "resources": {
            "wall_time": round(measured.wall_time, 3),
            "cpu_time": round(measured.cpu_time, 3),
            "peak_memory_mb": round(measured.peak_memory_mb, 1),
        },
        "phases": _phases(solve, plans),
        "problem": solve["problem"],
        "plans": {**solve["plans"], "count": len(plans)},
        "engine": {
            "name": solve["engine"]["name"],
            "metrics": solve["engine"]["metrics"] or {},
            "log_messages": solve["engine"]["log_messages"] or [],
        },
    }


def drive(run_dir: Path) -> Result:
    """
    Runs the solving process of a run and measures it. Limits are Slurm's
    to enforce; the planner is only told its time limit.

    :param run_dir: the run directory, containing ``run.json``.
    :return: the content of ``result.json``.
    """
    run_dir = run_dir.resolve()  # the solving process runs elsewhere
    run = cast(RunSpec, _load(run_dir / "run.json"))
    _clean(run_dir)
    measured = run_measured(
        [sys.executable, "-m", "up_lab_worker.solve", str(run_dir)], run_dir
    )
    solve = cast(SolveOutput, {**empty_solve_output(), **_load(run_dir / "solve.json")})
    return _result(run, solve, measured, run_dir)


def main(argv: list[str] | None = None) -> int:
    """
    Runs a run directory and writes its ``result.json``.

    :param argv: the command-line arguments, defaults to ``sys.argv[1:]``.
    :return: the exit code: 0 whenever ``result.json`` was written.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m up_lab_worker <run-dir>", file=sys.stderr)
        return 2
    run_dir = Path(argv[0]).resolve()
    result: Result
    try:
        result = drive(run_dir)
    except Exception as error:  # result.json is written whatever happens
        result = empty_result(_load(run_dir / "run.json"))
        result["error"] = f"{type(error).__name__}: {error}"
    write_json(run_dir / "result.json", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
