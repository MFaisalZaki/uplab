"""
Recording the items Slurm stopped at a limit.

The worker enforces no limits; Slurm does, with the ``--time`` and ``--mem``
of each array. A task Slurm stops cannot write its own result, so the
controller writes it from the task's ``sacct`` state:

- a ``plan`` run gets a ``result.json`` with status ``TIMEOUT`` or ``MEMOUT``
  (replacing an ``ERROR`` result the worker wrote after its planner was
  killed, and keeping the measurements and plans found before);
- an item of a configured stage gets a ``failed`` output.

``validate`` items are left as they are: their submission is retried like
any other lost item.
"""

import json
from pathlib import Path
from typing import Any, cast

from up_lab.config import PLAN, VALIDATE
from up_lab_worker.__main__ import empty_result
from up_lab_worker.files import write_json
from up_lab_worker.schema import LimitKind, Result, RunStatus
from up_lab_worker.stage import OUTPUT
from up_lab_worker.stage.runner import record_failure

STOPPED: dict[str, tuple[RunStatus, LimitKind]] = {
    "TIMEOUT": ("TIMEOUT", "wall_time"),
    "OUT_OF_MEMORY": ("MEMOUT", "memory"),
}
"""The ``sacct`` states of a task stopped at a limit."""


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _stop_run(run_dir: Path, status: RunStatus, kind: LimitKind, error: str) -> None:
    result = cast(Result | None, _read(run_dir / "result.json"))
    if result is not None and result["status"] != "ERROR":
        return  # the planner ended by itself before Slurm stopped the task
    if result is None:
        result = empty_result(_read(run_dir / "run.json") or {})
        result["machine"] = {}  # not the controller's: the task's is unknown
    result["status"], result["error"] = status, error
    with open(run_dir / "events.jsonl", "a", encoding="utf-8") as events:
        events.write(json.dumps({"t": None, "event": "limit", "kind": kind}) + "\n")
    write_json(run_dir / "result.json", result)


def record_stop(exp_dir: Path, stage: str, item: str, slurm_state: str) -> bool:
    """
    Records an item whose array task Slurm stopped at a limit.

    :param exp_dir: the experiment directory.
    :param stage: the stage the task ran.
    :param item: the run or group id the task ran.
    :param slurm_state: the task's ``sacct`` state, e.g. ``TIMEOUT``.
    :return: whether the task was stopped at a limit and is now recorded.
    """
    found = STOPPED.get(slurm_state.split(" ", maxsplit=1)[0].upper())
    if found is None or stage == VALIDATE:
        return False
    status, kind = found
    error = f"Slurm stopped the task: {slurm_state}"
    if stage == PLAN:
        _stop_run(exp_dir / "runs" / item, status, kind, error)
    else:
        record_failure(exp_dir / OUTPUT / stage / "stage.json", item, error)
    return True
