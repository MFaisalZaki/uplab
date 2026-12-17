"""
The records the orchestrator passes between its steps.

``run.json`` and ``result.json`` are defined once, in
:mod:`up_lab_worker.schema`, and re-exported here; this module adds the
files only the orchestrator writes: ``lock.json`` and ``runs/index.jsonl``.
"""

from typing import Any, NotRequired, TypedDict

from up_lab_worker.schema import Result, RunSpec, Task

__all__ = [
    "BenchmarkLock",
    "IndexLine",
    "Lock",
    "PlannerLock",
    "Result",
    "RunSpec",
    "Task",
]

LOCK_SCHEMA = "uplab/lock/1"


class BenchmarkLock(TypedDict):
    """Where a benchmark source was fetched, and at which commit."""

    source: str
    rev: str | None
    path: str
    commit: str | None


class PlannerLock(TypedDict):
    """A planner's or stage's environment: its Python and what is in it."""

    python: str
    source: list[str]
    freeze_sha256: str
    packages: dict[str, str]
    inputs_sha256: NotRequired[str]


class Lock(TypedDict):
    """``lock.json``: the resolved inputs of an experiment."""

    schema: NotRequired[str]
    benchmarks: dict[str, BenchmarkLock]
    planners: dict[str, PlannerLock]
    stages: NotRequired[dict[str, PlannerLock]]


class IndexLine(TypedDict):
    """A line of ``runs/index.jsonl``."""

    run_id: str
    task: str
    variant: str
    request: str
    seed: int


RawTask = dict[str, Any]
"""A task as a layout or a manifest gives it, before selection."""
