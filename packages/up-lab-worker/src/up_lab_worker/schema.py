"""
The files a run reads and writes, as typed dictionaries.

``run.json`` is written by ``up_lab.build`` and read here; ``result.json`` is
written here and read by ``up_lab``. Both sides use these definitions; the
JSON layouts are documented in ``docs/architecture.md``.
"""

from typing import Any, Literal, NotRequired, TypedDict

RUN_SCHEMA = "uplab/run/1"
RESULT_SCHEMA = "uplab/result/1"
STAGE_SCHEMA = "uplab/stage/1"
STAGE_RESULT_SCHEMA = "uplab/stage-result/1"

RunStatus = Literal[
    "SOLVED", "UNSOLVABLE", "COMPILED", "TIMEOUT", "MEMOUT", "UNSUPPORTED", "ERROR"
]
LimitKind = Literal["wall_time", "cpu_time", "memory"]
FAILED: tuple[RunStatus, ...] = ("ERROR", "MEMOUT", "UNSUPPORTED")
"""Statuses that carry an error message."""


class Oversubscription(TypedDict):
    """The utilities of a task whose goals are soft: goal number ``i``, from 0
    in the order of the problem file, is worth ``first + i * step``."""

    first: int
    step: int


class Task(TypedDict):
    """The ``task`` of a ``run.json``: files to parse, or a Python factory."""

    id: str
    source: str
    source_rev: str | None
    domain: str
    problem: str
    format: Literal["pddl", "anml", "python"]
    domain_file: NotRequired[str | None]
    problem_file: NotRequired[str | None]
    files_sha256: NotRequired[dict[str, str]]
    factory: NotRequired[str | None]
    factory_args: NotRequired[dict[str, Any]]
    python_path: NotRequired[str | None]
    reference_cost: NotRequired[float | None]
    tags: NotRequired[list[str]]
    attributes: NotRequired[dict[str, Any]]
    oversubscription: NotRequired[Oversubscription]


class Step(TypedDict):
    """One engine of a variant's pipeline, its parameters substituted."""

    engine: str
    params: NotRequired[dict[str, Any]]
    compilation_kind: NotRequired[str | None]


class Variant(TypedDict):
    name: str
    planner: str
    pipeline: list[Step]
    compile_only: NotRequired[bool]


class Request(TypedDict):
    name: str
    mode: Literal["oneshot", "anytime", "planset"]
    k: int | None
    quality_bound: float | None
    diversity: Any


class Limits(TypedDict):
    time: float | None
    memory_mb: int | None
    cores: int


class RunSpec(TypedDict):
    """A ``run.json``."""

    schema: str
    run_id: str
    experiment: str
    seed: int
    task: Task
    variant: Variant
    request: Request
    limits: Limits
    planner_env: dict[str, Any]


class Times(TypedDict):
    wall: float
    cpu: float


class Resources(TypedDict):
    wall_time: float | None
    cpu_time: float | None
    peak_memory_mb: float | None


class Phases(TypedDict):
    parse: Times | None
    compile: list[dict[str, Any]]
    solve: Times | None
    first_plan: NotRequired[Times | None]
    last_plan: NotRequired[Times | None]


class PlanSummary(TypedDict):
    count: NotRequired[int]
    claimed_optimal: bool | None
    claimed_complete: bool | None


class EngineInfo(TypedDict):
    name: str | None
    metrics: dict[str, Any]
    log_messages: list[dict[str, str]]


class SolveOutput(TypedDict):
    """``solve.json``: what the solving process reports to the driver."""

    status: RunStatus | None
    up_status: str | None
    error: str | None
    phases: Phases
    problem: dict[str, Any] | None
    plans: PlanSummary
    engine: EngineInfo


class Result(TypedDict):
    """A ``result.json``."""

    schema: str
    run_id: str | None
    status: RunStatus
    up_status: str | None
    exit_code: int | None
    signal: int | None
    error: str | None
    started_at: str
    ended_at: str
    resources: Resources
    phases: Phases
    problem: dict[str, Any] | None
    plans: PlanSummary
    engine: EngineInfo
    machine: dict[str, Any]


class StageSpec(TypedDict):
    """``stages/<name>/stage.json``: what the stage runner needs of a stage."""

    schema: str
    name: str
    function: str
    """``module:attribute`` of the stage function."""
    over: Literal["run", "group"]
    after: list[str]
    options: dict[str, Any]
    """As configured: placeholders are replaced per run by the runner."""
    hash: str
    """Of everything above that decides the stage's output."""
    exp_dir: str


class StageOutput(TypedDict):
    """``runs/<id>/stages/<name>/result.json``: a stage's output for one run."""

    schema: str
    stage: str
    hash: str
    item: str
    """The run id, or the group id of a group stage."""
    status: Literal["done", "failed"]
    error: str | None
    run: dict[str, Any]
    plans: dict[str, dict[str, Any]]
    """Values per plan index (a string, as JSON keys are)."""


def empty_solve_output() -> SolveOutput:
    """
    :return: a ``solve.json`` with every key present and nothing known yet.
    """
    return {
        "status": None,
        "up_status": None,
        "error": None,
        "phases": {"parse": None, "compile": [], "solve": None},
        "problem": None,
        "plans": {"claimed_optimal": None, "claimed_complete": None},
        "engine": {"name": None, "metrics": {}, "log_messages": []},
    }
