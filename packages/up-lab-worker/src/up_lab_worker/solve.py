"""The solving process of a run: ``python -m up_lab_worker.solve <run-dir>``."""

# The clock starts before unified_planning is imported, so that its import
# time counts in the parse phase like any planner's start-up.
# ruff: noqa: E402

import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import IO, Any

_START = float(os.environ.get("UP_LAB_START") or time.time())

from unified_planning.engines import CompilationKind, Engine
from unified_planning.engines.mixins import (
    AnytimePlannerMixin,
    CompilerMixin,
    OneshotPlannerMixin,
)
from unified_planning.engines.results import CompilerResult
from unified_planning.engines.results import PlanGenerationResultStatus as Status
from unified_planning.environment import get_environment
from unified_planning.exceptions import UPException
from unified_planning.model import AbstractProblem
from unified_planning.plans import Plan

from up_lab_worker.files import write_json
from up_lab_worker.mixins import PlanSetPlannerMixin
from up_lab_worker.plans import canonical_plan, plan_actions, write_plan
from up_lab_worker.problems import load_problem, problem_size
from up_lab_worker.schema import (
    FAILED,
    RunSpec,
    RunStatus,
    SolveOutput,
    Step,
    Times,
    empty_solve_output,
)

STATUS_OF_UP_STATUS: dict[Status, RunStatus] = {
    Status.TIMEOUT: "TIMEOUT",
    Status.MEMOUT: "MEMOUT",
    Status.UNSUPPORTED_PROBLEM: "UNSUPPORTED",
    Status.INTERNAL_ERROR: "ERROR",
    Status.UNSOLVABLE_PROVEN: "UNSOLVABLE",
    Status.UNSOLVABLE_INCOMPLETELY: "UNSOLVABLE",
}


class UPLabWorkerError(UPException):
    """Raised when a run cannot be executed as described by its `run.json`."""


class UPLabUnsupportedError(UPLabWorkerError):
    """Raised when an engine of the pipeline does not support the problem."""


def _clock() -> tuple[float, float]:
    """Returns wall and CPU seconds (children included) since the process started."""
    t = os.times()
    cpu = t.user + t.system + t.children_user + t.children_system
    return time.time() - _START, cpu


def _since(start: tuple[float, float]) -> Times:
    wall, cpu = _clock()
    return {"wall": round(wall - start[0], 6), "cpu": round(cpu - start[1], 6)}


def engine_class(spec: str) -> type[Engine]:
    """
    Returns the engine class of a pipeline step.

    :param spec: A UP engine name, or `"module:Class"`.
    :return: The engine class, taken from the UP `Factory`.
    """
    factory = get_environment().factory
    if ":" in spec and spec not in factory.engines:
        module_name, _, class_name = spec.partition(":")
        factory.add_engine(spec, module_name, class_name)
    return factory.engine(spec)


def _check_support(cls: type[Engine], spec: str, problem: AbstractProblem) -> None:
    if not cls.supports(problem.kind):
        raise UPLabUnsupportedError(f"Engine '{spec}' does not support the problem")


class Run:
    """The state of the solving process of one run directory."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.run: RunSpec = json.loads(
            (run_dir / "run.json").read_text(encoding="utf-8")
        )
        (run_dir / "plans").mkdir(exist_ok=True)
        # Open for the life of the process, flushed after every line.
        self._events: IO[str] = open(run_dir / "events.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._plans: IO[str] = open(run_dir / "plans.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._seen: set[Any] = set()
        self._compiled: list[CompilerResult] = []
        self.count = 0
        self.out: SolveOutput = empty_solve_output()

    def event(self, name: str, **data: Any) -> None:
        """Appends an event to `events.jsonl`."""
        record = {"t": round(_clock()[0], 6), "event": name, **data}
        self._events.write(json.dumps(record) + "\n")
        self._events.flush()

    def checkpoint(self) -> None:
        """Writes `solve.json` atomically; `status` is `None` until the end."""
        write_json(self.dir / "solve.json", self.out)

    def add_plan(self, plan: Plan | None) -> None:
        """Maps a plan back to the original problem and records it, unless seen."""
        if plan is None:
            return
        wall, cpu = _clock()
        plan = self._map_back(plan)
        key = canonical_plan(plan)
        if key in self._seen:
            return
        self._seen.add(key)
        self.count += 1
        actions = plan_actions(plan)
        record = {
            "index": self.count,
            "file": f"plans/{self.count:05d}.plan",
            "wall_time": round(wall, 6),
            "cpu_time": round(cpu, 6),
            "claimed_cost": None,
            "length": None if actions is None else len(actions),
            "kind": plan.kind.name,
        }
        write_plan(plan, self.dir / record["file"])
        self._plans.write(json.dumps(record) + "\n")
        self._plans.flush()
        self.event("plan", index=self.count)

    def _map_back(self, plan: Plan) -> Plan:
        """The plan of the original problem, through every compilation."""
        for result in reversed(self._compiled):
            if result.plan_back_conversion is not None:
                plan = result.plan_back_conversion(plan)
            elif result.map_back_action_instance is not None:
                plan = plan.replace_action_instances(result.map_back_action_instance)
            else:
                raise UPLabWorkerError("A compiler gave no way to map plans back")
        return plan

    def _timeout(self) -> float | None:
        limit = (self.run.get("limits") or {}).get("time")
        return None if limit is None else max(limit - _clock()[0], 0.001)

    def _compile(self, step: Step, problem: AbstractProblem) -> AbstractProblem:
        start = _clock()
        cls = engine_class(step["engine"])
        if not issubclass(cls, CompilerMixin):
            raise UPLabWorkerError(f"Engine '{step['engine']}' is not a compiler")
        _check_support(cls, step["engine"], problem)
        kind_name = step.get("compilation_kind")
        kind = None if kind_name is None else CompilationKind[kind_name]
        if kind is not None and not cls.supports_compilation(kind):
            raise UPLabUnsupportedError(
                f"Engine '{step['engine']}' does not support {kind_name}"
            )
        with cls(**(step.get("params") or {})) as compiler:
            result = compiler.compile(problem, kind)
        if result.problem is None:
            raise UPLabWorkerError(f"Engine '{step['engine']}' returned no problem")
        self._compiled.append(result)
        name = step["engine"]  # the configured name, not `Engine.name`
        phase = {
            "engine": name,
            **_since(start),
            "output": problem_size(result.problem),
        }
        self.out["phases"]["compile"].append(phase)
        self.out["engine"]["name"] = name
        self.event("compile_end", engine=name)
        self.checkpoint()
        return result.problem

    def _report(self, result: Any) -> Status:
        self.out["engine"]["metrics"] = dict(result.metrics or {})
        self.out["engine"]["log_messages"] = [
            {"level": m.level.name, "message": m.message}
            for m in result.log_messages or []
        ]
        return result.status

    def _anytime(self, engine: Any, problem: AbstractProblem) -> Status:
        k = self.run["request"].get("k")
        status = Status.UNSOLVABLE_INCOMPLETELY
        for result in engine.get_solutions(problem, timeout=self._timeout()):
            self.add_plan(result.plan)
            status = self._report(result)
            if k is not None and self.count >= k:
                break
        return status

    def _solve(self, engine: Any, problem: AbstractProblem) -> Status:
        """Asks the engine for plans in the requested mode."""
        request = self.run["request"]
        mode = request["mode"]
        if mode == "planset" and isinstance(engine, PlanSetPlannerMixin):
            return self._plan_set(engine, problem)
        if mode in ("anytime", "planset") and isinstance(engine, AnytimePlannerMixin):
            return self._anytime(engine, problem)
        if mode in ("oneshot", "planset") and isinstance(engine, OneshotPlannerMixin):
            result = engine.solve(problem, timeout=self._timeout())
            self.add_plan(result.plan)
            return self._report(result)
        raise UPLabWorkerError(
            f"Engine '{self.out['engine']['name']}' cannot be used in mode '{mode}'"
        )

    def _plan_set(
        self, engine: PlanSetPlannerMixin, problem: AbstractProblem
    ) -> Status:
        request = self.run["request"]
        result = engine.get_plan_set(
            problem,
            request.get("k"),
            quality_bound=request.get("quality_bound"),
            diversity=request.get("diversity"),
            timeout=self._timeout(),
            on_plan=self.add_plan,
        )
        for plan in result.plans:
            self.add_plan(plan)
        self.out["plans"]["claimed_complete"] = result.complete
        return self._report(result)

    def _set_status(self, status: Status) -> None:
        """Maps the engine's UP status, and the plans it gave, to the run status."""
        run_status = STATUS_OF_UP_STATUS.get(status)
        if run_status == "UNSOLVABLE" and self.count:
            run_status = None  # it found plans after all
        if run_status is None:
            run_status = "SOLVED" if self.count else "ERROR"
        self.out["status"] = run_status
        if run_status in ("ERROR", "UNSUPPORTED"):
            self.out["error"] = self._error(status)

    def _error(self, status: Status) -> str:
        """The engine's log messages, else what it reported."""
        if status not in STATUS_OF_UP_STATUS:
            return f"The engine reported {status.name} without a plan"
        messages = [m["message"] for m in self.out["engine"]["log_messages"]]
        return "\n".join(messages)[-4000:] or status.name

    def _plan(self, step: Step, problem: AbstractProblem) -> None:
        cls = engine_class(step["engine"])
        _check_support(cls, step["engine"], problem)
        start = _clock()
        self.event("solve_start")
        with cls(**(step.get("params") or {})) as engine:
            self.out["engine"]["name"] = step["engine"]
            self.checkpoint()
            status = self._solve(engine, problem)
        self.out["phases"]["solve"] = _since(start)
        self.out["up_status"] = status.name
        self.out["plans"]["claimed_optimal"] = status == Status.SOLVED_OPTIMALLY
        self.event("solve_end", up_status=status.name)
        self._set_status(status)

    def execute(self) -> None:
        """Parses the problem and runs the pipeline of the variant."""
        self.event("start")
        random.seed(self.run.get("seed"))
        environment = get_environment()
        environment.credits_stream = None
        # benchmark domains reuse names, e.g. for a predicate and an action
        environment.error_used_name = False
        start = _clock()
        problem = load_problem(self.run["task"])
        self.out["phases"]["parse"] = _since(start)
        kind = sorted(problem.kind.features)
        self.out["problem"] = {"kind": kind, **problem_size(problem)}
        self.event("parse_end")
        self.checkpoint()
        variant = self.run["variant"]
        steps = list(variant["pipeline"])
        planner = None if variant.get("compile_only") or not steps else steps.pop()
        for step in steps:
            problem = self._compile(step, problem)
        if planner is None:
            self.out["status"] = "COMPILED"
        else:
            self._plan(planner, problem)

    def main(self) -> None:
        """Runs :func:`execute`, turns exceptions into statuses, writes `solve.json`."""
        try:
            self.execute()
        except MemoryError:
            self.out["status"], self.out["error"] = "MEMOUT", "MemoryError"
        except Exception as error:
            traceback.print_exc()
            unsupported = isinstance(error, UPLabUnsupportedError)
            self.out["status"] = "UNSUPPORTED" if unsupported else "ERROR"
            self.out["error"] = f"{type(error).__name__}: {error}"
        if self.out["status"] in FAILED:
            self.event("error", status=self.out["status"], message=self.out["error"])
        self.checkpoint()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m up_lab_worker.solve <run-dir>")
    Run(Path(sys.argv[1])).main()
