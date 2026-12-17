"""The JSON-LD record of a validated run: one node per resource."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from up_lab.model import Result, RunSpec

Node = dict[str, Any]

# Record property <- key of an object of result.json.
RESOURCE_FIELDS = {
    "wallTime": "wall_time",
    "cpuTime": "cpu_time",
    "peakMemoryMb": "peak_memory_mb",
}
RESULT_FIELDS = {
    "upStatus": "up_status",
    "exitCode": "exit_code",
    "signal": "signal",
    "error": "error",
    "startedAt": "started_at",
    "endedAt": "ended_at",
}
PROBLEM_FIELDS = {
    "problemKind": "kind",
    "problemActions": "actions",
    "problemFluents": "fluents",
    "problemObjects": "objects",
}
PLAN_FIELDS = {
    "plansReturned": "count",
    "claimedOptimal": "claimed_optimal",
    "claimedComplete": "claimed_complete",
}
SUMMARY_FIELDS = {
    "plansValid": "valid",
    "plansInvalid": "invalid",
    "plansUnvalidated": "unvalidated",
    "plansDistinctValid": "distinct_valid",
    "bestCost": "best_cost",
}
MACHINE_FIELDS = {
    "hostname": "hostname",
    "cpuModel": "cpu_model",
    "cpuCount": "cpu_count",
    "machineMemoryMb": "memory_mb",
    "os": "os",
    "pythonVersion": "python",
    "upVersion": "unified_planning",
    "workerVersion": "up_lab_worker",
    "slurmJobId": "slurm_job_id",
    "slurmArrayJobId": "slurm_array_job_id",
    "slurmArrayTaskId": "slurm_array_task_id",
}
# Record property prefix <- phase of result.json.
PHASES = {
    "parse": "parse",
    "solve": "solve",
    "firstPlan": "first_plan",
    "lastPlan": "last_plan",
}
CLOCKS = {"WallTime": "wall", "CpuTime": "cpu"}


def iri(kind: str, *parts: Any) -> str:
    """
    :param kind: the kind of resource, e.g. ``run`` or ``task``.
    :param parts: the identifying parts; the first is the experiment name.
    :return: ``urn:uplab:<kind>:<part>:...`` with the parts percent-encoded.
    """
    return ":".join(["urn:uplab", kind] + [quote(str(p), safe="/") for p in parts])


def clean(value: Any) -> Any:
    """Drops unknown (``None``) values, which JSON-LD would ignore anyway."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [clean(v) for v in value if v is not None]
    return value


def _as_number(text: str) -> int | float | str:
    for number in (int, float):
        try:
            return number(text)
        except ValueError:
            continue
    return text


def metric_value(value: Any) -> int | float | bool | str:
    """
    :param value: a metric reported by an engine or a log parser.
    :return: a number when it reads as one, else a string (JSON for objects).
    """
    if isinstance(value, str):
        value = _as_number(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, int | float | bool | str):
        return value
    return json.dumps(value, sort_keys=True)


def outcome(status: str, summary: dict[str, Any]) -> str:
    """
    :param status: the ``status`` of ``result.json``.
    :param summary: the ``summary`` of ``validation.json``.
    :return: the status, or ``INVALID`` for a ``SOLVED`` run with no valid plan
        and at least one invalid plan.
    """
    if status == "SOLVED" and not summary["valid"] and summary["invalid"]:
        return "INVALID"
    return status


def _pick(fields: dict[str, str], source: dict[str, Any] | None) -> Node:
    source = source or {}
    return {prop: source.get(key) for prop, key in fields.items()}


def _json(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


@dataclass(frozen=True)
class RunFiles:
    """The files of a validated run."""

    run: RunSpec
    result: Result
    validation: dict[str, Any]
    found: dict[int, dict[str, Any]]
    """``plans.jsonl`` lines by plan index."""
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Outputs of the stages that succeeded, by stage name."""

    @classmethod
    def load(
        cls, run_dir: Path, stage_hashes: dict[str, str] | None = None
    ) -> "RunFiles":
        """
        :param run_dir: the run directory.
        :param stage_hashes: the configured stages and the hash of each; an
            output of another definition of a stage is left out.
        """
        plans_file = run_dir / "plans.jsonl"
        lines = plans_file.read_text().splitlines() if plans_file.exists() else []
        found = {e["index"]: e for e in map(json.loads, filter(str.strip, lines))}
        return cls(
            run=json.loads((run_dir / "run.json").read_text()),
            result=json.loads((run_dir / "result.json").read_text()),
            validation=json.loads((run_dir / "validation.json").read_text()),
            found=found,
            stages=_stage_outputs(run_dir, stage_hashes or {}),
        )

    @property
    def experiment(self) -> str:
        return self.run["experiment"]

    def ids(self) -> dict[str, str]:
        """
        :return: the IRIs of the run and of the resources it refers to.
        """
        exp, task, variant = self.experiment, self.run["task"], self.run["variant"]
        return {
            "experiment": iri("experiment", exp),
            "run": iri("run", exp, self.run["run_id"]),
            "task": iri("task", exp, task["id"]),
            "domain": iri("domain", exp, f"{task['source']}/{task['domain']}"),
            "source": iri("source", exp, task["source"]),
            "planner": iri("planner", exp, variant["planner"]),
            "variant": iri("variant", exp, variant["name"]),
            "request": iri("request", exp, self.run["request"]["name"]),
        }


def _phase_times(result: Result) -> Node:
    phases: dict[str, Any] = dict(result.get("phases") or {})
    times = {
        f"{prefix}{suffix}": time
        for prefix, phase in PHASES.items()
        for suffix, time in _clocks(phases.get(phase)).items()
    }
    steps = phases.get("compile") or []
    for suffix, clock in CLOCKS.items():
        times[f"compile{suffix}"] = _total(step.get(clock) for step in steps)
    return times


def _clocks(times: dict[str, Any] | None) -> dict[str, Any]:
    """A phase's wall and CPU times by property suffix."""
    return {suffix: (times or {}).get(clock) for suffix, clock in CLOCKS.items()}


def _total(values: Any) -> float | None:
    """The sum of the known values, ``None`` when none is known."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _metric_nodes(owner: list[Any], sources: dict[str, dict[str, Any]]) -> list[Node]:
    """One `Metric` per value; `owner` makes the IRIs unique."""
    return [
        {
            "@id": iri("metric", *owner, source, name),
            "@type": "Metric",
            "name": name,
            "metricSource": source,
            "value": metric_value(value),
        }
        for source, values in sources.items()
        for name, value in values.items()
        if value is not None
    ]


def _stage_outputs(run_dir: Path, hashes: dict[str, str]) -> dict[str, Any]:
    outputs = {}
    for name, wanted in hashes.items():
        path = run_dir / "stages" / name / "result.json"
        output = json.loads(path.read_text()) if path.exists() else None
        if output and output.get("hash") == wanted and output["status"] == "done":
            outputs[name] = output
    return outputs


def _stage_values(files: RunFiles, index: int | None = None) -> dict[str, Any]:
    """The values of each stage for the run, or for plan `index`."""
    if index is None:
        return {name: out.get("run") or {} for name, out in files.stages.items()}
    return {
        name: (out.get("plans") or {}).get(str(index)) or {}
        for name, out in files.stages.items()
    }


def _metrics(files: RunFiles) -> list[Node]:
    engine = files.result.get("engine") or {}
    sources = {
        "engine": engine.get("metrics") or {},
        "parsed": files.validation.get("parsed") or {},
        **_stage_values(files),
    }
    return _metric_nodes([files.experiment, files.run["run_id"]], sources)


def run_node(files: RunFiles, ids: dict[str, str]) -> Node:
    """
    :return: the node of the run: its inputs, outcome, times and machine.
    """
    run, result = files.run, files.result
    request, limits, summary = (
        run["request"],
        run["limits"],
        files.validation["summary"],
    )
    engine: dict[str, Any] = dict(result.get("engine") or {})
    return {
        "@id": ids["run"],
        "@type": ["Run", "Activity"],
        "name": run["run_id"],
        "experiment": ids["experiment"],
        "task": ids["task"],
        "variant": ids["variant"],
        "request": ids["request"],
        "used": ids["task"],
        "wasAssociatedWith": ids["variant"],
        "seed": run["seed"],
        "k": request["k"],
        "qualityBound": request["quality_bound"],
        "timeLimit": limits["time"],
        "memoryLimitMb": limits["memory_mb"],
        "cores": limits["cores"],
        "referenceCost": run["task"].get("reference_cost"),
        "status": result["status"],
        "outcome": outcome(result["status"], summary),
        **_pick(RESULT_FIELDS, dict(result)),
        **_pick(RESOURCE_FIELDS, dict(result.get("resources") or {})),
        **_phase_times(result),
        **_pick(PROBLEM_FIELDS, result.get("problem")),
        **_pick(PLAN_FIELDS, dict(result.get("plans") or {})),
        "engineName": engine.get("name"),
        "validator": files.validation.get("validator"),
        **_pick(SUMMARY_FIELDS, summary),
        **_pick(MACHINE_FIELDS, result.get("machine")),
        "metric": _metrics(files),
    }


def resource_nodes(files: RunFiles, ids: dict[str, str]) -> list[Node]:
    """
    :return: the nodes of what the run refers to: experiment, task, domain,
        benchmark source, planner, variant and request.
    """
    task, variant, request = (
        files.run["task"],
        files.run["variant"],
        files.run["request"],
    )
    env = files.run.get("planner_env") or {}
    return [
        {"@id": ids["experiment"], "@type": "Experiment", "name": files.experiment},
        {
            "@id": ids["task"],
            "@type": "Task",
            "name": task["id"],
            "problem": task["problem"],
            "domain": ids["domain"],
            "format": task["format"],
            "domainFile": task.get("domain_file"),
            "problemFile": task.get("problem_file"),
            "factory": task.get("factory"),
            "referenceCost": task.get("reference_cost"),
            "tag": task.get("tags"),
            "attributes": _json(task.get("attributes") or None),
        },
        {
            "@id": ids["domain"],
            "@type": "Domain",
            "name": task["domain"],
            "source": ids["source"],
        },
        {
            "@id": ids["source"],
            "@type": "BenchmarkSource",
            "name": task["source"],
            "revision": task.get("source_rev"),
        },
        {
            "@id": ids["planner"],
            "@type": "Planner",
            "name": variant["planner"],
            "requirement": env.get("source"),
            "environmentHash": env.get("freeze_sha256"),
        },
        {
            "@id": ids["variant"],
            "@type": ["Variant", "SoftwareAgent"],
            "name": variant["name"],
            "planner": ids["planner"],
            "compileOnly": variant.get("compile_only"),
            "engine": [step["engine"] for step in variant["pipeline"]],
            "pipeline": _json(variant["pipeline"]),
        },
        {
            "@id": ids["request"],
            "@type": "Request",
            "name": request["name"],
            "mode": request["mode"],
            "k": request["k"],
            "qualityBound": request["quality_bound"],
            "diversity": _json(request["diversity"]),
        },
    ]


def plan_nodes(files: RunFiles, ids: dict[str, str]) -> list[Node]:
    """
    :return: one node per plan of the run, with what validation found.
    """
    exp, run_id = files.experiment, files.run["run_id"]
    nodes = []
    for plan in files.validation["plans"]:
        entry, duplicate_of = files.found.get(plan["index"], {}), plan["duplicate_of"]
        nodes.append(
            {
                "@id": iri("plan", exp, run_id, plan["index"]),
                "@type": ["Plan", "Entity"],
                "wasGeneratedBy": ids["run"],
                "index": plan["index"],
                "file": entry.get("file"),
                "kind": entry.get("kind"),
                "foundWallTime": entry.get("wall_time"),
                "foundCpuTime": entry.get("cpu_time"),
                "claimedCost": entry.get("claimed_cost"),
                "cost": plan["cost"],
                "length": plan["length"],
                "valid": plan["valid"],
                "duplicate": duplicate_of is not None,
                "duplicateOf": duplicate_of and iri("plan", exp, run_id, duplicate_of),
                "withinBound": plan["within_bound"],
                "metric": _metric_nodes(
                    [exp, run_id, plan["index"]],
                    _stage_values(files, plan["index"]),
                ),
            }
        )
    return nodes


def build_record(
    run_dir: Path, context: dict[str, Any], stage_hashes: dict[str, str] | None = None
) -> Node:
    """
    Merges the files of a validated run into one JSON-LD document.

    :param run_dir: the run directory.
    :param context: the JSON-LD context to inline.
    :param stage_hashes: the configured stages and their hashes.
    :return: the document, with one node per resource.
    """
    files = RunFiles.load(run_dir, stage_hashes)
    ids = files.ids()
    nodes = [
        run_node(files, ids),
        *resource_nodes(files, ids),
        *plan_nodes(files, ids),
    ]
    return {"@context": context, "@graph": clean(nodes)}
