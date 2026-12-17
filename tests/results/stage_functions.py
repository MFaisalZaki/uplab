"""Stage functions for the stage tests; imported by the stage runner."""

from typing import Any

from up_lab_worker.stage import PlanEntry, StageResult, StageRun, per_plan


def count_plans(run: StageRun) -> StageResult:
    """Run values: the number of valid plans times ``scale``; per plan: its length."""
    (run.output_dir() / "seen.txt").write_text(f"{len(run.plans)} plans\n")
    valid = [p for p in run.plans if p.valid]
    return StageResult(
        run={
            "valid": len(valid) * run.options["scale"],
            "missing": run.options["missing"],
            "label": run.options["label"],
        },
        plans={p.index: {"length": len(p.actions)} for p in run.plans},
    )


@per_plan
def first_action(run: StageRun, plan: PlanEntry) -> dict[str, Any]:
    return {"first": str(plan.actions[0]) if plan.actions else None}


def compare(runs: list[StageRun]) -> dict[str, StageResult]:
    """Per run of the group: the group's size and whether it has the most plans."""
    most = max(len(r.plans) for r in runs)
    counted = [r.previous("count") for r in runs]
    assert all(c and c["status"] == "done" for c in counted)
    return {
        r.run["run_id"]: StageResult(
            run={"members": len(runs), "most_plans": len(r.plans) == most}
        )
        for r in runs
    }


def broken(run: StageRun) -> StageResult:
    raise RuntimeError("this stage always fails")
