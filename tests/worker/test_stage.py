"""The stage API: placeholders, and the inputs of the Behaviour Spaces stage."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from unified_planning.shortcuts import (
    BoolType,
    Fluent,
    Object,
    Problem,
    RealType,
    UserType,
)

from up_lab_worker.placeholders import run_values, substitute
from up_lab_worker.problems import soften_goals
from up_lab_worker.stage import StageRun, group_id
from up_lab_worker.stage.behaviour_spaces import dimensions, objects_of_kinds

RUN: Any = {
    "run_id": "r1",
    "seed": 7,
    "task": {
        "id": "b/d/p1",
        "reference_cost": None,
        "domain_file": "",
        "attributes": {"resources": {"kinds": ["truck"]}},
    },
    "request": {"name": "k5", "k": 5, "quality_bound": 1.5},
    "variant": {"name": "v"},
}
VALUES = run_values(RUN["task"], RUN["variant"], RUN["request"], RUN["seed"])


def test_substitute_keeps_types_and_marks_missing_values() -> None:
    options = {
        "k": "${request.k}",
        "bound": ["${request.quality_bound}", 2],
        "resources": "${task.resources}",
        "cost": "${task.reference_cost}",
        "nothing": "${task.nothing}",
        "label": "seed ${seed} of ${variant.name}",
        "plain": "${not a placeholder",
    }
    assert substitute(options, VALUES) == {
        "k": 5,
        "bound": [1.5, 2],
        "resources": {"kinds": ["truck"]},
        "cost": None,
        "nothing": None,
        "label": "seed 7 of v",
        "plain": "${not a placeholder",
    }


def test_group_ids_are_stable_and_distinct() -> None:
    assert group_id("b/d/p1", "k5", 0) == group_id("b/d/p1", "k5", 0)
    assert group_id("b/d/p1", "k5", 0) != group_id("b/d/p1", "k5", 1)
    assert group_id("b/d/p1", "k5", 0).startswith("g")


def _problem() -> Problem:
    truck, place = UserType("truck"), UserType("place")
    problem = Problem("p")
    depot = Fluent("depot", BoolType(), p=place)
    problem.add_fluent(depot, default_initial_value=False)
    problem.add_objects([Object("t2", truck), Object("t1", truck), Object("a", place)])
    problem.add_objects([Object("b", place)])
    problem.set_initial_value(depot(problem.object("b")), True)
    return problem


def _run(options: dict[str, Any], tmp_path: Path) -> StageRun:
    run = dict(RUN, task=dict(RUN["task"], domain_file=str(tmp_path / "domain.pddl")))
    return StageRun(
        "bs",
        substitute(
            options,
            run_values(run["task"], run["variant"], run["request"], run["seed"]),
        ),
        run,
        tmp_path,
        _problem(),
        [],
    )  # type: ignore[arg-type]


def test_objects_by_type_or_by_initial_unary_predicate() -> None:
    assert objects_of_kinds(_problem(), ["Truck"]) == ["t1", "t2"]
    assert objects_of_kinds(_problem(), ["depot"]) == ["b"]
    assert objects_of_kinds(_problem(), ["boat"]) == []


def test_dimensions_get_their_inputs_or_are_dropped(tmp_path: Path) -> None:
    (tmp_path / "functions.txt").write_text("(:function fuel 0 100 10)\n\n")
    options = {
        "dimensions": [
            "go",
            ["rc", {"resources": "${task.resources}", "min-count": 1}],
            ["ru", {"resources": ["a", "(:resource b 0 2 1)"]}],
            ["cbin", {"optimal-cost": "${task.reference_cost}", "q": 2.0}],
            ["rc", {"resources": {"kinds": ["boat"]}}],
            ["fn", {"functions": {"file": "functions.txt"}}],
            ["uv", {"utility-goals": {"depot(a)": 5}}],
        ]
    }
    used, dropped = dimensions(_run(options, tmp_path))
    keys = [key for key, _ in used]
    assert keys == ["go", "rc", "ru", "fn", "uv"]
    assert dropped == ["cbin", "rc"]  # no reference cost; no boats
    found = dict(used)
    assert found["go"] is None
    assert found["rc"] == {
        "resources": ["(:resource t1 0 1 1)", "(:resource t2 0 1 1)"],
        "min-count": 1,
    }
    assert found["ru"]["resources"] == ["(:resource a 0 1 1)", "(:resource b 0 2 1)"]
    assert found["fn"]["functions"] == ["(:function fuel 0 100 10)"]
    ((goal, value),) = found["uv"]["utility-goals"].items()
    assert str(goal) == "depot(a)" and value == 5


def test_functions_of_fluents_are_those_of_every_object(tmp_path: Path) -> None:
    run = _run({"dimensions": [["fn", {"functions": "${task.functions}"}]]}, tmp_path)
    assert dimensions(run) == ([], ["fn"])  # the task has no such attribute
    fuel = Fluent("fuel-left", RealType(), t=run.problem.user_type("truck"))
    run.problem.add_fluent(fuel, default_initial_value=9)
    run.problem.add_fluent("total", RealType(), default_initial_value=0)

    def declared(fluents: dict[str, list[int]]) -> Any:
        run.options["dimensions"] = [["fn", {"functions": {"fluents": fluents}}]]
        return dimensions(run)

    ((key, addinfo),), dropped = declared({"fuel-left": [0, 10, 2], "total": [0, 5, 1]})
    assert (key, dropped) == ("fn", [])
    assert sorted(addinfo["functions"]) == [
        "(:function fuel-left_t1 0 10 2)",
        "(:function fuel-left_t2 0 10 2)",
        "(:function total 0 5 1)",
    ]
    assert declared({"water": [0, 5, 1]}) == ([], ["fn"])


def test_uv_takes_the_utilities_of_the_task(tmp_path: Path) -> None:
    run = _run({"dimensions": ["uv"]}, tmp_path)
    assert dimensions(run) == ([], ["uv"])  # not an oversubscription task
    depot = run.problem.fluent("depot")
    for place in "ba":
        run.problem.add_goal(depot(run.problem.object(place)))
    soft = soften_goals(run.problem, {"first": 2, "step": 3})
    ((key, addinfo),), dropped = dimensions(replace(run, problem=soft))
    goals = {str(goal): value for goal, value in addinfo["utility-goals"].items()}
    assert (key, goals, dropped) == ("uv", {"depot(b)": 2, "depot(a)": 5}, [])
