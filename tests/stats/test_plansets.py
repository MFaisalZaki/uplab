"""The plan-set comparison, on hand-made run files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from up_lab.config import UPLabError
from up_lab_stats import planset_errors, plansets

LIMIT = 100

# task: {variant: (status, distinct valid plans, B-MaxSum, wall time)}; k = 2
RUNS = {
    "d/p1": {"A": ("SOLVED", 2, 0.5, 1), "B": ("SOLVED", 2, 0.25, 2)},
    "d/p2": {"A": ("SOLVED", 2, 0.5, 9), "B": ("SOLVED", 2, 0.5, 3)},
    "d/p3": {"A": ("TIMEOUT", 1, 0.0, 100), "B": ("SOLVED", 2, 0.5, 150)},  # B late
    "e/q1": {"A": ("SOLVED", 2, 1.0, 1), "B": ("ERROR", 0, None, 1)},
    "e/q2": {"A": ("TIMEOUT", 2, 1.0, 101), "B": ("SOLVED", 1, 0.0, 1)},
}


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def exp_dir(tmp_path: Path) -> Path:
    index = []
    for task, variants in RUNS.items():
        for variant, (status, plans, maxsum, wall) in variants.items():
            run_id = f"{task.replace('/', '-')}-{variant}"
            line = {"run_id": run_id, "task": task, "variant": variant}
            index.append({**line, "request": "k2", "seed": 0})
            run_dir = tmp_path / "runs" / run_id
            run = {"task": {"domain": task[0]}, "request": {"k": 2}}
            dump(run_dir / "run.json", {**run, "limits": {"time": LIMIT}})
            used = {"cpu_time": wall, "wall_time": wall}
            dump(run_dir / "result.json", {"status": status, "resources": used})
            summary = {"distinct_valid": plans, "invalid": 0}
            dump(run_dir / "validation.json", {"summary": summary})
            scores = {} if maxsum is None else {"b_coverage": 1, "b_maxsum": maxsum}
            path = run_dir / "stages" / "behaviour-spaces" / "result.json"
            dump(path, {"run": scores})
    lines = "".join(json.dumps(line) + "\n" for line in index)
    (tmp_path / "runs" / "index.jsonl").write_text(lines)
    return tmp_path


def test_coverage(exp_dir: Path) -> None:
    table = plansets.coverage(plansets.load(exp_dir)).set_index("variant")
    assert table["instances"].to_dict() == {"A": 5, "B": 5}
    # a timeout with k plans counts, a run far past the limit does not
    assert table["solved"].to_dict() == {"A": 4, "B": 2}
    assert table["late"].to_dict() == {"A": 0, "B": 1}
    assert table.loc["A", "domain_mean"] == pytest.approx((2 / 3 + 1) / 2)
    # without e/q1, which B refused
    assert table["accepted_instances"].to_dict() == {"A": 4, "B": 4}
    assert table["accepted_solved"].to_dict() == {"A": 3, "B": 2}
    assert table["ERROR"].to_dict() == {"A": 0, "B": 1}


def test_survival(exp_dir: Path) -> None:
    table = plansets.survival(plansets.load(exp_dir)).droplevel("seed")
    # all instances, also d/p3, which nobody solved; e/q2's CPU time is past the
    # limit, within the grace
    assert table.index.tolist() == ["d/p1", "d/p2", "d/p3", "e/q1", "e/q2"]
    assert table["A"].tolist() == [1, 9, 100, 1, 100]
    assert table["B"].tolist() == [2, 3, 100, 100, 100]


def test_survival_axis_ends_at_the_instances() -> None:
    figures = pytest.importorskip("up_lab_stats.planset_figures")
    assert figures._ticks_to(1076)[0] == 0 and figures._ticks_to(1076)[-1] == 1076
    assert figures._ticks_to(5)[-1] == 5


def test_results(exp_dir: Path) -> None:
    table = plansets.results(plansets.load(exp_dir))
    rows = table.set_index("variant").drop(columns="request")
    assert rows.to_numpy().tolist() == [[4, 0, 0, 1, 0], [2, 1, 1, 1, 0]]
    text = plansets.latex(table, plansets.Labels({"A": "$A_1$"}))
    assert r"k2 & $A_1$ & \textbf{4} & 0 & 0 & 1 & 0 \\" in text
    assert r" & B & 2 & 1 & 1 & 1 & 0 \\" in text


def test_labels(exp_dir: Path, tmp_path: Path) -> None:
    runs, path = plansets.load(exp_dir), tmp_path / "labels.yaml"
    path.write_text(r"A: $M_{\texttt{a-b}}$")
    labels = plansets.read_labels(path, runs)
    assert labels["A"] == r"$M_{\texttt{a-b}}$" and labels["x_1"] == r"x\_1"
    assert plansets.read_labels(None, runs)["A"] == "A"
    for wrong in ("C: c", "[A]"):
        path.write_text(wrong)
        with pytest.raises(UPLabError):
            plansets.read_labels(path, runs)


def test_totals(exp_dir: Path) -> None:
    pair = plansets.Versus("b_maxsum", "A", "B")
    table = plansets.totals(plansets.load(exp_dir), [pair])
    row = table.iloc[0]  # d/p1 and d/p2, which both solved
    assert row[["instances", "total_first", "total_second"]].tolist() == [2, 1, 0.75]
    assert row["winner"] == "A"
    text = plansets.totals_latex(table, plansets.Labels({}))
    assert r"Request & Instances & A & B \\" in text
    assert r"k2 & 2 & \textbf{1} & 0.75 \\" in text


def test_grace(exp_dir: Path) -> None:
    runs = plansets.load(exp_dir, grace=50)
    assert not runs["late"].any() and runs["solved"].sum() == 7


def test_domain_coverage(exp_dir: Path) -> None:
    table = plansets.domain_coverage(plansets.load(exp_dir))
    rows = table[["domain", "instances", "A", "B"]].to_numpy().tolist()
    assert rows == [["d", 3, 2, 2], ["e", 2, 2, 0]]


def test_diversity_is_over_the_commonly_solved(exp_dir: Path) -> None:
    table = plansets.diversity(plansets.load(exp_dir)).set_index("variant")
    assert table["instances"].to_dict() == {"A": 2, "B": 2}
    assert table["b_maxsum"].to_dict() == {"A": 0.5, "B": 0.375}
    assert table["mean_distance"].to_dict() == {"A": 0.5, "B": 0.375}  # one pair


def test_a_variant_without_a_run_did_not_solve(exp_dir: Path) -> None:
    runs = plansets.load(exp_dir)
    runs = runs[(runs["task"] != "d/p1") | (runs["variant"] != "B")]
    assert set(plansets.common(runs)["task"]) == {"d/p2"}


def test_pairwise(exp_dir: Path) -> None:
    table = plansets.pairwise(plansets.load(exp_dir)).set_index("measure")
    columns = ["instances", "wins_first", "wins_second", "ties"]
    assert table.loc["solved", columns].tolist() == [5, 2, 0, 3]
    assert table.loc["solved", "p_value"] == 0.5
    assert table.loc["b_maxsum", columns].tolist() == [2, 1, 0, 1]
    assert table.loc["cpu_time", columns].tolist() == [2, 1, 1, 0]  # lower wins
    assert pd.isna(table.loc["b_coverage", "p_value"])  # all ties: no test


def test_holm() -> None:
    adjusted = plansets.holm(pd.Series([0.04, 0.01, float("nan"), 0.03]))
    assert adjusted.iloc[[0, 1, 3]].tolist() == pytest.approx([0.06, 0.03, 0.06])
    assert pd.isna(adjusted.iloc[2])


def test_command(exp_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("up_lab_stats.planset_figures")
    path = tmp_path / "labels.yaml"
    path.write_text(r"A: $M_{\texttt{a-b}}^{\texttt{c}}$")
    plansets.main(
        [
            str(exp_dir),
            "--out",
            str(tmp_path / "out"),
            "--labels",
            str(path),
            "--versus",
            "b_maxsum",
            "A",
            "B",
        ]
    )
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert {f"{name}.csv" for name in plansets.TABLES} <= names
    assert {
        "solved.pdf",
        "survival-row.pdf",
        "diversity.pdf",
        "versus-b_maxsum-row.pdf",
        "versus-common-b_maxsum-grid.pdf",
        "violin-b_maxsum-column.pdf",
        "runtime-b_maxsum-row.pdf",
        "outcomes-grid.pdf",
        "errors.pdf",
        "gain-b_maxsum.pdf",
        "survival-wall-grid.pdf",
        "domain-wins-common.tex",
    } <= names


def test_no_figure_without_common_instances(exp_dir: Path, tmp_path: Path) -> None:
    figures = pytest.importorskip("up_lab_stats.planset_figures")
    runs = plansets.load(exp_dir)
    runs.loc[runs["variant"] == "B", "solved"] = False
    (tmp_path / "out").mkdir()
    names = {
        path.stem
        for path in figures.draw(runs, tmp_path / "out", plansets.Labels({}), {})
    }
    layouts = ("grid", "row", "column")
    kinds = ("survival", "survival-wall", "outcomes")
    several = {f"{kind}-{layout}" for kind in kinds for layout in layouts}
    assert names == {"solved", "errors", *several}  # not diversity


def test_not_an_experiment(tmp_path: Path) -> None:
    with pytest.raises(UPLabError, match="not an experiment directory"):
        plansets.load(tmp_path)
    with pytest.raises(SystemExit):
        plansets.main([str(tmp_path)])


def test_mathtext() -> None:
    figures = pytest.importorskip("up_lab_stats.planset_figures")
    label = r"$M_{\texttt{a-b}}^{\texttt{c}} - 1$"
    assert figures.mathtext(label) == "$M_{\\mathtt{a\u2010b}}^{\\mathtt{c}} - 1$"


def test_versus(exp_dir: Path) -> None:
    runs, pair = plansets.load(exp_dir), plansets.Versus("b_maxsum", "A", "B")
    table = plansets.versus(runs, pair).set_index("task")
    # nobody solved d/p3; B did not solve e/q1 and e/q2, and gets 0
    assert table["first"].to_dict() == {"d/p1": 0.5, "d/p2": 0.5, "e/q1": 1, "e/q2": 1}
    assert table["second"].to_dict() == {
        "d/p1": 0.25,
        "d/p2": 0.5,
        "e/q1": 0,
        "e/q2": 0,
    }
    assert table["winner"].tolist() == ["first", "tie", "first", "first"]
    wins = plansets.domain_wins(runs, [pair])
    columns = ["domain", "instances", "total_first", "total_second", "wins_first"]
    assert wins[[*columns, "wins_second", "winner"]].to_numpy().tolist() == [
        ["d", 2, 1.0, 0.75, 1, 0, "A"],
        ["e", 2, 2.0, 0.0, 2, 0, "A"],
    ]
    common = plansets.versus(runs, pair, common=True)
    assert common["task"].tolist() == ["d/p1", "d/p2"]
    text = plansets.domain_wins_latex(wins, plansets.Labels({}))
    assert r"d & \textbf{1}--0 \\" in text


def test_versus_names(exp_dir: Path) -> None:
    runs = plansets.load(exp_dir)
    for pair in (("nope", "A", "B"), ("b_maxsum", "A", "C")):
        with pytest.raises(UPLabError):
            plansets.check_versus([plansets.Versus(*pair)], runs)


def test_symbols_are_moved_apart() -> None:
    drawing = pytest.importorskip("up_lab_stats.planset_versus")
    assert len(set(drawing.SYMBOLS)) == len(drawing.SYMBOLS)
    # on the diagonal, above it, and in the band of 0 below it
    homes = np.array([[50.0, 50.0]] * 5 + [[60.0, 66.0]] * 5 + [[50.0, -15.0]] * 5)
    zeros = homes < 0
    places = drawing.spread(homes, zeros, band=30, end=100)
    gaps = places[:, None] - places[None]
    distance = np.hypot(gaps[..., 0], gaps[..., 1]) + 100 * np.eye(len(homes))
    assert distance.min() >= 0.98 * drawing.PITCH
    assert (places[5:10, 1] > places[5:10, 0]).all()
    assert ((places[10:, 1] < 0) & (places[10:, 1] > -30)).all()


def test_scale() -> None:
    drawing = pytest.importorskip("up_lab_stats.planset_versus")
    assert drawing.Scale(10)([0, 5, 10]).tolist() == [-drawing.BAND / 2, 0.5, 1]
    places = drawing.Scale(1000)([0, 0.5, 1, 10, 1000])
    assert (np.diff(places) > 0).all() and places[-1] == 1


def test_violin_axis() -> None:
    drawing = pytest.importorskip("up_lab_stats.planset_violin")
    place, values, _ = drawing._axis(5)
    assert values == [0, 1, 2, 3, 4, 5] and list(place([0, 5])) == [0, 5]
    place, values, texts = drawing._axis(2000)
    assert values == [0, 1, 10, 100, 1000] and texts[-1] == "$10^{3}$"
    assert list(place([0, 9, 99])) == [0, 1, 2]


def test_memory_out_of_a_part_of_the_planner(exp_dir: Path) -> None:
    runs = plansets.load(exp_dir)
    runs[["memory", "memory_limit"]] = [[50.0, 100.0]] * len(runs)
    runs.loc[runs["run_id"] == "e-q2-B", "memory"] = 100.0  # ended with 1 of 2 plans
    rows = plansets.results(runs).set_index("variant").loc["B"]
    assert rows[["Fewer", "MO"]].tolist() == [0, 1]


def test_config(exp_dir: Path, tmp_path: Path) -> None:
    runs, path = plansets.load(exp_dir), tmp_path / "config.yaml"
    assert plansets.read_config(None, runs) == ({}, {})
    path.write_text("comparisons: {x: [[b_maxsum, A, B]]}\nerrors: {boom: b.om}")
    config = plansets.read_config(path, runs)
    assert config.comparisons == {"x": [("b_maxsum", "A", "B")]}
    assert config.errors == {"boom": "b.om"}
    for wrong in (
        "[a]",
        "other: 1",
        "comparisons: {x: [[b_maxsum, A, C]]}",
        "comparisons: {x: [[b_maxsum, A]]}",
        "comparisons: {../x: [[b_maxsum, A, B]]}",
    ):
        path.write_text(wrong)
        with pytest.raises(UPLabError):
            plansets.read_config(path, runs)
    path.write_text("comparisons: {x: [[b_maxsum, A, B]]}")
    out = tmp_path / "out"
    argv = [str(exp_dir), "--out", str(out), "--config", str(path), "--no-figures"]
    plansets.main(argv)
    assert (out / "x" / "runtime.tex").is_file() and (out / "errors.tex").is_file()
    assert not (out / "totals.csv").exists()


def test_label_of_a_variant_on_a_score() -> None:
    labels = plansets.Labels({"b_maxsum:A": "naive", "A": "all", "B": "b"})
    assert labels.sides(plansets.Versus("b_maxsum", "A", "B")) == ("naive", "b")
    assert labels.sides(plansets.Versus("b_coverage", "A", "B")) == ("all", "b")


def test_errors(exp_dir: Path) -> None:
    runs = plansets.load(exp_dir)
    runs["error"] = "Traceback\nKeyError: 'x_1'\n"
    failed = planset_errors.errors(runs, {})
    assert failed[["variant", "kind", "domain"]].to_numpy().tolist() == [
        ["B", "KeyError: 'x_1'", "e"]
    ]
    assert planset_errors.errors(runs, {"key": "Key"})["kind"].tolist() == ["key"]
    text = planset_errors.errors_latex(failed, runs, plansets.Labels({}))
    assert r"KeyError: 'x\_1' & e & 0 & 1 \\" in text
