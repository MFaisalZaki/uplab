"""The significance tests of the plan-set comparison, on made-up scores."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from up_lab_stats import planset_tests
from up_lab_stats.plansets import Labels, Versus

PAIR = Versus("b_coverage", "A", "B")
# domain, score of A, score of B; None: not solved
SCORES = [
    ("d", 4, 2),
    ("d", 3, 3),
    ("e", 5, 1),
    ("e", 2, 1),
    ("f", 1, 4),
    ("g", None, 3),
]


@pytest.fixture
def runs() -> pd.DataFrame:
    rows = []
    for i, (domain, *scores) in enumerate(SCORES):
        for variant, score, wall in zip("AB", scores, (1.0, 4.0), strict=True):
            run = {
                "k": 5,
                "request": "k5",
                "domain": domain,
                "task": f"t{i}",
                "seed": 0,
            }
            value = np.nan if score is None else float(score)
            run |= {"variant": variant, "solved": score is not None}
            run["wall_time"] = wall * (i + 1)
            rows.append({**run, "b_coverage": value})
    return pd.DataFrame(rows)


def test_scores_are_paired_on_the_common_instances(runs: pd.DataFrame) -> None:
    row = planset_tests.score_tests(runs, [PAIR]).iloc[0]
    assert row[["instances", "wins", "ties", "losses"]].tolist() == [5, 3, 1, 1]
    first, second = [4, 3, 5, 2, 1], [2, 3, 1, 1, 4]
    expected = stats.ttest_rel(first, second)
    assert row["t"] == pytest.approx(expected.statistic) and row["df"] == 4
    assert row["t_p"] == pytest.approx(expected.pvalue)
    assert row["mean"] == pytest.approx(0.8)
    assert row["mean_low"] < 0.8 < row["mean_high"]
    assert row["wilcoxon_p"] == pytest.approx(stats.wilcoxon([2, 4, 1, -3]).pvalue)
    # gains: d (1/2 + 0) / 2, e (4/5 + 1/2) / 2, f -3/4
    assert row["gain"] == pytest.approx((0.25 + 0.65 - 0.75) / 3)
    assert row[["domain_wins", "domain_ties", "domain_losses"]].tolist() == [2, 0, 1]
    assert row["gain_low"] <= row["gain"] <= row["gain_high"]


def test_times(runs: pd.DataFrame) -> None:
    pairs = [PAIR, PAIR._replace(score="b_maxsum")]  # the same two: once
    (row,) = planset_tests.time_tests(runs, pairs).to_dict("records")
    assert (row["instances"], row["wins"], row["losses"]) == (5, 5, 0)
    assert row["ratio"] == pytest.approx(0.25) == row["domain_ratio"]
    assert (row["median_first"], row["median_second"]) == (3, 12)
    assert row["score"] == "b_coverage"


def test_gains(runs: pd.DataFrame) -> None:
    table = planset_tests.gains(runs, [PAIR]).set_index("domain")
    assert table["instances"].to_dict() == {"d": 2, "e": 2, "f": 1}
    assert table["gain"].to_dict() == pytest.approx({"d": 0.25, "e": 0.65, "f": -0.75})


def test_solved(runs: pd.DataFrame) -> None:
    row = planset_tests.solved_tests(runs, [PAIR]).iloc[0]
    assert row[["both", "only_first", "only_second"]].tolist() == [5, 0, 1]
    assert row["mcnemar_p"] == 1.0


def test_no_test_without_differences() -> None:
    same = pd.Series([0.0, 0.0, 0.0])
    assert np.isnan(planset_tests.wilcoxon(same))
    assert np.isnan(planset_tests.t_test(same)["t_p"])


def test_written(runs: pd.DataFrame, tmp_path: Path) -> None:
    paths = planset_tests.write_tests(runs, tmp_path, Labels({"k5": "$k=5$"}), [PAIR])
    assert len(paths) == 7 and all(path.is_file() for path in paths)
    text = (tmp_path / "significance.tex").read_text()
    assert r"B-Coverage & $k=5$ & 3/1/1 & 0.80 &" in text
    solved = (tmp_path / "significance-solved.tex").read_text()
    assert r"A vs B & $k=5$ & 5 & 0 & 1 & $1.000$ &" in solved
    assert planset_tests._p(0.0004) == r"$\mathbf{<0.001}$"
