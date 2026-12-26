"""
Significance of the differences between two plan-set planners.

Everything is paired: both variants on the same instance. Scores are compared on
the instances both solved. Instances of a domain resemble each other, so every
difference is also tested between domains, on one number per domain: the mean
over its instances of the gain, ``(first - second) / max(first, second)``. The
p-values are two-sided; ``*_holm`` are adjusted over the rows of the table.
"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from up_lab_stats.plansets import (
    INSTANCE,
    SCORE_NAMES,
    Labels,
    Versus,
    by_request,
    holm,
    versus,
)

RESAMPLES, SEED = 10_000, 0
"""Of the bootstrap over domains."""


def _signs(differences: pd.Series, prefix: str = "") -> dict[str, int]:
    wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
    ties = len(differences) - wins - losses
    return {f"{prefix}wins": wins, f"{prefix}ties": ties, f"{prefix}losses": losses}


def wilcoxon(differences: pd.Series) -> float:
    """The p-value of the signed-rank test; zeros are dropped. NaN without any."""
    rest = differences[differences != 0]
    return float(stats.wilcoxon(rest).pvalue) if len(rest) else np.nan


def t_test(differences: pd.Series, prefix: str = "") -> dict[str, float]:
    """
    The paired t-test: statistic, degrees of freedom, p-value, the mean
    difference with its 95% confidence interval and Cohen's d of paired samples
    (mean over standard deviation). NaN when the differences do not vary.
    """
    names = ["t", "df", "t_p", "mean", "mean_low", "mean_high", "cohen_d"]
    values = [np.nan] * len(names)
    if len(differences) > 1 and float(differences.std()) > 0:
        test = stats.ttest_1samp(differences, 0.0)
        low, high = test.confidence_interval(0.95)
        mean, spread = differences.mean(), differences.std()
        values = [test.statistic, test.df, test.pvalue, mean, low, high, mean / spread]
    pairs = zip(names, values, strict=True)
    return {f"{prefix}{name}": float(value) for name, value in pairs}


def bootstrap(values: pd.Series) -> tuple[float, float]:
    """The 95% percentile interval of the mean."""
    if values.empty:
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.quantile(values.to_numpy()[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def _gains(points: pd.DataFrame) -> pd.Series:
    """The mean gain of every domain; 0 where both scores are."""
    highest = points[["first", "second"]].max(axis=1)
    gains = (points["first"] - points["second"]) / highest.where(highest > 0)
    means = gains.fillna(0.0).groupby(points["domain"]).mean()
    return cast(pd.Series, means).round(9)


def _score_row(points: pd.DataFrame) -> dict[str, Any]:
    # scores equal but for rounding are ties
    differences = (points["first"] - points["second"]).round(9)
    gains = _gains(points)
    low, high = bootstrap(gains)
    return {
        "instances": len(points),
        **_signs(differences),
        **t_test(differences),
        "wilcoxon_p": wilcoxon(differences),
        "domains": len(gains),
        **_signs(gains, "domain_"),
        "gain": gains.mean(),
        "gain_low": low,
        "gain_high": high,
        "domain_t_p": t_test(gains)["t_p"],
        "domain_wilcoxon_p": wilcoxon(gains),
    }


def _adjusted(rows: list[dict[str, Any]]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    for name in [name for name in table if str(name).endswith("_p")]:
        table[f"{name}_holm"] = holm(table[name])
    return table


def score_tests(runs: pd.DataFrame, pairs: list[Versus]) -> pd.DataFrame:
    """
    Per pair and request, on the instances both solved: wins, ties and losses of
    the first, the paired t-test and the Wilcoxon signed-rank test on the
    scores, and both between domains, with the mean gain and its interval.
    """
    rows = []
    for pair in pairs:
        table = versus(runs, pair, common=True)
        for request, _ in by_request(runs):
            points = table[table["request"] == request]
            lead = {**pair._asdict(), "request": request}
            rows.append({**lead, **_score_row(points)})
    return _adjusted(rows)


def solved_tests(runs: pd.DataFrame, pairs: list[Versus]) -> pd.DataFrame:
    """
    Per pair and request, on all instances: how many only one side solved, the
    exact McNemar test, and the Wilcoxon signed-rank test between domains on the
    difference of the fractions solved.
    """
    rows = []
    for pair in distinct(pairs):
        _, first, second = pair
        for request, part in by_request(runs):
            wide = part.set_index(["domain", *INSTANCE, "variant"])["solved"]
            solved = wide.unstack("variant")[[first, second]].fillna(False).astype(int)
            differences = solved[first] - solved[second]
            signs = _signs(differences)
            only = signs["wins"], signs["losses"]
            test = stats.binomtest(only[0], sum(only)) if sum(only) else None
            fractions = differences.groupby(level="domain").mean().round(9)
            rows.append(
                {
                    **pair._asdict(),
                    "request": request,
                    "instances": len(solved),
                    "both": int((solved.sum(axis=1) == 2).sum()),
                    "only_first": only[0],
                    "only_second": only[1],
                    "mcnemar_p": float(test.pvalue) if test else np.nan,
                    **_signs(fractions, "domain_"),
                    "domain_wilcoxon_p": wilcoxon(fractions),
                }
            )
    return _adjusted(rows)


def time_tests(runs: pd.DataFrame, pairs: list[Versus]) -> pd.DataFrame:
    """
    Per pair and request, on the instances both solved: on how many the first is
    faster, the medians of the wall times, and the ratio first / second, as the
    geometric mean with its 95% interval. The tests are on the logarithm of the
    ratio; between domains, on its mean per domain.
    """
    rows = []
    for pair in distinct(pairs):
        table = versus(runs, pair._replace(score="wall_time"), common=True)
        for request, _ in by_request(runs):
            points = table[table["request"] == request]
            logs = np.log(points["first"] / points["second"]).round(9)
            domains = cast(pd.Series, logs.groupby(points["domain"]).mean())
            test, faster = t_test(logs), _signs(-logs)
            mean, low, high = np.exp([logs.mean(), test["mean_low"], test["mean_high"]])
            rows.append(
                {
                    **pair._asdict(),
                    "request": request,
                    "instances": len(points),
                    **faster,
                    "median_first": points["first"].median(),
                    "median_second": points["second"].median(),
                    "ratio": mean,
                    "ratio_low": low,
                    "ratio_high": high,
                    "t_p": test["t_p"],
                    "wilcoxon_p": wilcoxon(logs),
                    "domains": len(domains),
                    **_signs(-domains, "domain_"),
                    "domain_ratio": np.exp(domains.mean()),
                    "domain_wilcoxon_p": wilcoxon(domains),
                }
            )
    return _adjusted(rows)


def distinct(pairs: list[Versus]) -> list[Versus]:
    """The pairs, each two variants once: for what does not depend on the score."""
    return list({pair[1:]: pair for pair in reversed(pairs)}.values())[::-1]


def _number(value: float) -> str:
    """With two decimals; a dash for NaN, and never -0.00."""
    return "--" if np.isnan(value) else f"{round(value, 2) + 0.0:,.2f}"


def _p(value: float) -> str:
    """A p-value in LaTeX, in bold below 0.05."""
    if np.isnan(value):
        return "--"
    text = "<0.001" if value < 0.001 else f"{value:.3f}"
    return rf"$\mathbf{{{text}}}$" if value < 0.05 else f"${text}$"


def _signs_text(row: dict[str, Any], prefix: str = "") -> str:
    return "/".join(str(row[prefix + name]) for name in ("wins", "ties", "losses"))


def _tabular(align: str, heads: list[str], groups: list[list[str]]) -> str:
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", *heads]
    for group in groups:
        lines += [r"\midrule", *group]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def score_latex(table: pd.DataFrame, labels: Labels) -> str:
    """:func:`score_tests` as a LaTeX tabular (needs booktabs), adjusted p-values."""
    heads = [
        r" & & \multicolumn{5}{c}{Instances} & \multicolumn{4}{c}{Domains} \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-11}",
        r"Score & Request & W/T/L & Mean diff. & $t$ & $p_t$ & $p_W$"
        r" & W/T/L & Gain [95\% CI] & $p_t$ & $p_W$ \\",
    ]
    groups = []
    for score, part in table.groupby("score", sort=False):
        lines = []
        for i, row in enumerate(part.to_dict("records")):
            gain, low, high = (100 * row[n] for n in ("gain", "gain_low", "gain_high"))
            cells = [
                "" if i else SCORE_NAMES[str(score)],
                labels[row["request"]],
                _signs_text(row),
                _number(row["mean"]),
                _number(row["t"]),
                _p(row["t_p_holm"]),
                _p(row["wilcoxon_p_holm"]),
                _signs_text(row, "domain_"),
                rf"{round(gain)}\% [{round(low)}, {round(high)}]",
                _p(row["domain_t_p_holm"]),
                _p(row["domain_wilcoxon_p_holm"]),
            ]
            lines.append(" & ".join(cells) + r" \\")
        groups.append(lines)
    return _tabular("llcrrrrcrrr", heads, groups)


def solved_latex(table: pd.DataFrame, labels: Labels) -> str:
    """:func:`solved_tests` as a LaTeX tabular (needs booktabs), adjusted p-values."""
    heads = [
        r"Planners & Request & Both & Only first & Only second & $p_{\mathrm{McNemar}}$"
        r" & Domains W/T/L & $p_W$ \\"
    ]
    groups = []
    for names, part in table.groupby(["score", "first", "second"], sort=False):
        sides = labels.sides(Versus(*cast(tuple[str, str, str], names)))
        lines = []
        for i, row in enumerate(part.to_dict("records")):
            cells = [
                "" if i else " vs ".join(sides),
                labels[row["request"]],
                *(str(row[name]) for name in ("both", "only_first", "only_second")),
                _p(row["mcnemar_p_holm"]),
                _signs_text(row, "domain_"),
                _p(row["domain_wilcoxon_p_holm"]),
            ]
            lines.append(" & ".join(cells) + r" \\")
        groups.append(lines)
    return _tabular("llrrrrcr", heads, groups)


def time_latex(table: pd.DataFrame, labels: Labels) -> str:
    """:func:`time_tests` as a LaTeX tabular (needs booktabs), adjusted p-values."""
    heads = [
        r" & & \multicolumn{2}{c}{Median (s)} & & & & \multicolumn{2}{c}{Domains} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){8-9}",
        r"Planners & Request & First & Second & Ratio [95\% CI] & $p_t$ & $p_W$"
        r" & W/T/L & $p_W$ \\",
    ]
    groups = []
    for names, part in table.groupby(["score", "first", "second"], sort=False):
        sides = labels.sides(Versus(*cast(tuple[str, str, str], names)))
        lines = []
        for i, row in enumerate(part.to_dict("records")):
            cells = [
                "" if i else " vs ".join(sides),
                labels[row["request"]],
                *(f"{row[name]:.1f}" for name in ("median_first", "median_second")),
                "{ratio:.2f} [{ratio_low:.2f}, {ratio_high:.2f}]".format(**row),
                _p(row["t_p_holm"]),
                _p(row["wilcoxon_p_holm"]),
                _signs_text(row, "domain_"),
                _p(row["domain_wilcoxon_p_holm"]),
            ]
            lines.append(" & ".join(cells) + r" \\")
        groups.append(lines)
    return _tabular("llrrrrrcr", heads, groups)


def gains(runs: pd.DataFrame, pairs: list[Versus]) -> pd.DataFrame:
    """The mean gain of every domain, per pair and request, and over how many
    instances: those both solved."""
    tables = []
    for pair in pairs:
        table = versus(runs, pair, common=True)
        for request, _ in by_request(runs):
            points = table[table["request"] == request]
            sizes = points.groupby("domain").size()
            own = pd.DataFrame({"instances": sizes, "gain": _gains(points)})
            lead = {**pair._asdict(), "request": request}
            tables.append(own.reset_index().assign(**lead)[[*lead, *own.reset_index()]])
    return pd.concat(tables, ignore_index=True)


def write_tests(
    runs: pd.DataFrame, out: Path, labels: Labels, pairs: list[Versus]
) -> list[Path]:
    """Writes the tables of the tests to `out`, as CSV and LaTeX, and the gains."""
    scores, solved = score_tests(runs, pairs), solved_tests(runs, pairs)
    times = time_tests(runs, pairs)
    texts = {
        "significance": (scores, score_latex(scores, labels)),
        "significance-solved": (solved, solved_latex(solved, labels)),
        "runtime": (times, time_latex(times, labels)),
    }
    paths = [out / "gains.csv"]
    gains(runs, pairs).to_csv(paths[0], index=False, float_format="%.6g")
    for name, (table, text) in texts.items():
        paths += [out / f"{name}.csv", out / f"{name}.tex"]
        table.to_csv(paths[-2], index=False, float_format="%.6g")
        paths[-1].write_text(text)
    return paths
