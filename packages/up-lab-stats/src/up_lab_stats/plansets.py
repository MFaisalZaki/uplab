"""
Comparison of plan-set planners (``uplab-plansets <exp-dir>``).

Reads the files of the runs, not the store: it needs neither ``uplab collect``
nor the place the experiment was made in, so it works on a copied experiment
directory. It writes CSV tables, and figures when matplotlib is installed.

An instance is a task with a seed; everything is per request. A variant
*solves* an instance when its run returned at least k distinct valid plans
within the time limit. Diversity is compared only between runs that solved the
same instance, since a smaller plan set has a lower B-Coverage and B-MaxSum
for being smaller.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from up_lab.config import UPLabError

INSTANCE = ["task", "seed"]
SCORES = ["b_coverage", "b_maxsum", "b_maxmin", "b_novelty"]
SCORE_NAMES = {
    "b_coverage": "B-Coverage",
    "b_maxsum": "B-MaxSum",
    "b_maxmin": "B-MaxMin",
    "b_novelty": "B-Novelty",
    "wall_time": "Wall time (s)",
}
MEASURES = [*SCORES, "cpu_time"]
"""What pairs of variants are compared on."""
REFUSED = ("ERROR", "UNSUPPORTED")
GRACE = 5.0
"""Seconds past the time limit a run may end: what stopping it takes."""


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def _row(exp_dir: Path, line: dict[str, Any], stage: str) -> dict[str, Any]:
    run_dir = exp_dir / "runs" / line["run_id"]
    run, result = _json(run_dir / "run.json"), _json(run_dir / "result.json")
    plans = _json(run_dir / "validation.json").get("summary", {})
    scores = _json(run_dir / "stages" / stage / "result.json").get("run", {})
    used = result.get("resources") or {}
    return {
        **line,
        "domain": run["task"]["domain"],
        "k": run["request"].get("k"),
        "time_limit": run["limits"]["time"],
        "status": result.get("status", "PENDING"),
        "cpu_time": used.get("cpu_time"),
        "wall_time": used.get("wall_time"),
        "memory": used.get("peak_memory_mb"),
        "memory_limit": run["limits"].get("memory_mb"),
        "error": result.get("error") or "",
        "plans": plans.get("distinct_valid", 0),
        "invalid": plans.get("invalid", 0),
        **{score: scores.get(score) for score in SCORES},
    }


def load(
    exp_dir: str | Path, stage: str = "behaviour-spaces", grace: float = GRACE
) -> pd.DataFrame:
    """
    :param exp_dir: The experiment directory.
    :param stage: The stage whose scores are read.
    :param grace: Seconds past the time limit a run may end and still count.
    :return: One row per run that asks for k plans, with ``solved``, ``late``
        (k plans, but past the limit) and ``mean_distance``.
    :raises UPLabError: If the directory has no such run.
    """
    exp_dir = Path(exp_dir)
    index = exp_dir / "runs" / "index.jsonl"
    if not index.is_file():
        raise UPLabError(f"{exp_dir} is not an experiment directory: no {index}")
    lines = [json.loads(text) for text in index.read_text().splitlines()]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda line: _row(exp_dir, line, stage), lines))
    runs = pd.DataFrame([row for row in rows if row["k"] is not None])
    if runs.empty:
        raise UPLabError(f"No run of {exp_dir} asks for k plans")
    numbers = ["cpu_time", "wall_time", "memory", "memory_limit", *SCORES]
    runs[numbers] = runs[numbers].apply(pd.to_numeric)
    enough = runs["plans"] >= runs["k"]
    late = runs["wall_time"] > runs["time_limit"] + grace
    runs["solved"], runs["late"] = enough & ~late, enough & late
    pairs = runs["plans"] * (runs["plans"] - 1) / 2
    runs["mean_distance"] = runs["b_maxsum"] / pairs.where(pairs > 0)
    return runs


def by_request(runs: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    """The requests with their runs, in the order of k."""
    names = runs[["k", "request"]].drop_duplicates().sort_values(["k", "request"])
    for name in names["request"]:
        yield str(name), cast(pd.DataFrame, runs[runs["request"] == name])


def _of_all(runs: pd.DataFrame, flag: pd.Series) -> pd.Series:
    """Whether `flag` holds for every run of the run's instance."""
    return flag.groupby([runs[key] for key in INSTANCE]).transform("all")


def common(runs: pd.DataFrame) -> pd.DataFrame:
    """The runs of one request on the instances every variant solved."""
    every = _of_all(runs, runs["solved"])
    sizes = runs.groupby(INSTANCE)["variant"].transform("nunique")
    chosen = every & (sizes == runs["variant"].nunique())
    return cast(pd.DataFrame, runs[chosen])


def coverage(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Per request and variant: the instances and those solved, also as the mean
    of the domains' fractions, and both numbers on the instances no variant
    refused (``ERROR`` or ``UNSUPPORTED``); then the runs per status.
    """
    rows = []
    for request, part in by_request(runs):
        accepted = _of_all(part, ~part["status"].isin(REFUSED))
        for variant, own in part.groupby("variant", sort=False):
            kept = own[accepted.loc[own.index]]
            rows.append(
                {
                    "request": request,
                    "variant": variant,
                    "instances": len(own),
                    "solved": int(own["solved"].sum()),
                    "domain_mean": own.groupby("domain")["solved"].mean().mean(),
                    "accepted_instances": len(kept),
                    "accepted_solved": int(kept["solved"].sum()),
                    "late": int(own["late"].sum()),
                    **own["status"].value_counts().to_dict(),
                }
            )
    table = pd.DataFrame(rows)
    statuses = [column for column in table if str(column).isupper()]
    table[statuses] = table[statuses].fillna(0).astype(int)
    return table


def domain_coverage(runs: pd.DataFrame) -> pd.DataFrame:
    """Per request and domain: the instances, and those each variant solved."""
    tables = []
    for request, part in by_request(runs):
        groups = part.groupby(["domain", "variant"], sort=False)["solved"].sum()
        table = groups.unstack("variant")
        sizes = part.drop_duplicates(INSTANCE).groupby("domain").size()
        table.insert(0, "instances", sizes)
        table.insert(0, "request", request)
        tables.append(table.sort_index().reset_index())
    return pd.concat(tables, ignore_index=True)


def diversity(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Per request and variant: the means over the commonly solved instances.
    ``mean_distance`` is B-MaxSum per pair of plans, which does not grow with k.
    """
    rows = []
    for request, part in by_request(runs):
        shared = common(part)
        for variant, own in shared.groupby("variant", sort=False):
            means = {name: own[name].mean() for name in [*MEASURES, "mean_distance"]}
            sizes = {"instances": len(own), "domains": own["domain"].nunique()}
            rows.append({"request": request, "variant": variant, **sizes, **means})
    return pd.DataFrame(rows)


def _paired(first: pd.Series, second: pd.Series, lower: bool) -> dict[str, Any]:
    """Wins of each side and the two-sided Wilcoxon signed-rank test."""
    pairs = pd.concat([first, second], axis=1, keys=["a", "b"]).dropna()
    # scores equal but for rounding are ties
    difference = (pairs["a"] - pairs["b"]).round(9)
    better, worse = int((difference > 0).sum()), int((difference < 0).sum())
    result: dict[str, Any] = {
        "instances": len(pairs),
        "mean_first": pairs["a"].mean(),
        "mean_second": pairs["b"].mean(),
        "wins_first": worse if lower else better,
        "wins_second": better if lower else worse,
        "ties": len(pairs) - better - worse,
        "p_value": np.nan,
    }
    if better + worse:
        result["p_value"] = float(stats.wilcoxon(difference).pvalue)
    return result


def _sign(first: pd.Series, second: pd.Series) -> dict[str, Any]:
    """The instances only one side solved, and the two-sided sign test."""
    only_a, only_b = int((first & ~second).sum()), int((second & ~first).sum())
    test = stats.binomtest(only_a, only_a + only_b) if only_a + only_b else None
    return {
        "instances": len(first),
        "mean_first": first.mean(),
        "mean_second": second.mean(),
        "wins_first": only_a,
        "wins_second": only_b,
        "ties": len(first) - only_a - only_b,
        "p_value": float(test.pvalue) if test else np.nan,
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values; NaN (no test) stays and is not counted."""
    ordered = p_values.dropna().sort_values()
    factors = np.arange(len(ordered), 0, -1)
    adjusted = (ordered * factors).cummax().clip(upper=1.0)
    return adjusted.reindex(p_values.index)


def pairwise(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Every pair of variants, per request: ``solved`` over all instances (sign
    test), and each of :data:`MEASURES` over the instances both solved
    (Wilcoxon signed-rank test). A win is a higher score or a lower CPU time.
    ``p_holm`` is adjusted over all the tests of the table.
    """
    rows = []
    for request, part in by_request(runs):
        wide = part.set_index([*INSTANCE, "variant"])[["solved", *MEASURES]]
        wide = wide.unstack("variant")
        solved = wide["solved"].fillna(False).astype(bool)
        for a, b in combinations(part["variant"].unique(), 2):
            pair = {"request": request, "first": a, "second": b}
            rows.append({**pair, "measure": "solved", **_sign(solved[a], solved[b])})
            both = solved[a] & solved[b]
            for name in MEASURES:
                values = wide[name][both]
                test = _paired(values[a], values[b], lower=name == "cpu_time")
                rows.append({**pair, "measure": name, **test})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm(table["p_value"])
    return table


def survival(runs: pd.DataFrame, measure: str = "cpu_time") -> pd.DataFrame:
    """
    :param runs: The runs of one request.
    :param measure: ``cpu_time`` or ``wall_time``.
    :return: The time of every variant on the instances any variant solved;
        the time limit where it did not solve one.
    """
    limit = runs["time_limit"].max()
    times = runs[measure].clip(upper=limit).where(runs["solved"])
    wide = runs.assign(time=times).set_index([*INSTANCE, "variant"])["time"]
    table = cast(pd.DataFrame, wide.unstack("variant"))
    return table.dropna(how="all").fillna(limit)


ENDS = {
    "SOLVED": "Fewer",
    "UNSOLVABLE": "Fewer",
    "ERROR": "Error",
    "UNSUPPORTED": "Error",
    "TIMEOUT": "TO",
    "MEMOUT": "MO",
}


def results(runs: pd.DataFrame) -> pd.DataFrame:
    """
    How every run ended, counted once, per request and variant: ``Solved``;
    ``Fewer``, it ended by itself with fewer than k plans; ``Error``, it failed
    or the planner does not support the task; ``TO`` and ``MO``, stopped at the
    time (late runs included) or memory limit. ``MO`` includes a planner that
    survived a part of it running out of memory and returned what it had.
    """
    ends = runs["status"].map(ENDS).fillna("Error")
    ends = ends.mask((ends == "Fewer") & (runs["memory"] >= runs["memory_limit"]), "MO")
    ends = ends.mask(runs["late"], "TO").mask(runs["solved"], "Solved")
    names = ["Solved", "Fewer", "Error", "TO", "MO"]
    rows = []
    for request, part in by_request(runs):
        for variant, own in part.groupby("variant", sort=False):
            counts = ends[own.index].value_counts().reindex(names, fill_value=0)
            rows.append({"request": request, "variant": variant, **counts})
    return pd.DataFrame(rows)


def escape(text: str) -> str:
    """Plain text as LaTeX."""
    return re.sub(r"([_&%#$])", r"\\\1", text)


class Labels(dict[str, str]):
    """What variants and requests are called in the figures and in LaTeX: their
    label, else their name through `plain`."""

    def __init__(
        self, labels: dict[str, str], plain: Callable[[str], str] = escape
    ) -> None:
        super().__init__(labels)
        self.plain = plain

    def __missing__(self, name: str) -> str:
        return self.plain(name)

    def sides(self, pair: "Versus") -> tuple[str, str]:
        """The labels of both variants; ``<score>:<variant>`` goes first, for a
        variant that is called something else when compared on that score."""
        names = [(f"{pair.score}:{name}", name) for name in pair[1:]]
        first, second = (self[own if own in self else name] for own, name in names)
        return first, second


def read_labels(path: Path | None, runs: pd.DataFrame) -> Labels:
    """
    :param path: A YAML file from names to LaTeX, or ``None``.
    :param runs: The runs, whose variants and requests may be named.
    :raises UPLabError: If the file is no such mapping, or names something else.
    """
    labels = yaml.safe_load(path.read_text()) if path else {}
    if not isinstance(labels, dict):
        raise UPLabError(f"{path} is not a mapping from names to labels")
    known = {*runs["variant"], *runs["request"], *runs["domain"]}
    known |= {f"{score}:{name}" for score in SCORES for name in runs["variant"]}
    unknown = set(labels) - known
    if unknown:
        raise UPLabError(
            f"{path}: no variant, request or domain {sorted(map(str, unknown))}"
        )
    return Labels({name: str(label) for name, label in labels.items()})


def _bold(text: str, best: bool) -> str:
    return rf"\textbf{{{text}}}" if best else text


def latex(table: pd.DataFrame, labels: Labels) -> str:
    """:func:`results` as a LaTeX tabular (needs booktabs), the best in bold."""
    names = list(table.columns[2:])
    lines = [rf"\begin{{tabular}}{{ll{'r' * len(names)}}}", r"\toprule"]
    lines.append(" & ".join(["Request", "Planner", *names]) + r" \\")
    for request, part in table.groupby("request", sort=False):
        lines.append(r"\midrule")
        best = part["Solved"].max()
        for i, row in enumerate(part.to_dict("records")):
            lead = ["" if i else labels[str(request)], labels[row["variant"]]]
            cells = [str(row[name]) for name in names]
            cells[0] = _bold(cells[0], row["Solved"] == best)
            lines.append(" & ".join([*lead, *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


class Versus(NamedTuple):
    """Two variants to compare on a score, instance by instance."""

    score: str
    first: str
    second: str


def check_versus(pairs: list[Versus], runs: pd.DataFrame) -> list[Versus]:
    """:raises UPLabError: If a pair names no score or no variant, or a score twice."""
    if len({pair.score for pair in pairs}) < len(pairs):
        raise UPLabError("Only one pair of variants can be compared on a score")
    for pair in pairs:
        if pair.score not in SCORES:
            raise UPLabError(f"No score {pair.score}: one of {', '.join(SCORES)}")
        missing = {pair.first, pair.second} - set(runs["variant"])
        if missing:
            raise UPLabError(f"No variant {', '.join(sorted(missing))}")
    return pairs


def _winner(difference: pd.Series) -> pd.Series:
    """Who has the higher score; equal but for rounding is a tie."""
    rounded = difference.round(9)
    names = np.select([rounded > 0, rounded < 0], ["first", "second"], "tie")
    return pd.Series(names, index=difference.index)


def versus(runs: pd.DataFrame, pair: Versus, common: bool = False) -> pd.DataFrame:
    """
    Both variants' score on every instance at least one of them solved, 0 for
    one that did not solve it; with `common`, on those both solved. ``winner``
    is that of the instance and ``domain_winner`` the one with the higher total
    over the domain's
    instances of the request: ``first``, ``second`` or ``tie``.
    """
    own = runs[runs["variant"].isin([pair.first, pair.second])]
    keys = ["k", "request", "domain", *INSTANCE]
    scores = own.assign(value=own[pair.score].where(own["solved"]))
    wide = scores.set_index([*keys, "variant"])["value"].unstack("variant")
    table = (
        wide[[pair.first, pair.second]]
        .dropna(how="any" if common else "all")
        .fillna(0.0)
    )
    table.columns = pd.Index(["first", "second"])
    table["winner"] = _winner(table["first"] - table["second"])
    by_domain = table.groupby(["request", "domain"])
    totals = by_domain[["first", "second"]].transform("sum")
    table["domain_winner"] = _winner(totals["first"] - totals["second"])
    return table.reset_index()


def domain_wins(
    runs: pd.DataFrame, pairs: list[Versus], common: bool = False
) -> pd.DataFrame:
    """
    Per pair, request and domain of :func:`versus`: the instances, the total
    score and the instances won of each side, and the winner by total score.
    """
    tables = []
    for pair in pairs:
        points = versus(runs, pair, common)
        table = points.groupby(["k", "request", "domain"]).agg(
            instances=("task", "size"),
            total_first=("first", "sum"),
            total_second=("second", "sum"),
            wins_first=("winner", lambda winner: (winner == "first").sum()),
            wins_second=("winner", lambda winner: (winner == "second").sum()),
            winner=("domain_winner", "first"),
        )
        table = table.reset_index().drop(columns="k")
        names = {"first": pair.first, "second": pair.second}
        table["winner"] = table["winner"].replace(names)
        for i, (name, value) in enumerate(pair._asdict().items()):
            table.insert(i, name, value)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def totals(runs: pd.DataFrame, pairs: list[Versus]) -> pd.DataFrame:
    """
    Per pair and request: the score of each side summed over the instances
    both solved, how many these are, and who has more.
    """
    rows = []
    for pair in pairs:
        points = versus(runs, pair, common=True)
        for request, _ in by_request(runs):
            own = points[points["request"] == request]
            sums = own[["first", "second"]].sum()
            winner = _winner(pd.Series([sums["first"] - sums["second"]]))[0]
            rows.append(
                {
                    **pair._asdict(),
                    "request": request,
                    "instances": len(own),
                    "total_first": sums["first"],
                    "total_second": sums["second"],
                    "winner": getattr(pair, winner, winner),
                }
            )
    return pd.DataFrame(rows)


def totals_latex(table: pd.DataFrame, labels: Labels) -> str:
    """
    :func:`totals` as a LaTeX tabular (needs booktabs): a row per request and,
    for every pair, the instances and both totals next to each other, the higher
    in bold.
    """
    pairs = table[[*Versus._fields]].drop_duplicates().to_dict("records")
    names = [SCORE_NAMES[pair["score"]] for pair in pairs]
    heads = [rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in names]
    rules = [rf"\cmidrule(lr){{{3 * i + 2}-{3 * i + 4}}}" for i in range(len(pairs))]
    sides = [
        text for pair in pairs for text in ("Instances", *labels.sides(Versus(**pair)))
    ]
    lines = [rf"\begin{{tabular}}{{l{'rrr' * len(pairs)}}}", r"\toprule"]
    lines += [" & ".join(["", *heads]) + r" \\", " ".join(rules)]
    lines += [" & ".join(["Request", *sides]) + r" \\", r"\midrule"]
    for request, part in table.groupby("request", sort=False):
        cells = [labels[str(request)]]
        for row in part.to_dict("records"):
            cells.append(f"{row['instances']:,}")
            for side in ("first", "second"):
                total = f"{row[f'total_{side}']:,.2f}".removesuffix(".00")
                cells.append(_bold(total, row["winner"] == row[side]))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _wins(row: dict[str, Any]) -> str:
    """The instances each side won, the winner by total score in bold."""
    first, second = str(row["wins_first"]), str(row["wins_second"])
    if row["winner"] == row["first"]:
        first = rf"\textbf{{{first}}}"
    elif row["winner"] == row["second"]:
        second = rf"\textbf{{{second}}}"
    return f"{first}--{second}"


def domain_wins_latex(table: pd.DataFrame, labels: Labels) -> str:
    """
    :func:`domain_wins` as a LaTeX tabular (needs booktabs): a row per domain, a
    column per pair and request with the instances each side won, the side with
    the higher total score in bold.
    """
    keys = [*Versus._fields, "request"]
    columns: list[tuple[str, ...]]
    columns = list(table[keys].drop_duplicates().itertuples(index=False, name=None))
    cells = table.assign(cell=[_wins(row) for row in table.to_dict("records")])
    wide = cells.set_index(["domain", *keys])["cell"].unstack(keys, fill_value="")
    widths = Counter(Versus(*column[:3]) for column in columns)
    heads = [
        rf"\multicolumn{{{n}}}{{c}}{{{' -- '.join(labels.sides(pair))}}}"
        for pair, n in widths.items()
    ]
    lines = [
        rf"\begin{{tabular}}{{l{'c' * len(columns)}}}",
        r"\toprule",
        " & ".join(["", *heads]) + r" \\",
        " & ".join(["Domain", *(labels[column[-1]] for column in columns)]) + r" \\",
        r"\midrule",
    ]
    for domain, row in wide[columns].sort_index().iterrows():
        lines.append(" & ".join([escape(str(domain)), *row]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


TABLES = {
    "results": results,
    "coverage": coverage,
    "domain-coverage": domain_coverage,
    "diversity": diversity,
    "pairwise": pairwise,
}


def write(runs: pd.DataFrame, out: Path, labels: Labels) -> list[Path]:
    """Writes the tables of :data:`TABLES` to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in TABLES.items():
        paths.append(out / f"{name}.csv")
        table(runs).to_csv(paths[-1], index=False, float_format="%.6g")
    paths.append(out / "results.tex")
    paths[-1].write_text(latex(results(runs), labels))
    return paths


def write_versus(
    runs: pd.DataFrame, out: Path, labels: Labels, pairs: list[Versus]
) -> list[Path]:
    """Writes the tables of `pairs` to `out`."""
    from up_lab_stats.planset_tests import write_tests

    out.mkdir(parents=True, exist_ok=True)
    sums = totals(runs, pairs)
    paths = [out / "totals.csv", out / "totals.tex"]
    sums.to_csv(paths[-2], index=False, float_format="%.10g")
    paths[-1].write_text(totals_latex(sums, labels))
    for name, common in (("domain-wins", False), ("domain-wins-common", True)):
        wins = domain_wins(runs, pairs, common)
        paths += [out / f"{name}.csv", out / f"{name}.tex"]
        wins.to_csv(paths[-2], index=False, float_format="%.6g")
        paths[-1].write_text(domain_wins_latex(wins, labels))
    return paths + write_tests(runs, out, labels, pairs)


class Config(NamedTuple):
    """What ``--config`` names."""

    comparisons: dict[str, list[Versus]]
    """Per directory of the output, the pairs compared there."""
    errors: dict[str, str]
    """What a kind of error is called, to the pattern of its message."""


def read_config(path: Path | None, runs: pd.DataFrame) -> Config:
    """
    :param path: A YAML file with ``comparisons`` and ``errors``, or ``None``.
    :raises UPLabError: If it has something else, or names no such variant.
    """
    data = yaml.safe_load(path.read_text()) if path else {}
    if not isinstance(data, dict) or set(data) - set(Config._fields):
        raise UPLabError(f"{path} may have {' and '.join(Config._fields)} only")
    comparisons = {}
    for name, pairs in (data.get("comparisons") or {}).items():
        if not re.fullmatch(r"[\w-]+", str(name)):
            raise UPLabError(f"{path}: {name} is no name of a directory")
        try:
            named = [Versus(*pair) for pair in pairs]
        except TypeError as error:
            raise UPLabError(
                f"{path}: {name}: not [score, variant, variant]"
            ) from error
        comparisons[str(name)] = check_versus(named, runs)
    return Config(comparisons, data.get("errors") or {})


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uplab-plansets", description="Compare the plan sets of an experiment."
    )
    parser.add_argument("exp_dir", type=Path, help="the experiment directory")
    parser.add_argument("--out", type=Path, help="default: <exp_dir>/analysis/plansets")
    parser.add_argument("--stage", default="behaviour-spaces", help="the scores")
    parser.add_argument("--grace", type=float, default=GRACE, help="s past the limit")
    parser.add_argument("--labels", type=Path, help="YAML: names to LaTeX labels")
    parser.add_argument("--config", type=Path, help="YAML: more comparisons, errors")
    parser.add_argument(
        "--versus",
        nargs=3,
        action="append",
        default=[],
        metavar=("SCORE", "VARIANT", "VARIANT"),
        help="compare two variants on a score, per instance and domain; repeatable",
    )
    parser.add_argument("--no-figures", action="store_true", help="only the tables")
    return parser


def main(argv: list[str] | None = None) -> None:
    """The command ``uplab-plansets``."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        runs = load(args.exp_dir, args.stage, args.grace)
        labels = read_labels(args.labels, runs)
        pairs = check_versus([Versus(*names) for names in args.versus], runs)
        config = read_config(args.config, runs)
    except UPLabError as error:
        parser.error(str(error))
    from up_lab_stats.planset_errors import write_errors

    out = args.out or args.exp_dir / "analysis" / "plansets"
    paths = write(runs, out, labels) + write_errors(runs, out, labels, config.errors)
    groups = {out / name: chosen for name, chosen in config.comparisons.items()}
    if pairs:
        groups = {out: pairs, **groups}
    for where, chosen in groups.items():
        paths += write_versus(runs, where, labels, chosen)
    if not args.no_figures:
        try:
            from up_lab_stats.planset_figures import draw
        except ImportError:
            print("no figures: pip install 'up-lab-stats[figures]'")
        else:
            paths += draw(runs, out, labels, groups, config.errors)
    print("\n".join(map(str, paths)))
