"""The kinds of errors of the runs that failed or were refused."""

import re
from pathlib import Path
from typing import cast

import pandas as pd

from up_lab_stats.plansets import ENDS, Labels, escape

COLUMNS = ["request", "variant", "status", "kind", "domain"]


def _kind(message: str, kinds: dict[str, str]) -> str:
    """The first kind whose pattern the message has, else its last line."""
    for name, pattern in kinds.items():
        if re.search(pattern, message):
            return name
    lines = message.strip().splitlines()
    return lines[-1][:60] if lines else "no message"


def errors(runs: pd.DataFrame, kinds: dict[str, str]) -> pd.DataFrame:
    """
    The runs counted as ``Error`` by :func:`~up_lab_stats.plansets.results`, a
    row per run with its ``kind``.

    :param kinds: From what a kind is called to a pattern of its messages.
    """
    ends = runs["status"].map(ENDS).fillna("Error")
    failed = runs[(ends == "Error") & ~runs["solved"] & ~runs["late"]]
    named = failed.assign(kind=[_kind(text, kinds) for text in failed["error"]])
    return cast(pd.DataFrame, named[[*COLUMNS, "task", "seed"]])


def errors_per_kind(failed: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """The instances with each kind of error, for any request, per variant (the
    columns), the most frequent kind first."""
    once = failed.drop_duplicates(["variant", "kind", "task", "seed"])
    counts = once.groupby(["kind", "variant"]).size().unstack("variant", fill_value=0)
    counts = counts.reindex(columns=runs["variant"].unique(), fill_value=0)
    order = counts.sum(axis=1).sort_values(ascending=False, kind="stable").index
    return cast(pd.DataFrame, counts.loc[order])


def errors_latex(failed: pd.DataFrame, runs: pd.DataFrame, labels: Labels) -> str:
    """:func:`errors_per_kind` as a LaTeX tabular (needs booktabs), with the domains."""
    table = errors_per_kind(failed, runs)
    heads = ["Error", "Domains", *(labels[str(name)] for name in table)]
    lines = [rf"\begin{{tabular}}{{ll{'r' * len(table.columns)}}}", r"\toprule"]
    lines += [" & ".join(heads) + r" \\", r"\midrule"]
    for kind, row in table.iterrows():
        domains = sorted(failed.loc[failed["kind"] == kind, "domain"].unique())
        cells = [escape(str(kind)), escape(", ".join(domains)), *map(str, row)]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def write_errors(
    runs: pd.DataFrame, out: Path, labels: Labels, kinds: dict[str, str]
) -> list[Path]:
    """Writes ``errors.csv``, runs per request, variant, kind and domain, and
    ``errors.tex`` to `out`."""
    failed = errors(runs, kinds)
    paths = [out / "errors.csv", out / "errors.tex"]
    counts = failed.groupby(COLUMNS, sort=False).size().rename("instances")
    counts.reset_index().to_csv(paths[0], index=False)
    paths[1].write_text(errors_latex(failed, runs, labels))
    return paths
