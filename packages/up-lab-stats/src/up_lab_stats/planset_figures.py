"""Figures of the plan-set comparison; needs the extra ``figures``."""

import math
import os
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from up_lab.config import UPLabError
from up_lab_stats import planset_versus, planset_violin
from up_lab_stats.planset_errors import errors, errors_per_kind
from up_lab_stats.planset_tests import distinct, gains
from up_lab_stats.planset_versus import versus_figure
from up_lab_stats.planset_violin import violin_figure
from up_lab_stats.plansets import (
    SCORE_NAMES,
    Labels,
    Versus,
    by_request,
    diversity,
    results,
    survival,
    versus,
)


class Mark(NamedTuple):
    """How a variant is drawn in black and white: never by its grey alone."""

    ink: str
    width: float
    line: Any
    marker: str
    face: str
    """The inside of the marker."""
    fill: str
    hatch: str


BLACK, GREY, WHITE, GRID = "#000000", "#8c8c8c", "#ffffff", "#dddddd"
MARKS = [
    Mark(GREY, 2.4, "-", "o", GREY, "#c4c4c4", ""),
    Mark(BLACK, 1.0, (0, (5, 2)), "s", WHITE, WHITE, "/////"),
    Mark(BLACK, 1.0, "-", "^", BLACK, BLACK, ""),
    Mark(GREY, 2.4, "-", "D", WHITE, WHITE, "xxxxx"),
    Mark(BLACK, 1.0, (0, (1, 1.5)), "v", BLACK, WHITE, "....."),
    Mark(BLACK, 1.0, (0, (5, 1.5, 1, 1.5)), "P", WHITE, WHITE, "-----"),
    Mark(GREY, 2.4, "-", "X", BLACK, "#808080", ""),
    Mark(BLACK, 1.0, (0, (9, 2)), "*", WHITE, WHITE, "|||||"),
]
"""In fixed order. Thin black patterns are drawn over thick grey lines, so that
two variants with the same curve are both seen."""
STYLE: Any = {
    "font.size": 9,
    "font.family": "STIXGeneral",  # like Times; both come with matplotlib
    "mathtext.fontset": "stix",
    "hatch.linewidth": 0.6,
    "savefig.dpi": 600,  # of what is not vector graphics, if anything
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}
LAYOUTS = {
    "grid": (2, 7.2, 2.5, 3),
    "row": (None, 7.2, 1.8, 3),
    "column": (1, 3.5, 1.9, 2),
}
"""Columns of panels (``None``: one per request), width of the figure and
height of a row in inches, columns of the legend. The widths are those of a
two-column page and of one of its columns."""


def mathtext(label: str) -> str:
    """A LaTeX label for matplotlib's own typesetting, which has no ``\\texttt``
    and would set a hyphen as a minus sign."""

    def typewriter(match: re.Match[str]) -> str:
        return rf"\mathtt{{{match[1].replace('-', '\u2010')}}}"

    return re.sub(r"\\texttt\{([^}]*)\}", typewriter, label)


def _marks(runs: pd.DataFrame) -> dict[str, Mark]:
    variants = list(runs["variant"].unique())
    if len(variants) > len(MARKS):
        raise UPLabError(f"The figures show at most {len(MARKS)} variants")
    return dict(zip(variants, MARKS, strict=False))


OUTCOME_LAYOUTS = {"grid": (2, 10.0), "row": (None, 17.0), "column": (1, 6.0)}
"""Columns of panels and width in inches of the figures with a bar per variant."""


def _bars(
    axes: Any, table: pd.DataFrame, marks: dict[str, Mark], labels: Labels
) -> None:
    """A group of bars per row of `table`, a bar per variant, its columns."""
    width = 0.86 / len(marks)
    for i, (variant, mark) in enumerate(marks.items()):
        bars = axes.bar(
            np.arange(len(table)) - 0.43 + width * (i + 0.5),
            table[variant],
            width * 0.9,
            label=labels[variant],
            color=mark.fill,
            edgecolor=BLACK,
            linewidth=0.6,
            hatch=mark.hatch,
        )
        axes.bar_label(bars, fontsize=6, padding=1)
    axes.set_xticks(range(len(table)), list(table.index))
    axes.tick_params(axis="x", length=0)
    axes.set_ylabel("instances")
    axes.grid(axis="y")


OUTCOMES = {
    "Solved": "solved",
    "Fewer": "fewer than $k$",
    "Error": "error",
    "TO": "time-out",
    "MO": "memory-out",
}


def outcomes_figure(runs: pd.DataFrame, labels: Labels, layout: str) -> Figure:
    """Bars: how the runs ended (:func:`results`), per variant, a panel per request."""
    marks, table = _marks(runs), results(runs)
    requests = list(table["request"].unique())
    columns, width = OUTCOME_LAYOUTS[layout]
    columns = columns or len(requests)
    rows = math.ceil(len(requests) / columns)
    figure = Figure(figsize=(width, 2.4 * rows + 0.5), layout="constrained")
    grid = figure.subplots(rows, columns, squeeze=False, sharey=True)
    for axes, request in zip(grid.flat, requests, strict=False):
        own = table[table["request"] == request].set_index("variant")
        _bars(axes, own[list(OUTCOMES)].T.rename(OUTCOMES), marks, labels)
        axes.set_title(labels[request], size=9)
    for axes in grid.flat[len(requests) :]:
        axes.set_visible(False)
    _legend(figure, grid[0, 0], 3 if columns == 1 else len(marks))
    return figure


def errors_figure(runs: pd.DataFrame, labels: Labels, kinds: dict[str, str]) -> Figure:
    """Bars: the instances with each kind of error, per variant."""
    marks, table = _marks(runs), errors_per_kind(errors(runs, kinds), runs)
    if table.empty:
        raise UPLabError("No run failed")
    figure = Figure(figsize=(1.6 * len(table) + 2.4, 2.8), layout="constrained")
    axes = figure.subplots()
    _bars(axes, table, marks, labels)
    _legend(figure, axes)
    return figure


def gain_figure(runs: pd.DataFrame, labels: Labels, pair: Versus) -> Figure:
    """
    Dots: the mean gain of every domain, a panel per request, over the instances
    both solved; no dot without any. Left out: domains without a gain or a loss
    for any request; the figure says how many.
    """
    table = gains(runs, [pair])
    wide = table.pivot(index="domain", columns="request", values="gain") * 100
    shown = wide[(wide.fillna(0) != 0).any(axis=1)]
    if shown.empty:
        raise UPLabError(f"{pair.first} and {pair.second} do not differ")
    shown = shown.loc[shown.mean(axis=1).sort_values(kind="stable").index]
    requests = [name for name, _ in by_request(runs) if name in shown]
    size = (7.2, 0.155 * len(shown) + 0.9)
    figure = Figure(figsize=size, layout="constrained")
    panels = figure.subplots(1, len(requests), sharey=True, sharex=True, squeeze=False)
    for axes, request in zip(panels[0], requests, strict=True):
        values, y = shown[request].to_numpy(), np.arange(len(shown))
        axes.hlines(y, 0, values, color=BLACK, lw=0.8)
        for chosen, face in ((values > 0, BLACK), (values <= 0, WHITE)):
            dots = {"mfc": face, "mec": BLACK, "mew": 0.7, "clip_on": False}
            axes.plot(values[chosen], y[chosen], "o", ms=3.8, zorder=3, **dots)
        axes.axvline(0, color=BLACK, lw=0.6)
        axes.set_title(labels[str(request)], size=9)
        axes.grid(axis="x")
        axes.set_yticks(y, [labels[str(name)] for name in shown.index], size=7)
        axes.set_ylim(-0.7, len(shown) - 0.3)
        axes.tick_params(axis="y", length=0)
    first, second = labels.sides(pair)
    ties = len(wide) - len(shown)
    figure.supxlabel(
        f"mean gain of {first} over {second} in {SCORE_NAMES[pair.score]} (%); "
        f"{ties} more domains always tie",
        size=9,
    )
    return figure


def _legend(figure: Figure, axes: Any, columns: int = 3) -> None:
    handles, labels = axes.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=columns)


def solved_figure(runs: pd.DataFrame, labels: Labels) -> Figure:
    """Bars: the instances solved, per request and variant."""
    marks, requests = _marks(runs), [name for name, _ in by_request(runs)]
    figure = Figure(figsize=(7.5, 3.4), layout="constrained")
    axes = figure.subplots()
    width = 0.84 / len(marks)
    counts = runs.groupby(["request", "variant"])["solved"].sum()
    for i, (variant, mark) in enumerate(marks.items()):
        x = np.arange(len(requests)) - 0.42 + width * (i + 0.5)
        heights = [int(counts.get((request, variant), 0)) for request in requests]
        bars = axes.bar(
            x,
            heights,
            width * 0.9,
            label=labels[variant],
            color=mark.fill,
            edgecolor=BLACK,
            linewidth=0.6,
            hatch=mark.hatch,
        )
        axes.bar_label(bars, fontsize=7, padding=1)
    axes.set_xticks(range(len(requests)), [labels[name] for name in requests])
    axes.set_ylabel("instances solved")
    axes.grid(axis="y")
    _legend(figure, axes)
    return figure


def _ticks_to(end: int) -> list[int]:
    """Round numbers from 0, and `end` itself with room for its label."""
    steps = MaxNLocator(4, integer=True).tick_values(0, end)
    return [*(int(step) for step in steps if 0 <= step <= 0.8 * end), end]


def survival_figure(
    runs: pd.DataFrame, labels: Labels, layout: str, measure: str = "cpu_time"
) -> Figure:
    """
    Lines: every variant's times in increasing order, one panel per
    request, over all instances: the axis ends at their number. Those a variant
    did not solve are at the time limit.

    :param layout: How the panels are arranged: a key of :data:`LAYOUTS`.
    :param measure: ``cpu_time`` or ``wall_time``.
    """
    marks, parts = _marks(runs), list(by_request(runs))
    columns, width, height, legend = LAYOUTS[layout]
    columns = columns or len(parts)
    rows = math.ceil(len(parts) / columns)
    figure = Figure(figsize=(width, height * rows + 0.6), layout="constrained")
    grid = figure.subplots(rows, columns, squeeze=False)
    for axes, (request, part) in zip(grid.flat, parts, strict=False):
        times = survival(part, measure)
        limit = part["time_limit"].max()
        for i, (name, mark) in enumerate(marks.items()):
            x, y = np.arange(1, len(times) + 1), np.sort(times[name].to_numpy())
            end = int((y < limit).sum())  # markers only where it solved
            line = {"color": mark.ink, "lw": mark.width, "ls": mark.line}
            line["zorder"] = 3 if mark.ink == GREY else 4
            axes.plot(x[end:], y[end:], **line)
            axes.plot(
                x[: end + 1],
                y[: end + 1],
                label=labels[name],
                marker=mark.marker,
                markersize=4.5,
                markerfacecolor=mark.face,
                markeredgecolor=BLACK,
                markeredgewidth=0.7,
                markevery=(0.03 * (i + 1), 0.17),  # evenly along the curve
                **line,
            )
        axes.set_title(labels[request], fontsize=9)
        axes.set_xlim(0, len(times))
        axes.set_xticks(_ticks_to(len(times)))
        axes.grid()
    for axes in grid.flat[len(parts) :]:
        axes.set_visible(False)
    for axes in grid[:, 0]:
        axes.set_ylabel(f"{'CPU' if measure == 'cpu_time' else 'wall'} time (s)")
    for axes in grid[-1]:
        axes.set_xlabel("instances")
    _legend(figure, grid[0, 0], legend)
    return figure


def diversity_figure(runs: pd.DataFrame, labels: Labels) -> Figure:
    """
    Dots: the mean B-Coverage and B-MaxSum over the commonly solved instances;
    a row per score, a column per request, each panel with its own scale since
    both scores grow with k.
    """
    marks, table = _marks(runs), diversity(runs)
    if table.empty:
        raise UPLabError("No instance was solved by every variant")
    requests = list(table["request"].unique())
    size = (2.1 * len(requests) + 1.4, 0.5 * len(marks) + 1.6)
    figure = Figure(figsize=size, layout="constrained")
    panels = figure.subplots(2, len(requests), sharey=True, squeeze=False)
    scores = {"b_coverage": "mean B-Coverage", "b_maxsum": "mean B-MaxSum"}
    for row, (measure, label) in zip(panels, scores.items(), strict=True):
        for axes, request in zip(row, requests, strict=True):
            own = table[table["request"] == request].set_index("variant")
            values = own[measure].reindex(list(marks))
            for y, (value, mark) in enumerate(zip(values, marks.values(), strict=True)):
                axes.scatter(
                    value,
                    y,
                    34,
                    mark.face,
                    marker=mark.marker,
                    edgecolors=BLACK,
                    linewidths=0.8,
                    zorder=3,
                )
            for y, value in enumerate(values):
                place = {"xytext": (6, 0), "textcoords": "offset points"}
                axes.annotate(
                    f"{value:,.{0 if value >= 100 else 1}f}",
                    (value, y),
                    va="center",
                    size=7,
                    **place,
                )
            axes.set_yticks(range(len(marks)), [labels[name] for name in marks])
            axes.set_ylim(len(marks) - 0.5, -0.5)
            axes.set_xlabel(label, fontsize=8)
            axes.set_xlim(0, max(1e-9, float(values.max()) * 1.35))
            axes.grid(axis="x")
            if measure == "b_coverage":
                size = own["instances"].iloc[0]
                axes.set_title(f"{labels[request]} (n = {size})", size=9)
    return figure


FIGURES: dict[str, Callable[[pd.DataFrame, Labels], Figure]] = {
    "solved": solved_figure,
    **{f"survival-{name}": partial(survival_figure, layout=name) for name in LAYOUTS},
    **{
        f"survival-wall-{name}": partial(
            survival_figure, layout=name, measure="wall_time"
        )
        for name in LAYOUTS
    },
    **{
        f"outcomes-{name}": partial(outcomes_figure, layout=name)
        for name in OUTCOME_LAYOUTS
    },
    "diversity": diversity_figure,
}


def _pair_figures(
    pairs: list[Versus], domains: list[str]
) -> dict[str, Callable[[pd.DataFrame, Labels], Figure]]:
    """The figures of the pairs of one comparison."""
    figures: dict[str, Callable[[pd.DataFrame, Labels], Figure]] = {}
    for pair, layout in product(pairs, planset_versus.LAYOUTS):
        scatter = partial(versus_figure, pair=pair, layout=layout, domains=domains)
        figures[f"versus-{pair.score}-{layout}"] = scatter
        shared = partial(scatter, common=True)
        figures[f"versus-common-{pair.score}-{layout}"] = shared
        if pair in distinct(pairs):
            timed = partial(shared, measure="wall_time")
            figures[f"runtime-{pair.score}-{layout}"] = timed
    for pair, layout in product(pairs, planset_violin.LAYOUTS):
        violins = partial(violin_figure, pair=pair, layout=layout)
        figures[f"violin-{pair.score}-{layout}"] = violins
    for pair in pairs:
        figures[f"gain-{pair.score}"] = partial(gain_figure, pair=pair)
    return figures


def _save(
    path: Path,
    make: Callable[[pd.DataFrame, Labels], Figure],
    runs: pd.DataFrame,
    labels: dict[str, str],
) -> str | None:
    """Draws and writes one figure; returns why not, if there is no data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        try:
            make(runs, Labels(labels, str)).savefig(path)
        except UPLabError as error:
            return str(error)
    return None


WORKERS = min(4, os.cpu_count() or 1)
"""Processes that draw."""


def _all_figures(
    runs: pd.DataFrame,
    out: Path,
    groups: dict[Path, list[Versus]],
    kinds: dict[str, str],
) -> dict[Path, Callable[[pd.DataFrame, Labels], Figure]]:
    """What :func:`draw` draws, by the file it goes to."""
    figures = {out / f"{name}.pdf": make for name, make in FIGURES.items()}
    figures[out / "errors.pdf"] = partial(errors_figure, kinds=kinds)
    # over all the pairs, so that a domain has one symbol everywhere
    pairs = {pair for chosen in groups.values() for pair in chosen}
    domains = sorted({name for p in pairs for name in versus(runs, p)["domain"]})
    for where, chosen in groups.items():
        made = _pair_figures(chosen, domains)
        figures |= {where / f"{name}.pdf": make for name, make in made.items()}
    return figures


def draw(
    runs: pd.DataFrame,
    out: Path,
    labels: Labels,
    groups: dict[Path, list[Versus]],
    kinds: dict[str, str] | None = None,
) -> list[Path]:
    """
    Writes every figure to `out` as PDF, and those of the pairs of `groups` to
    their directories; one without data is left out. The labels are set by
    matplotlib, so LaTeX need not be installed.
    """
    figures = _all_figures(runs, out, groups, kinds or {})
    texts = {name: mathtext(text) for name, text in labels.items()}
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_save, *item, runs, texts) for item in figures.items()]
        reasons = [job.result() for job in jobs]
    drawn = []
    for path, reason in zip(figures, reasons, strict=True):
        if reason:
            print(f"no figure {path.relative_to(out)}: {reason}")
        else:
            drawn.append(path)
    return drawn
