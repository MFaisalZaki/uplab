"""
Violin plots of two variants' scores on the instances both solved; needs the
extra ``figures``.
"""

import math
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from up_lab.config import UPLabError
from up_lab_stats.plansets import SCORE_NAMES, Labels, Versus, by_request, versus

BLACK, WHITE, GRID = "#000000", "#ffffff", "#dddddd"
FILLS = [("#c4c4c4", ""), (WHITE, "/////")]
"""Fill and hatch of the first and the second variant."""
LAYOUTS = {"grid": (2, 7.2, 2.5), "row": (None, 9.6, 2.6), "column": (1, 3.5, 2.1)}
"""Columns of panels (``None``: one per request), width of the figure and
height of a row in inches."""
FAR = 50
"""Scores that go beyond are drawn on a logarithmic axis, of 1 + score as a
score can be 0."""


def _axis(top: float) -> tuple[Any, list[float], list[str]]:
    """From a score to its place, the scores to mark and what to write there."""
    if top <= FAR:
        values = [v for v in MaxNLocator(5).tick_values(0, top) if 0 <= v <= top]
        return np.asarray, values, [f"{v:g}" for v in values]
    powers = range(int(math.log10(top)) + 1)
    values = [0.0, *(10.0**n for n in powers)]
    return _log, values, ["0", *(f"$10^{{{n}}}$" for n in powers)]


def _log(values: Any) -> np.ndarray:
    return np.log10(1 + np.asarray(values, dtype=float))


def _panel(axes: Any, points: pd.DataFrame) -> None:
    sides = [points[side].to_numpy(dtype=float) for side in ("first", "second")]
    place, values, texts = _axis(max(float(side.max()) for side in sides))
    # the density is that of the places, else a log axis would distort it
    places = [place(side) for side in sides]
    drawn = axes.violinplot(places, [0, 1], widths=0.8, showextrema=False, points=300)
    for body, (fill, hatch) in zip(drawn["bodies"], FILLS, strict=True):
        body.set(facecolor=fill, edgecolor=BLACK, hatch=hatch, linewidth=0.8, alpha=1)
    for x, side in enumerate(places):
        low, middle, high = np.quantile(side, [0.25, 0.5, 0.75])
        if FILLS[x][1]:  # keep the bar off the hatch
            axes.vlines(x, low, high, color=WHITE, lw=5, zorder=3)
        axes.vlines(x, low, high, color=BLACK, lw=3, zorder=4)
        dot = {"mfc": WHITE, "mec": BLACK, "mew": 0.8, "zorder": 5}
        axes.plot([x], [middle], "o", ms=5, **dot)
    axes.set_yticks(place(values), texts)
    axes.set_xlim(-0.55, 1.55)
    axes.grid(axis="y", color=GRID)


def violin_figure(
    runs: pd.DataFrame, labels: Labels, pair: Versus, layout: str
) -> Figure:
    """
    The distribution of both variants' scores over the instances both solved,
    one panel per request, each with its own scale. All violins are equally
    wide and end at the lowest and highest score; the bar spans the quartiles
    and the dot is the median.

    :param layout: How the panels are arranged: a key of :data:`LAYOUTS`.
    """
    table = versus(runs, pair, common=True)
    names = [name for name, _ in by_request(runs)]
    parts = [(name, table[table["request"] == name]) for name in names]
    parts = [(name, part) for name, part in parts if not part.empty]
    if not parts:
        raise UPLabError(f"{pair.first} and {pair.second} solved no common instance")
    columns, width, height = LAYOUTS[layout]
    columns = columns or len(parts)
    rows = math.ceil(len(parts) / columns)
    figure = Figure(figsize=(width, height * rows), layout="constrained")
    grid = figure.subplots(rows, columns, squeeze=False)
    for axes, (request, points) in zip(grid.flat, parts, strict=False):
        _panel(axes, points)
        axes.set_title(labels[request], size=9)
        axes.set_xticks([0, 1], labels.sides(pair))
        axes.tick_params(axis="x", length=0)
    for axes in grid.flat[len(parts) :]:
        axes.set_visible(False)
    for axes in grid[:, 0]:
        axes.set_ylabel(SCORE_NAMES[pair.score])
    return figure
