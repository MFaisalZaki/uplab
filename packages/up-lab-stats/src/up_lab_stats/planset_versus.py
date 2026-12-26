"""
The scatter plot of two variants' scores, a symbol per domain; needs the extra
``figures``.

Many instances share a score, 0 above all, which is that of an unsolved one.
So 0 is a band along each axis, in which symbols are stacked, and symbols on
the same spot elsewhere are moved apart. None is moved across the diagonal:
the side it is on always tells who has the higher score.
"""

import math
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from up_lab.config import UPLabError
from up_lab_stats.plansets import SCORE_NAMES, Labels, Versus, by_request, versus

BLACK, GREY, WHITE, GRID = "#000000", "#a6a6a6", "#ffffff", "#dddddd"
LAYOUTS = {"grid": (2, 7.2, 6), "row": (None, 14.4, 9), "column": (1, 4.2, 3)}
"""Columns of panels (``None``: one per request), width of the figure in inches
and columns of the legend."""
SIZE, PITCH = 4.2, 4.9
"""Of a symbol, and the least distance between two, in points."""
BAND, HEAD = 0.36, 1.09
"""Width of the band of 0, and where the axes end, when the scores go to 1."""
DRIFT = 2.5 * PITCH
"""The furthest a symbol is moved along the band of 0, where its place is a score."""


class Symbol(NamedTuple):
    """A marker, and which part of it has which fill."""

    marker: str
    face: str = WHITE
    part: Any = "full"


SYMBOLS = [
    *(
        Symbol(marker, face)
        for face in (WHITE, BLACK, GREY)
        for marker in "os^v<>DdphPX*"
    ),
    *(Symbol(marker, BLACK, "left") for marker in "os^vDdph"),
    *(Symbol(marker, BLACK, "bottom") for marker in "osD^"),
    *(Symbol(marker) for marker in "+x1234"),
]
"""All different in black and white."""


def _draw(axes: Any, x: float, y: float, symbol: Symbol) -> Line2D:
    (line,) = axes.plot(
        [x],
        [y],
        ls="",
        marker=symbol.marker,
        ms=SIZE,
        mfc=symbol.face,
        mec=BLACK,
        mew=0.5 if symbol.marker not in "+x1234" else 0.9,
        fillstyle=symbol.part,
        markerfacecoloralt=WHITE,
        clip_on=False,
        zorder=3,
    )
    return line


class Scale:
    """From a score to its place on an axis: 0 in the middle of the band, the
    others in 0..1, linear, or logarithmic above 1 when they go far."""

    def __init__(self, top: float, band: float = BAND) -> None:
        self.top, self.log, self.band = top, top > 50, band

    def __call__(self, value: Any) -> Any:
        value = np.asarray(value, dtype=float)
        place = value / self.top
        if self.log:
            low = 0.12  # the part of the axis for scores up to 1
            powers = np.log10(np.maximum(value, 1)) / math.log10(self.top)
            place = np.where(value <= 1, low * value, low + (1 - low) * powers)
        return np.where(value == 0, -self.band / 2, place)

    def ticks(self) -> tuple[list[float], list[str]]:
        """The scores to mark, and what to write there."""
        if not self.log:
            found = MaxNLocator(5).tick_values(0, self.top)
            values = [v for v in found if 0 < v <= self.top]
            return self._with_zero(values, [f"{v:g}" for v in values])
        powers = range(int(math.log10(self.top)) + 1)
        shown = powers[:: 1 + len(powers) // 6]
        return self._with_zero(
            [10.0**n for n in shown], [f"$10^{{{n}}}$" for n in shown]
        )

    def _with_zero(
        self, values: list[float], texts: list[str]
    ) -> tuple[list[float], list[str]]:
        return ([0, *values], ["0", *texts]) if self.band else (values, texts)


def _offsets(reach: int) -> np.ndarray:
    """Where to try to put a symbol, relative to its place, in points."""
    steps = np.arange(-2 * reach, 2 * reach + 1) * PITCH / 2
    return np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)


def _tries(home: np.ndarray, zero: np.ndarray, band: float, end: float) -> np.ndarray:
    """
    The places for a symbol, the best first.

    :param home: Its true place, in points from where the bands end.
    :param zero: For x and y, whether the score is 0.
    :param band: The width of the band in points.
    :param end: Where the axes end, likewise.
    """
    offsets = _offsets(9)
    places = home + offsets
    free = np.ones(len(places), dtype=bool)
    edge = PITCH / 2
    for axis in (0, 1):  # stay in the band, or out of it
        inside = (places[:, axis] < -edge) & (places[:, axis] > edge - band)
        within = (places[:, axis] >= min(edge, home[axis])) & (places[:, axis] < end)
        free &= inside if zero[axis] else within
        if zero.any() and not zero[axis]:
            free &= np.abs(offsets[:, axis]) <= DRIFT
    side = np.sign(np.round(home[1] - home[0], 6))
    if side and not zero.any():
        free &= np.sign(np.round(places[:, 1] - places[:, 0], 6)) == side
    # along a band the place is the score: rather move across it. On the
    # diagonal, a tie: rather move along it.
    weights = np.where(zero, 1.0, 3.0 if zero.any() else 1.0)
    cost = np.hypot(*(offsets * weights).T)
    if not side:
        cost += 2 * np.abs(offsets[:, 1] - offsets[:, 0])
    order = np.argsort(cost, kind="stable")
    return places[order][free[order]]


def spread(homes: np.ndarray, zeros: np.ndarray, band: float, end: float) -> np.ndarray:
    """
    Puts every symbol on the free place nearest to its own.

    :param homes: The true places, a row (x, y) per symbol, in points.
    :param zeros: Whether the scores are 0, likewise.
    :param band: The width of the band of 0 in points.
    :param end: Where the axes end, likewise.
    :return: The places; where nothing is free nearby, the least crowded one.
    """
    placed = np.full(homes.shape, np.inf)
    for i, (home, zero) in enumerate(zip(homes, zeros, strict=True)):
        tries = _tries(home, zero, band, end)
        gaps = tries[:, None, :] - placed[None, :i, :]
        room = np.hypot(gaps[..., 0], gaps[..., 1]).min(axis=1, initial=PITCH)
        free = room >= PITCH * 0.99
        placed[i] = tries[free.argmax() if free.any() else room.argmax()]
    return placed


def _spots(points: pd.DataFrame, scale: Scale, length: float) -> pd.DataFrame:
    """One row per domain and place: what would overlap itself is one symbol."""
    spots = pd.DataFrame({"domain": points["domain"]})
    for axis, side in (("x", "second"), ("y", "first")):
        spots[axis] = scale(points[side].round(6)) * length
        spots[f"{axis}_zero"] = points[side].round(6) == 0
    cells = (spots[["x", "y"]] / PITCH).round()
    # who is ahead: never one symbol for both sides of the diagonal
    side = np.sign((spots["y"] - spots["x"]).round(6))
    near = spots.assign(x=cells["x"], y=cells["y"], side=side)
    return spots[~near.duplicated()].sort_values(["x", "y", "domain"])


def _panel(
    axes: Any,
    points: pd.DataFrame,
    symbols: dict[str, Symbol],
    band: float,
    size: float,
) -> None:
    """
    :param band: The width of the band of 0; 0 when no score is 0.
    :param size: The length of an axis in points.
    """
    length = size / (HEAD + band)
    top = float(points[["first", "second"]].to_numpy().max()) or 1.0
    scale = Scale(top, band)
    spots = _spots(points, scale, length)
    zeros = spots[["x_zero", "y_zero"]].to_numpy()
    places = spread(spots[["x", "y"]].to_numpy(), zeros, band * length, HEAD * length)
    for domain, (x, y) in zip(spots["domain"], places / length, strict=True):
        _draw(axes, x, y, symbols[domain])
    axes.plot([0, HEAD], [0, HEAD], color=BLACK, lw=0.7, ls=(0, (4, 3)), zorder=2)
    axes.axhline(0, color=BLACK, lw=0.4, zorder=1)
    axes.axvline(0, color=BLACK, lw=0.4, zorder=1)
    values, texts = scale.ticks()
    axes.set_xticks(scale(values), texts)
    axes.set_yticks(scale(values), texts)
    axes.set(xlim=(-band, HEAD), ylim=(-band, HEAD))
    for value in scale([value for value in values if value]):
        axes.axhline(value, color=GRID, lw=0.6, zorder=0)
        axes.axvline(value, color=GRID, lw=0.6, zorder=0)


def _symbols(domains: list[str]) -> dict[str, Symbol]:
    if len(domains) > len(SYMBOLS):
        raise UPLabError(f"There are symbols for at most {len(SYMBOLS)} domains")
    return dict(zip(domains, SYMBOLS, strict=False))


def _parts(runs: pd.DataFrame, table: pd.DataFrame) -> Iterator[tuple[str, Any]]:
    for request, _ in by_request(runs):
        points = table[table["request"] == request]
        if not points.empty:
            yield request, points


def _legend(
    figure: Figure, labels: Labels, symbols: dict[str, Symbol], columns: int
) -> None:
    handles = [
        _draw(figure.axes[0], np.nan, np.nan, symbol) for symbol in symbols.values()
    ]
    figure.legend(
        handles,
        [labels[name] for name in symbols],
        loc="lower center",
        ncols=columns,
        fontsize=7,
        handletextpad=0.1,
        columnspacing=0.8,
        labelspacing=0.35,
        borderpad=0.2,
    )


def versus_figure(
    runs: pd.DataFrame,
    labels: Labels,
    pair: Versus,
    layout: str,
    domains: list[str],
    *,
    common: bool = False,
    measure: str | None = None,
) -> Figure:
    """
    The scores of two variants on every instance, 0 where one did not solve it,
    one panel per request. Above the diagonal the first variant has the higher
    score.

    :param layout: How the panels are arranged: a key of :data:`LAYOUTS`.
    :param domains: Every domain that has a symbol, for the same ones in every
        figure; the legend has those of this one.
    :param common: Only the instances both variants solved.
    :param measure: What is drawn instead of the score, such as ``wall_time``.
    """
    measure = measure or pair.score
    table = versus(runs, pair._replace(score=measure), common)
    band = BAND if (table[["first", "second"]].round(6) == 0).any(axis=None) else 0.0
    parts, symbols = list(_parts(runs, table)), _symbols(domains)
    if not parts:
        raise UPLabError(f"No instance for {pair.first} and {pair.second}")
    columns, width, legend = LAYOUTS[layout]
    columns = columns or len(parts)
    rows, shown = math.ceil(len(parts) / columns), sorted(table["domain"].unique())
    # margins in inches: the panels are square and their size must be known
    left, gap, top = 0.62, 0.62, 0.3
    side = (width - left - 0.1 - gap * (columns - 1)) / columns
    foot = 0.45 + 0.155 * math.ceil(len(shown) / legend) + 0.1
    height = top + rows * side + (rows - 1) * (gap + 0.1) + foot
    figure = Figure(figsize=(width, height))
    for i, (request, points) in enumerate(parts):
        row, column = divmod(i, columns)
        x = left + column * (side + gap)
        y = height - top - side - row * (side + gap + 0.1)
        box = (x / width, y / height, side / width, side / height)
        axes = figure.add_axes(box)
        _panel(axes, points, symbols, band, 72 * side)
        axes.set_title(f"{SCORE_NAMES[measure]}, {labels[request]}", size=9)
        axes.set_xlabel(labels.sides(pair)[1], labelpad=2)
        axes.set_ylabel(labels.sides(pair)[0], labelpad=2)
    _legend(figure, labels, {name: symbols[name] for name in shown}, legend)
    return figure
