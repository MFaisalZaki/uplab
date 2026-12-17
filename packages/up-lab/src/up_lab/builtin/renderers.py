"""Built-in renderers: CSV, LaTeX and the figures of :mod:`up_lab.builtin.figures`."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from up_lab.builtin.figures import DRAW, figure, save_figure

Renderer = Callable[[pd.DataFrame, Path, dict[str, Any]], list[Path]]


def render_csv(df: pd.DataFrame, stem: Path, options: dict[str, Any]) -> list[Path]:
    """
    Writes the table as CSV.

    :param df: The query result.
    :param stem: The output path without extension.
    :param options: Unused.
    :return: The written file.
    """
    path = stem.with_name(stem.name + ".csv")
    df.to_csv(path, index=False)
    return [path]


def render_latex(df: pd.DataFrame, stem: Path, options: dict[str, Any]) -> list[Path]:
    """
    Writes the table as a LaTeX `tabular`.

    :param df: The query result.
    :param stem: The output path without extension.
    :param options: `pivot: {index, columns, values}` reshapes the table
        first; `float_format` (default `%.2f`).
    :return: The written file.
    """
    pivot = options.get("pivot")
    if pivot:
        df = df.pivot(**pivot)
    path = stem.with_name(stem.name + ".tex")
    float_format = options.get("float_format", "%.2f")
    df.to_latex(path, index=bool(pivot), escape=True, float_format=float_format)
    return [path]


def figure_renderer(kind: str) -> Renderer:
    """
    :param kind: a key of :data:`~up_lab.builtin.figures.DRAW`.
    :return: a renderer saving that figure of the table as PDF and PNG.
    """

    def render(df: pd.DataFrame, stem: Path, options: dict[str, Any]) -> list[Path]:
        return save_figure(figure(kind, df, options), stem)

    render.__doc__ = f"Saves the `{kind}` figure of the table as PDF and PNG."
    return render


def renderers() -> dict[str, Renderer]:
    """
    :return: every built-in renderer by name.
    """
    return {
        "csv": render_csv,
        "latex": render_latex,
        **{kind: figure_renderer(kind) for kind in DRAW},
    }
