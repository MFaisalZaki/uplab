"""Built-in renderers: CSV and LaTeX tables."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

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


def renderers() -> dict[str, Renderer]:
    """
    :return: every built-in renderer by name.
    """
    # to_latex renders through pandas' Styler, which needs jinja2
    return {"csv": render_csv, "latex": render_latex}
