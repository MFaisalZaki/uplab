"""Figures in the house style, for built-in and plugin renderers."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd

from up_lab.config import UPLabError

# Categorical colours in fixed order (colour-blind validated), then line styles.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PALETTE += ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

Draw = Callable[[Any, pd.DataFrame, dict[str, Any]], None]


def _column(df: pd.DataFrame, options: dict[str, Any], key: str, default: Any) -> Any:
    column = options.get(key, default)
    if column is not None and column not in df.columns:
        raise UPLabError(f"Option {key}={column!r}: no such column in {list(df)}")
    return column


def figure(kind: Any, df: pd.DataFrame, options: dict[str, Any]) -> Any:
    """
    Draws one of the built-in figures, or a plugin's in the same style.

    :param kind: `cactus`, `scatter`, `bar` or `line`, or a function
        `(ax, df, options) -> None` drawing on the axes.
    :param df: The query result.
    :param options: The options of the renderer of that name.
    :return: The matplotlib figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from cycler import cycler

    styles = ["-", "--", ":", "-."]
    cycle = cycler(linestyle=styles) * cycler(color=PALETTE)
    rc: dict[Any, Any] = {
        "axes.prop_cycle": cycle,
        "lines.linewidth": 2,
        "grid.linewidth": 0.5,
    }
    with sns.axes_style("whitegrid"), plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=options.get("figsize", (6, 4)))
        (DRAW[kind] if isinstance(kind, str) else kind)(ax, df, options)
        sns.despine(fig)
    if options.get("title"):
        ax.set_title(options["title"])
    fig.tight_layout()
    return fig


def _cactus(ax: Any, df: pd.DataFrame, options: dict[str, Any]) -> None:
    time = _column(df, options, "time", "cpu_time")
    group = _column(df, options, "group", "variant")
    if "outcome" in df.columns:
        df = df.loc[df["outcome"] == "SOLVED"]
    for name, part in df.dropna(subset=[time]).groupby(group):
        times = sorted(part[time])
        counts = range(len(times) + 1)
        ax.step(times[:1] + times, counts, where="post", label=str(name))
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xscale(options.get("xscale", "log"))
    ax.set_xlabel(options.get("xlabel", f"{time} (s)"))
    ax.set_ylabel(options.get("ylabel", "solved runs"))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title=group, frameon=False)


def _scatter(ax: Any, df: pd.DataFrame, options: dict[str, Any]) -> None:
    value = _column(df, options, "value", "cpu_time")
    group = _column(df, options, "group", "variant")
    key = _column(df, options, "key", "task")
    if "x" not in options or "y" not in options:
        raise UPLabError("The scatter renderer needs the options x and y (variants).")
    x, y = options["x"], options["y"]
    wide = df.pivot_table(index=key, columns=group, values=value, aggfunc="mean")
    missing = [v for v in (x, y) if v not in wide.columns]
    if missing:
        raise UPLabError(f"No {value} for {missing}; found {list(wide.columns)}")
    wide = wide[[x, y]].dropna()
    ax.scatter(wide[x], wide[y], s=36, color=PALETTE[0], edgecolor="white")
    if len(wide):
        low, high = wide.min().min() / 2, wide.max().max() * 2
        ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
    ax.axline((1, 1), slope=1, color="#666666", linewidth=1, linestyle="--")
    ax.set_xscale(options.get("scale", "log"))
    ax.set_yscale(options.get("scale", "log"))
    ax.set_xlabel(f"{x}: {value}")
    ax.set_ylabel(f"{y}: {value}")


def _seaborn(
    plot: str, **style: Any
) -> Callable[[Any, pd.DataFrame, dict[str, Any]], None]:
    def draw(ax: Any, df: pd.DataFrame, options: dict[str, Any]) -> None:
        import seaborn as sns

        x = _column(df, options, "x", df.columns[0])
        y = _column(df, options, "y", df.columns[-1])
        hue = _column(df, options, "hue", None)
        colours = int(cast(pd.Series, df[hue]).nunique()) if hue else 0
        palette = (PALETTE * colours)[:colours] if hue else None
        color = None if hue else PALETTE[0]
        getattr(sns, plot)(
            data=df, x=x, y=y, hue=hue, palette=palette, color=color, ax=ax, **style
        )
        if plot == "barplot":
            ax.tick_params(axis="x", rotation=options.get("rotation", 0))
        if hue:
            ax.legend(title=hue, frameon=False)

    return draw


DRAW: dict[str, Draw] = {
    "cactus": _cactus,
    "scatter": _scatter,
    "bar": _seaborn("barplot", saturation=1, errorbar=None),
    "line": _seaborn("lineplot", estimator=None, marker="o"),
}


def save_figure(fig: Any, stem: Path) -> list[Path]:
    """
    Saves a figure as PDF and PNG and closes it.

    :param fig: a matplotlib figure.
    :param stem: the output path without extension.
    :return: the written files.
    """
    import matplotlib.pyplot as plt

    paths = [stem.with_name(f"{stem.name}.{ext}") for ext in ("pdf", "png")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths
