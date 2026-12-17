"""
Runs analysis code an LLM wrote against an experiment's results, in its own
process: ``python -m up_lab.mcp_runner <exp-dir> <code-file> <out-dir>``.

The code sees the tables of ``uplab export`` as pandas DataFrames (``runs``,
``plans``, ``tasks``, ``metrics``), ``pd``, ``np``, ``plt``, ``query(sparql)``
(the experiment's store, read-only), ``exp_dir`` and
``save_table(df, name)``. Every matplotlib figure left open at the end is
saved to ``<out-dir>/figure-<n>.png`` and ``.pdf``. What the code prints is
its answer.
"""

import sys
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd


def save_table(out_dir: Path, df: pd.DataFrame, name: str) -> Path:
    """Writes a table as ``<name>.csv`` and ``<name>.tex``; returns the CSV."""
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    (out_dir / f"{name}.tex").write_text(df.to_latex(index=False))
    print(f"saved table {path}")
    return path


def _namespace(exp_dir: Path, out_dir: Path) -> dict[str, Any]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from up_lab.export import tables
    from up_lab.store import query, with_prefixes

    return {
        **tables(exp_dir),
        "pd": pd,
        "np": np,
        "plt": plt,
        "exp_dir": exp_dir,
        "query": lambda sparql: query(exp_dir, with_prefixes(sparql)),
        "save_table": partial(save_table, out_dir),
    }


def _save_figures(out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    for number, figure in enumerate(map(plt.figure, plt.get_fignums()), start=1):
        for suffix in ("png", "pdf"):
            figure.savefig(out_dir / f"figure-{number}.{suffix}", bbox_inches="tight")
        print(f"saved figure {out_dir / f'figure-{number}.png'}")


def main(argv: list[str]) -> None:
    exp_dir, code_file, out_dir = map(Path, argv)
    namespace = _namespace(exp_dir, out_dir)
    code = compile(code_file.read_text(), str(code_file), "exec")
    exec(code, namespace)  # noqa: S102 the user's own LLM, on the user's machine
    _save_figures(out_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
