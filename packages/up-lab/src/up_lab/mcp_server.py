"""
An MCP server for analysing experiment results with an LLM:
``uplab mcp <folder>`` serves every experiment under the folder over stdio.

It only reads results: it never resolves, builds, runs or collects. Its
tools list the experiments, show their status, describe and return the
tables of ``uplab export``, run SPARQL queries on the store, and run Python
(pandas, matplotlib) the LLM writes, in a separate process, returning what
it prints and the figures it draws. Each such analysis is kept under
``<exp-dir>/analysis/<time>/``: its code, figures and tables.
"""

import functools
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from up_lab.config import UPLabError
from up_lab.experiment import Experiment
from up_lab.export import tables
from up_lab.store import load_query, query, with_prefixes

TABLES = ("runs", "plans", "tasks", "metrics")
OUTPUT_LIMIT = 20_000
"""Characters of a tool's text answer, beyond which it is cut."""

INSTRUCTIONS = """\
up-lab runs automated planners over benchmark tasks and records the results.
Each experiment has four tables (as `uplab export` writes them):
- runs: one row per run (task x variant x request x seed). Coordinates
  `benchmark`, `domain`, `problem`, `task`, `variant`, `request`, `seed`;
  `outcome` (SOLVED, UNSOLVABLE, TIMEOUT, MEMOUT, UNSUPPORTED, ERROR);
  times `cpu_time`, `wall_time`, `parse_*`, `solve_*`, `first_plan_*`;
  `peak_memory_mb`; plan counts; `best_cost`; scores (`coverage`, `quality`,
  `agile`, `par10`); machine; and `<stage>.<value>` columns from stages
  such as `behaviour-spaces.b_coverage`.
- plans: one row per plan with its run's coordinates, `index`, `actions`
  (one per line), `valid`, `cost`, `length`, `duplicate_of`, `within_bound`,
  `found_cpu_time`, and `<stage>.<value>` columns.
- tasks: one row per task: domain, problem, files, reference cost.
- metrics: every engine, parser or stage value in long form.
Start with list_experiments and describe_tables. For figures and analysis use
run_python: print the answer (tables with `df.to_string()`), draw with
`plt` (figures are returned and saved), and keep tables for a paper with
`save_table(df, name)` (CSV and LaTeX). Compare variants on the same tasks.
"""


def _cut(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    return text[:OUTPUT_LIMIT] + f"\n... ({len(text) - OUTPUT_LIMIT} more characters)"


def _csv(df: pd.DataFrame, limit: int) -> str:
    shown = f"{len(df)} rows" + (f", first {limit} shown" if len(df) > limit else "")
    return _cut(f"{shown}\n{df.head(limit).to_csv(index=False)}")


def find_experiments(root: Path) -> dict[str, Path]:
    """
    :param root: a folder.
    :return: the resolved experiments under it (folders with an
        ``experiment.yaml`` and a ``lock.json``), by their path relative to it.
    """
    found = {}
    for lock in sorted(root.rglob("lock.json")):
        exp_dir = lock.parent
        if (exp_dir / "experiment.yaml").exists():
            found[exp_dir.relative_to(root).as_posix() or "."] = exp_dir
    return found


def _runs(exp_dir: Path) -> dict[str, int] | str:
    """Runs per outcome, or why there are none."""
    try:
        return Experiment.open(exp_dir).status()
    except UPLabError as error:
        return str(error)


def _tool(method: Callable[..., Any]) -> Callable[..., Any]:
    """The method as a tool: up-lab's errors and bad pandas queries are
    reported to the LLM as tool errors, with their message."""

    @functools.wraps(method)
    def tool(*args: Any, **kwargs: Any) -> Any:
        try:
            return method(*args, **kwargs)
        except (UPLabError, KeyError, NameError, ValueError, SyntaxError) as error:
            raise ToolError(f"{type(error).__name__}: {error}") from error

    return tool


class Lab:
    """The tools of the server, over the experiments under one folder."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def _dir(self, experiment: str) -> Path:
        found = find_experiments(self.root)
        if experiment not in found:
            raise UPLabError(
                f"unknown experiment {experiment!r}; known: {sorted(found)}"
            )
        return found[experiment]

    def list_experiments(self) -> dict[str, dict[str, Any]]:
        """The experiments under the folder, by name: their path, runs per
        outcome and whether their results are collected (which the tables
        need)."""
        return {
            name: {
                "path": str(exp_dir),
                "runs": _runs(exp_dir),
                "collected": (exp_dir / "store").exists(),
            }
            for name, exp_dir in find_experiments(self.root).items()
        }

    def experiment_status(self, experiment: str) -> dict[str, Any]:
        """An experiment's configuration (benchmarks, planners, variants,
        requests, seeds, limits, stages) and the state of every stage."""
        exp = Experiment.open(self._dir(experiment))
        config = exp.config.model_dump(
            mode="json",
            include={"name", "benchmarks", "planners", "variants", "requests"}
            | {"seeds", "limits", "stages"},
        )
        return {"config": config, "runs": exp.status(), "stages": exp.stage_status()}

    def describe_tables(self, experiment: str) -> dict[str, Any]:
        """The rows and columns (type, values present, an example) of the
        runs, plans, tasks and metrics tables of a collected experiment."""
        return {
            name: {
                "rows": len(df),
                "columns": {
                    column: f"{df[column].dtype}, {df[column].count()} values, "
                    f"e.g. {df[column].dropna().head(1).tolist()}"
                    for column in df.columns
                },
            }
            for name, df in tables(self._dir(experiment)).items()
        }

    def get_table(
        self,
        experiment: str,
        table: str,
        columns: list[str] | None = None,
        where: str | None = None,
        limit: int = 100,
    ) -> str:
        """Rows of a table as CSV. `table`: runs, plans, tasks or metrics;
        `columns`: those to keep (all if none); `where`: a pandas query, e.g.
        "domain == 'gripper' and outcome == 'SOLVED'"; `limit`: rows shown."""
        if table not in TABLES:
            raise UPLabError(f"unknown table {table!r}; tables: {list(TABLES)}")
        df = tables(self._dir(experiment))[table]
        if where:
            df = df.query(where)
        return _csv(pd.DataFrame(df[columns] if columns else df), limit)

    def list_queries(self) -> dict[str, str]:
        """The built-in SPARQL queries (for run_sparql as `builtin:<name>`),
        with the first line of each."""
        folder = Path(__file__).parent / "queries"
        return {
            f"builtin:{path.stem}": path.read_text().splitlines()[0].lstrip("# ")
            for path in sorted(folder.glob("*.rq"))
        }

    def run_sparql(self, experiment: str, sparql: str, limit: int = 200) -> str:
        """Runs a SPARQL query (its text, or `builtin:<name>`) on the
        experiment's store and returns the result as CSV. Prefixes `uplab:`
        and the other common ones need no declaration."""
        exp_dir = self._dir(experiment)
        text = load_query(sparql, exp_dir) if sparql.startswith("builtin:") else sparql
        return _csv(query(exp_dir, with_prefixes(text)), limit)

    def run_python(
        self, experiment: str, code: str, timeout: int = 300
    ) -> list[str | Image]:
        """Runs Python on a collected experiment, in a separate process, and
        returns what it prints and the figures it draws. Defined: the tables
        `runs`, `plans`, `tasks`, `metrics` (DataFrames), `pd`, `np`, `plt`,
        `query(sparql)`, `exp_dir` and `save_table(df, name)` (CSV and
        LaTeX). Every open figure is saved as PNG and PDF. The code, figures
        and tables are kept in `<exp-dir>/analysis/<time>/`."""
        exp_dir = self._dir(experiment)
        out_dir = exp_dir / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out_dir.mkdir(parents=True)
        (out_dir / "analysis.py").write_text(code)
        command = [sys.executable, "-m", "up_lab.mcp_runner", str(exp_dir)]
        command += [str(out_dir / "analysis.py"), str(out_dir)]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired:
            return [f"stopped after {timeout} s; the code is in {out_dir}"]
        text = done.stdout + (f"\nerror:\n{done.stderr}" if done.returncode else "")
        figures = sorted(out_dir.glob("figure-*.png"))
        return [_cut(text or "(no output)"), *[Image(path=f) for f in figures]]


def make_server(root: Path) -> MCPServer:
    """:return: the server of the experiments under ``root``."""
    lab = Lab(root)
    server = MCPServer("up-lab", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True)
    for tool in (
        lab.list_experiments,
        lab.experiment_status,
        lab.describe_tables,
        lab.get_table,
        lab.list_queries,
        lab.run_sparql,
    ):
        server.add_tool(_tool(tool), annotations=read_only)
    # it writes its code, figures and tables under analysis/, nothing else
    writes = ToolAnnotations(read_only_hint=False, destructive_hint=False)
    server.add_tool(_tool(lab.run_python), annotations=writes)
    return server


def serve(root: Path) -> None:
    """Serves the experiments under ``root`` over stdio."""
    make_server(root).run("stdio")
