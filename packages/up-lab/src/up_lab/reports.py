"""Reports: saved queries rendered to tables."""

import subprocess
import sys
from pathlib import Path
from typing import Any

from up_lab.config import UPLabError, select
from up_lab.notebook import write_notebook
from up_lab.plugins import hook
from up_lab.store import experiment_config, load_query, open_store, query

DEFAULT_REPORTS: list[dict[str, Any]] = [
    {"name": "coverage", "query": "builtin:coverage", "render": "csv"},
    {"name": "coverage", "query": "builtin:coverage", "render": "latex"},
    {"name": "scores", "query": "builtin:scores", "render": "csv"},
    {"name": "scores", "query": "builtin:scores", "render": "latex"},
    {"name": "runtimes", "query": "builtin:runtimes", "render": "csv"},
    {"name": "errors", "query": "builtin:errors", "render": "csv"},
]


def export_html(exp_dir: Path) -> Path:
    """
    Exports the notebook of the experiment to `reports/report.html`.

    :param exp_dir: The experiment directory.
    :return: The HTML file.
    """
    output = exp_dir / "reports" / "report.html"
    command = [sys.executable, "-m", "marimo", "export", "html"]
    command += [str(write_notebook(exp_dir)), "-o", str(output), "--force"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0 or not output.exists():
        raise UPLabError(
            "marimo export failed (is the extra up-lab[notebook] installed?):\n"
            + done.stderr[-2000:]
        )
    return output


def _check_renderer(entry: dict[str, Any], renderers: dict[str, Any]) -> None:
    if entry["render"] not in renderers:
        raise UPLabError(
            f"Report {entry['name']}: unknown renderer {entry['render']!r}; "
            f"available: {sorted(renderers)}"
        )


def _wanted(exp_dir: Path, names: list[str] | None) -> list[dict[str, Any]]:
    """The configured reports (the default ones when none is) with these names."""
    configured = experiment_config(exp_dir)["reports"] or DEFAULT_REPORTS
    # Names may repeat (one query, several renderers): select validates them.
    wanted = select({r["name"]: r for r in configured}, names, "reports")
    return [r for r in configured if r["name"] in wanted]


def report(
    exp_dir: str | Path, names: list[str] | None = None, html: bool = False
) -> list[Path]:
    """
    Runs the query of every configured report (the default ones when none is
    configured) and renders it under `<exp-dir>/reports/<name>.<ext>`.

    :param exp_dir: The experiment directory.
    :param names: Produce only the reports with these names.
    :param html: Also export the notebook to `reports/report.html`.
    :return: The written files.
    """
    exp_dir = Path(exp_dir)
    reports = _wanted(exp_dir, names)
    (exp_dir / "reports").mkdir(exist_ok=True)
    renderers = hook("uplab_renderers")
    store = open_store(exp_dir, read_only=True)
    written: list[Path] = []
    for entry in reports:
        _check_renderer(entry, renderers)
        df = query(store, load_query(entry["query"], exp_dir))
        stem = exp_dir / "reports" / entry["name"]
        written += renderers[entry["render"]](df, stem, entry.get("options") or {})
    del store
    if html:
        written.append(export_html(exp_dir))
    return written
