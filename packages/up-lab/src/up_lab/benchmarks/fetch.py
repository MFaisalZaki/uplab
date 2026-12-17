"""Making a benchmark source available locally, pinned to a commit."""

import contextlib
import subprocess
from pathlib import Path

from up_lab.config import BenchmarkConfig, UPLabError, is_url
from up_lab.model import BenchmarkLock


def git(*args: str, cwd: Path | None = None) -> str:
    """
    :param args: the arguments of ``git``.
    :param cwd: the directory to run it in.
    :return: its standard output, stripped.
    """
    try:
        done = subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise UPLabError(f"git {' '.join(args)} failed: {detail.strip()}") from error
    return done.stdout.strip()


def _clean_commit(path: Path) -> str | None:
    """The commit of a local source, or ``None`` outside git or with changes."""
    with contextlib.suppress(UPLabError):
        if not git("status", "--porcelain", "--", ".", cwd=path):
            return git("rev-parse", "HEAD", cwd=path)
    return None


def _checkout(path: Path, rev: str) -> None:
    try:  # a branch name means the remote branch, not a stale local one
        git("checkout", "--detach", f"origin/{rev}", cwd=path)
    except UPLabError:
        git("checkout", "--detach", rev, cwd=path)


def fetch(benchmark: BenchmarkConfig, exp_dir: Path) -> BenchmarkLock:
    """
    Makes a benchmark source available locally. A local path without ``rev``
    is used in place; anything else is cloned into
    ``<exp-dir>/benchmarks/<name>`` and checked out at ``rev``.

    :param benchmark: the benchmark source.
    :param exp_dir: the experiment directory.
    :return: the ``lock.json`` entry.
    """
    if benchmark.rev is None and not is_url(benchmark.source):
        path = Path(benchmark.source)
        if not path.is_dir():
            raise UPLabError(f"benchmark {benchmark.name}: {path} is not a directory")
        commit = _clean_commit(path)
    else:
        path = (exp_dir / "benchmarks" / benchmark.name).resolve()
        if not (path / ".git").exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            git("clone", benchmark.source, str(path))
        elif benchmark.rev is not None:
            git("fetch", "--tags", "origin", cwd=path)
        if benchmark.rev is not None:
            _checkout(path, benchmark.rev)
        commit = git("rev-parse", "HEAD", cwd=path)
    return {
        "source": benchmark.source,
        "rev": benchmark.rev,
        "path": str(path),
        "commit": commit,
    }
