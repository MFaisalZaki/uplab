"""The tasks of a fetched benchmark source: discover, select, describe."""

import hashlib
from collections import Counter
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import yaml

from up_lab.config import BenchmarkConfig, UPLabError
from up_lab.model import BenchmarkLock, RawTask, Task
from up_lab.plugins import hook

MANIFEST = "uplab-benchmark.yaml"
TASK_FILES = ("domain_file", "problem_file")


def _from_manifest(manifest: Path) -> list[RawTask]:
    try:
        return list(yaml.safe_load(manifest.read_text())["tasks"])
    except (OSError, yaml.YAMLError, KeyError, TypeError) as error:
        raise UPLabError(f"invalid manifest {manifest}: {error!r}") from error


def _detectors(benchmark: BenchmarkConfig) -> dict[str, Any]:
    layouts = hook("uplab_benchmark_layouts")
    if benchmark.layout == "auto":
        return layouts
    if benchmark.layout not in layouts:
        raise UPLabError(
            f"benchmark {benchmark.name}: unknown layout {benchmark.layout!r}"
            f" (known: {sorted(layouts)})"
        )
    return {benchmark.layout: layouts[benchmark.layout]}


def raw_tasks(benchmark: BenchmarkConfig, root: Path) -> list[RawTask]:
    """
    :param benchmark: the benchmark source.
    :param root: its root directory.
    :return: the tasks of its manifest, or else of the first layout that
        finds any.
    """
    manifest = Path(benchmark.manifest) if benchmark.manifest else root / MANIFEST
    if benchmark.manifest or manifest.is_file():
        return _from_manifest(manifest)
    for detect in _detectors(benchmark).values():
        tasks = detect(root)
        if tasks:
            return list(tasks)
    raise UPLabError(f"benchmark {benchmark.name}: no tasks found in {root}")


def _key(benchmark: BenchmarkConfig, raw: RawTask) -> tuple[str, str]:
    try:
        return str(raw["domain"]), str(raw["problem"])
    except (KeyError, TypeError) as error:
        raise UPLabError(f"benchmark {benchmark.name}: bad task {raw!r}") from error


def _matches(benchmark: BenchmarkConfig, key: str) -> bool:
    """Whether ``include`` keeps a ``domain/problem`` and ``exclude`` doesn't."""
    included = not benchmark.include or any(fnmatch(key, p) for p in benchmark.include)
    return included and not any(fnmatch(key, p) for p in benchmark.exclude)


def _selected(
    benchmark: BenchmarkConfig, raws: list[RawTask]
) -> Iterator[tuple[str, RawTask]]:
    """The tasks ``include``, ``exclude`` and ``max_per_domain`` keep."""
    per_domain: Counter[str] = Counter()
    for raw in raws:
        domain, problem = _key(benchmark, raw)
        key = f"{domain}/{problem}"
        if not _matches(benchmark, key):
            continue
        per_domain[domain] += 1
        if benchmark.max_per_domain and per_domain[domain] > benchmark.max_per_domain:
            continue
        yield key, raw


def _attributes(benchmark: BenchmarkConfig, key: str, raw: RawTask) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    for pattern, values in benchmark.attributes.items():
        if fnmatch(key, pattern):
            attributes.update(values)
    attributes.update(raw.get("attributes") or {})  # the manifest has the last word
    return attributes


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise UPLabError(f"cannot read task file {path}: {error}") from error


def _files(root: Path, raw: RawTask) -> dict[str, str | None]:
    """The task's files, absolute."""
    return {
        k: str((root / raw[k]).resolve()) if raw.get(k) else None for k in TASK_FILES
    }


def _task(
    benchmark: BenchmarkConfig, lock: BenchmarkLock, root: Path, key: str, raw: RawTask
) -> Task:
    fmt = raw.get("format", "pddl")
    files = _files(root, raw)
    task: Task = {
        "id": f"{benchmark.name}/{key}",
        "source": benchmark.name,
        "source_rev": lock.get("commit"),
        "domain": str(raw["domain"]),
        "problem": str(raw["problem"]),
        "format": fmt,
        "domain_file": files["domain_file"],
        "problem_file": files["problem_file"],
        "files_sha256": {k: _sha256(Path(f)) for k, f in files.items() if f},
        "factory": raw.get("factory"),
        "factory_args": raw.get("factory_args") or {},
        "python_path": str(root.resolve()) if fmt == "python" else None,
        "reference_cost": raw.get("reference_cost"),
        "tags": list(raw.get("tags") or []),
        "attributes": _attributes(benchmark, key, raw),
    }
    soft = benchmark.oversubscription
    if soft:
        task["oversubscription"] = {"first": soft.first, "step": soft.step}
    return task


def find_tasks(benchmark: BenchmarkConfig, lock: BenchmarkLock) -> list[Task]:
    """
    Lists the selected tasks of a fetched benchmark source.

    :param benchmark: the benchmark source.
    :param lock: its ``lock.json`` entry, as returned by ``fetch``.
    :return: the tasks exactly as in ``run.json``.
    """
    root = Path(lock["path"]) / (benchmark.subdir or "")
    if not root.is_dir():
        raise UPLabError(f"benchmark {benchmark.name}: {root} is not a directory")
    raws = raw_tasks(benchmark, root)
    return [
        _task(benchmark, lock, root, k, raw) for k, raw in _selected(benchmark, raws)
    ]
