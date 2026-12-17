"""Built-in layout detectors: find the tasks of a benchmark root by its files."""

import os
import re
from pathlib import Path
from typing import Any

from up_lab.model import RawTask

PDDL_SUFFIXES = (".pddl", ".hddl")
_DOMAIN_AFFIX = re.compile(r"^domain[-_]|[-_]domain$", re.IGNORECASE)


def natural(text: str) -> list[Any]:
    """
    :return: a sort key ordering ``p2`` before ``p10``.
    """
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def _domain_name(root: Path, directory: Path) -> str:
    return directory.relative_to(root).as_posix() if directory != root else root.name


def _own_domain(stem: str, prefixes: dict[str, str]) -> str | None:
    """
    ``p01-domain`` and ``domain_p01`` are the domains of the problems
    ``p01``, ``p01-<name>`` and ``p01_<name>``; the longest prefix wins.
    """
    if stem in prefixes:
        return prefixes[stem]
    for prefix, file in sorted(prefixes.items(), key=lambda item: -len(item[0])):
        if stem.startswith((f"{prefix}-", f"{prefix}_")):
            return file
    return None


def _shared_domain(names: dict[str, str], domains: dict[str, str]) -> str | None:
    """``domain.pddl``, or else the directory's only domain file."""
    only = next(iter(domains.values())) if len(domains) == 1 else None
    return names.get("domain") or only


def _domain_prefixes(domains: dict[str, str]) -> dict[str, str]:
    """``p01-domain`` and ``domain_p01`` by their problem prefix ``p01``."""
    prefixes = {_DOMAIN_AFFIX.sub("", d): f for d, f in domains.items()}
    prefixes.pop("", None)
    return prefixes


def _directory_tasks(root: Path, directory: Path, files: list[str]) -> list[RawTask]:
    """The PDDL/HDDL tasks of one directory."""
    names = {Path(f).stem: f for f in files if f.endswith(PDDL_SUFFIXES)}
    domains = {stem: f for stem, f in names.items() if "domain" in stem.lower()}
    shared, prefixes = _shared_domain(names, domains), _domain_prefixes(domains)
    rel = directory.relative_to(root)
    tasks = []
    for stem in sorted(set(names) - set(domains), key=natural):
        domain_file = _own_domain(stem, prefixes) or shared
        if domain_file is not None:
            tasks.append(
                {
                    "domain": _domain_name(root, directory),
                    "problem": stem,
                    "format": "pddl",
                    "domain_file": (rel / domain_file).as_posix(),
                    "problem_file": (rel / names[stem]).as_posix(),
                }
            )
    return tasks


def pddl_layout(root: Path) -> list[RawTask] | None:
    """
    Directories holding PDDL/HDDL domain and problem files: either one domain
    file for all problems, or one per problem (``pNN-domain``, ``domain_pNN``,
    also for a problem named ``pNN-<anything>``).

    :param root: the benchmark root.
    :return: raw tasks, or ``None`` when no directory matches.
    """
    tasks = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        tasks += _directory_tasks(root, Path(current), files)
    return tasks or None


def anml_layout(root: Path) -> list[RawTask] | None:
    """
    Every ``*.anml`` file is a task; its directory is the domain.

    :param root: the benchmark root.
    :return: raw tasks, or ``None`` when there is no ANML file.
    """
    paths = sorted(root.rglob("*.anml"), key=lambda p: natural(str(p)))
    tasks: list[RawTask] = [
        {
            "domain": _domain_name(root, path.parent),
            "problem": path.stem,
            "format": "anml",
            "problem_file": path.relative_to(root).as_posix(),
        }
        for path in paths
    ]
    return tasks or None
