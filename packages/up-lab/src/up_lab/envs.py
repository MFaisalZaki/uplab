"""
Environments: one virtual environment per planner and per stage that has
requirements, built with uv when it is installed and with the standard
`venv` and `pip` otherwise. Each gets the worker too.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from up_lab.config import MIN_PYTHON, PlannerConfig, StageConfig, UPLabError
from up_lab.model import PlannerLock

WORKER = "up-lab-worker"
STAMP = "uplab-env.json"

DEFAULT_PYTHON = ">=" + ".".join(map(str, MIN_PYTHON))
"""What ``uv`` is asked for when a planner or stage names no Python."""


def worker_requirement() -> list[str]:
    """
    The pip arguments installing the same ``up-lab-worker`` as the one the
    orchestrator runs with: its local directory or VCS commit when it was
    installed that way, its exact version otherwise.

    :return: arguments for ``uv pip install``.
    """
    dist = metadata.distribution(WORKER)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    url = direct.get("url", "")
    if "dir_info" in direct:
        path = url2pathname(urlparse(url).path)
        return ["--editable", path] if direct["dir_info"].get("editable") else [path]
    if "vcs_info" in direct:
        vcs = direct["vcs_info"]
        requirement = f"{WORKER} @ {vcs['vcs']}+{url}@{vcs['commit_id']}"
        if direct.get("subdirectory"):
            requirement += f"#subdirectory={direct['subdirectory']}"
        return [requirement]
    return [f"{WORKER}=={dist.version}"]


def _run(*command: str) -> str:
    try:
        done = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise UPLabError(f"{' '.join(command)} failed:\n{detail.strip()}") from error
    return done.stdout


def _uv(*args: str) -> str:
    return _run("uv", *args)


def _install(
    name: str, wanted: str | None, env_dir: Path, requirements: list[str]
) -> str:
    """
    Creates the environment and installs the requirements into it.

    :param name: the planner or stage, for error messages.
    :param wanted: the interpreter version, or ``None`` for any supported one
        (3.13 or newer: ``uv`` would otherwise take the first Python it finds,
        which may be too old for the worker).
    :param env_dir: where the environment goes.
    :param requirements: what to install.
    :return: the output of `pip freeze` in the new environment.
    """
    python = str(env_dir / "bin" / "python")
    if shutil.which("uv"):
        _uv("venv", "--python", wanted or DEFAULT_PYTHON, str(env_dir))
        _uv("pip", "install", "--python", python, *requirements)
        return _uv("pip", "freeze", "--python", python)
    base = sys.executable
    if wanted:
        found = shutil.which(f"python{wanted}")
        if found is None:
            raise UPLabError(
                f"'{name}' asks for Python {wanted}: python{wanted} is not on "
                "PATH (uv, when installed, can download it)"
            )
        base = found
    _run(base, "-m", "venv", str(env_dir))
    _run(python, "-m", "pip", "install", "--upgrade", "pip")
    _run(python, "-m", "pip", "install", *requirements)
    return _run(python, "-m", "pip", "freeze", "--all")


def _packages(freeze: str) -> dict[str, str]:
    packages = {}
    for line in freeze.splitlines():
        for separator in ("==", " @ "):
            if separator in line:
                name, version = line.split(separator, 1)
                packages[name.strip()] = version.strip()
                break
    return packages


def _build(
    name: str, source: list[str], wanted: str | None, env_dir: Path, force: bool
) -> PlannerLock:
    """Builds one environment, or keeps the one built from the same inputs."""
    python = env_dir / "bin" / "python"
    worker = worker_requirement()
    inputs = hashlib.sha256(json.dumps([source, wanted, worker]).encode()).hexdigest()
    stamp = env_dir / STAMP
    if not force and stamp.is_file() and python.exists():
        kept: PlannerLock = json.loads(stamp.read_text())
        if kept.get("inputs_sha256") == inputs:
            return kept
    if env_dir.exists():
        shutil.rmtree(env_dir)
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    freeze = _install(name, wanted, env_dir, [*source, *worker])
    entry: PlannerLock = {
        "python": str(python),
        "source": source,
        "freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
        "packages": _packages(freeze),
        "inputs_sha256": inputs,
    }
    stamp.write_text(json.dumps(entry, indent=2))
    return entry


def build_env(
    planner: PlannerConfig, exp_dir: Path, force: bool = False
) -> PlannerLock:
    """
    Creates ``<exp-dir>/envs/<planner>`` and installs the planner and the
    worker into it. An environment built from the same inputs is kept.

    :param planner: the planner to install.
    :param exp_dir: the experiment directory.
    :param force: rebuild even when the inputs are unchanged.
    :return: the ``lock.json`` entry: ``python``, ``source``,
        ``freeze_sha256``, ``packages``, ``inputs_sha256``.
    """
    env_dir = (exp_dir / "envs" / planner.name).resolve()
    return _build(planner.name, planner.source, planner.python, env_dir, force)


def build_stage_env(
    stage: StageConfig, exp_dir: Path, force: bool = False
) -> PlannerLock:
    """
    Creates ``<exp-dir>/envs/stage-<name>`` with the stage's requirements and
    the worker. A stage without requirements runs with up-lab's own Python.

    :param stage: the stage.
    :param exp_dir: the experiment directory.
    :param force: rebuild even when the inputs are unchanged.
    :return: the ``lock.json`` entry, as for a planner.
    """
    if not stage.environment:
        return {
            "python": sys.executable,
            "source": [],
            "freeze_sha256": "",
            "packages": {},
        }
    env_dir = (exp_dir / "envs" / f"stage-{stage.name}").resolve()
    return _build(stage.name, stage.environment, stage.python, env_dir, force)
