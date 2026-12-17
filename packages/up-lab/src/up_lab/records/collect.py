"""Collection: validate runs, write their JSON-LD records, load the store."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pyoxigraph as ox

from up_lab.postprocess import processors
from up_lab.records.nodes import build_record
from up_lab.records.validation import validate_run
from up_lab.store import experiment_config, graph_iri, open_store

CONTEXT = Path(__file__).parents[1] / "vocab" / "context.jsonld"


def load_records(exp_dir: Path, records: list[Path]) -> None:
    """
    Replaces the records graph of the store with the given records.

    The store is opened here and not in :func:`collect`: the PDDL parser keeps
    tracebacks alive, which would keep the frame of `collect`, hence the
    store and its write lock, alive after it returns.

    :param exp_dir: The experiment directory.
    :param records: The `record.jsonld` files to load.
    """
    graph = graph_iri(experiment_config(exp_dir)["name"])
    store = open_store(exp_dir)
    store.remove_graph(graph)
    for record in records:
        store.bulk_load(path=str(record), format=ox.RdfFormat.JSON_LD, to_graph=graph)
    store.flush()


def _validate(run_dirs: list[Path], jobs: int, postprocess: list[Any]) -> None:
    check = partial(validate_run, postprocess=postprocess)
    if jobs > 1 and len(run_dirs) > 1:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            list(pool.map(check, run_dirs, chunksize=4))
    else:
        for run_dir in run_dirs:
            check(run_dir)


def _stale(run_dir: Path, postprocess: list[Any]) -> bool:
    """Not validated yet, or with other plan processors than configured."""
    path = run_dir / "validation.json"
    if not path.exists():
        return True
    return json.loads(path.read_text()).get("postprocess_config", []) != postprocess


def collect(exp_dir: str | Path, jobs: int = 1) -> int:
    """
    Validates the done runs not validated yet (or processed by other plan
    processors than the experiment lists), writes the `record.jsonld` of
    every done run and reloads the records graph of the store.

    :param exp_dir: The experiment directory.
    :param jobs: The number of validation processes.
    :return: The number of runs loaded into the store.
    """
    exp_dir = Path(exp_dir)
    done = sorted(p.parent for p in exp_dir.glob("runs/*/result.json"))
    postprocess = experiment_config(exp_dir).get("postprocess") or []
    processors(postprocess)  # unknown names fail before any work
    _validate([d for d in done if _stale(d, postprocess)], jobs, postprocess)
    context = json.loads(CONTEXT.read_text())["@context"]
    for run_dir in done:
        record = build_record(run_dir, context)
        (run_dir / "record.jsonld").write_text(json.dumps(record, indent=1) + "\n")
    load_records(exp_dir, [run_dir / "record.jsonld" for run_dir in done])
    return len(done)
