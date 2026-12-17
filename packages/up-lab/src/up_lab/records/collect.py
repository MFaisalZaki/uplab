"""Collection: write the JSON-LD records of the done runs, load the store."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyoxigraph as ox

from up_lab.config import load_config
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


def _validate(run_dirs: list[Path], jobs: int) -> None:
    if jobs > 1 and len(run_dirs) > 1:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            list(pool.map(validate_run, run_dirs, chunksize=4))
    else:
        for run_dir in run_dirs:
            validate_run(run_dir)


def stage_hashes(exp_dir: Path) -> dict[str, str]:
    """:return: the configured stages of the experiment and their hashes."""
    from up_lab.stages import stage_hashes as hashes

    return hashes(load_config(exp_dir / "experiment.yaml"))


def collect(exp_dir: str | Path, jobs: int = 1) -> int:
    """
    Validates the done runs the ``validate`` stage has not validated, writes
    the `record.jsonld` of every done run, with the values of the stages,
    and reloads the records graph of the store.

    :param exp_dir: The experiment directory.
    :param jobs: The number of validation processes.
    :return: The number of runs loaded into the store.
    """
    exp_dir = Path(exp_dir)
    done = sorted(p.parent for p in exp_dir.glob("runs/*/result.json"))
    _validate([d for d in done if not (d / "validation.json").exists()], jobs)
    context = json.loads(CONTEXT.read_text())["@context"]
    hashes = stage_hashes(exp_dir)
    for run_dir in done:
        record = build_record(run_dir, context, hashes)
        (run_dir / "record.jsonld").write_text(json.dumps(record, indent=1) + "\n")
    load_records(exp_dir, [run_dir / "record.jsonld" for run_dir in done])
    return len(done)
