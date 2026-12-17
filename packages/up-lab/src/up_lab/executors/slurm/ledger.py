"""``slurm/ledger.json``: which items of which stage went out in which job array."""

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from up_lab_worker.files import write_json

Key = tuple[str, str]
"""(stage name, item)."""


def task_ids(job_id: str, size: int) -> list[str]:
    """
    :param job_id: the id ``sbatch`` gave an array (submitit submits a lone
        job for a single item).
    :param size: its number of items.
    :return: the ids of its tasks, in item order.
    """
    return [job_id] if size == 1 else [f"{job_id}_{i}" for i in range(size)]


@dataclass
class Array:
    """A job array accepted by ``sbatch``: one item of one stage per index."""

    job_id: str
    stage: str
    items: list[str]
    submitted_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


@dataclass
class Ledger:
    """The arrays submitted for an experiment and the last controller job."""

    path: Path
    arrays: list[Array] = field(default_factory=list)
    controller: str | None = None

    @classmethod
    def load(cls, exp_dir: Path) -> "Ledger":
        """
        :param exp_dir: the experiment directory.
        :return: its ledger, empty if none was written yet.
        """
        path = exp_dir / "slurm" / "ledger.json"
        if not path.exists():
            return cls(path)
        data = json.loads(path.read_text())
        arrays = [Array(**array) for array in data.get("arrays", [])]
        return cls(path, arrays, data.get("controller"))

    def save(self) -> None:
        """Writes the ledger atomically."""
        data = {
            "arrays": [asdict(array) for array in self.arrays],
            "controller": self.controller,
        }
        write_json(self.path, data)

    def add(self, array: Array) -> None:
        """Records an accepted array and saves the ledger."""
        self.arrays.append(array)
        self.save()

    def attempts(self) -> Counter[Key]:
        """
        :return: how many times each item of each stage was submitted.
        """
        return Counter((a.stage, item) for a in self.arrays for item in a.items)

    def tasks(self) -> dict[str, Key]:
        """
        :return: the id of every array task submitted, with its item.
        """
        tasks: dict[str, Key] = {}
        for a in self.arrays:
            ids = task_ids(a.job_id, len(a.items))
            tasks.update(zip(ids, ((a.stage, i) for i in a.items), strict=True))
        return tasks
