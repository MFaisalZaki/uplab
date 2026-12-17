"""``slurm/ledger.json``: which runs went out in which job array."""

import json
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Array:
    """A job array accepted by ``sbatch``."""

    jobname: str
    run_ids: list[str]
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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "arrays": [asdict(array) for array in self.arrays],
            "controller": self.controller,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)

    def add(self, array: Array) -> None:
        """Records an accepted array and saves the ledger."""
        self.arrays.append(array)
        self.save()

    def attempts(self) -> Counter[str]:
        """
        :return: how many times each run was submitted.
        """
        return Counter(r for array in self.arrays for r in array.run_ids)

    def runs_in(self, jobnames: set[str]) -> set[str]:
        """
        :param jobnames: names of job arrays.
        :return: the runs submitted in those arrays.
        """
        return {r for a in self.arrays if a.jobname in jobnames for r in a.run_ids}
