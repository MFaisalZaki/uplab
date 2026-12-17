"""The Slurm executor against fake ``sbatch``/``sacct``/``scontrol``."""

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from submitit.core.utils import DelayedSubmission

from up_lab import build
from up_lab.config import UPLabError
from up_lab.executors.slurm import controller as controller_module
from up_lab.executors.slurm import run_slurm
from up_lab.executors.slurm.ledger import Ledger
from up_lab.executors.slurm.pilot import max_array_size, sbatch_options
from up_lab.executors.slurm.stopped import record_stop
from up_lab.stages import Layout

SBATCH = """#!/bin/bash
# Accepts "limit" submissions, then refuses like a full queue.
n=$(cat "$FAKE_SLURM/count" 2>/dev/null || echo 0)
limit=$(cat "$FAKE_SLURM/limit" 2>/dev/null || echo 999)
if [ "$n" -ge "$limit" ]; then
  echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2
  exit 1
fi
n=$((n + 1))
echo "$n" > "$FAKE_SLURM/count"
id=$((100 + n))
cp "${@: -1}" "$FAKE_SLURM/job_$id.sh"
echo "$id" >> "$FAKE_SLURM/live"
echo "Submitted batch job $id"
"""
SACCT = """#!/bin/bash
# Jobs listed in "live" are RUNNING (every array task too), the others COMPLETED,
# except the array tasks listed in "states".
echo "JobID|State|NodeList"
while [ $# -gt 0 ]; do
  if [ "$1" = "-j" ]; then
    id="$2"; shift
    if grep -qx "$id" "$FAKE_SLURM/live" 2>/dev/null; then state=RUNNING
    else state=COMPLETED; fi
    echo "$id|$state|n1"
    echo "${id}_[0-999]|$state|n1"
    # array tasks given another state in "states" ("101_0|TIMEOUT")
    grep "^${id}_" "$FAKE_SLURM/states" 2>/dev/null | sed 's/$/|n1/'
  fi
  shift
done
"""
STUBS = {
    "sbatch": SBATCH,
    "sacct": SACCT,
    "scontrol": '#!/bin/bash\necho "MaxArraySize            = 4"\n',
    "srun": "#!/bin/bash\nexit 0\n",  # submitit checks that it exists
}


class Cluster:
    """What the fake Slurm commands recorded."""

    def __init__(self, root: Path, exp_dir: Path) -> None:
        self.root, self.exp_dir = root, exp_dir

    def script(self, job_id: int) -> str:
        return (self.root / f"job_{job_id}.sh").read_text()

    def flag(self, job_id: int, name: str) -> Any:
        pattern = rf"^#SBATCH .*--{name}=(\S+)"
        match = re.search(pattern, self.script(job_id), re.MULTILINE)
        return match.group(1) if match else None

    def calls(self, job_id: int) -> list[Any]:
        """The calls submitit pickled for the job's tasks, in item order."""
        jobs = self.exp_dir / "slurm" / "jobs"
        paths = sorted(
            jobs.glob(f"{job_id}*/*_submitted.pkl"),
            key=lambda p: int(p.parent.name.partition("_")[2] or 0),
        )
        return [DelayedSubmission.load(path) for path in paths]

    def args(self, job_id: int) -> list[str]:
        return [call.args[0] for call in self.calls(job_id)]

    def jobs(self) -> list[int]:
        return sorted(int(p.stem[4:]) for p in self.root.glob("job_*.sh"))

    def controller(self) -> Any:
        """The controller's pickled call."""
        job_id = Ledger.load(self.exp_dir).controller
        assert job_id is not None
        (call,) = self.calls(int(job_id))
        return call.function

    def set(self, name: str, value: Any) -> None:
        (self.root / name).write_text(f"{value}\n")

    def arrays(self) -> list[tuple[int, int]]:
        ledger = Ledger.load(self.exp_dir)
        return [(int(a.job_id), len(a.items)) for a in ledger.arrays]


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: Any, make_exp: Callable[..., Any]) -> Any:
    """Returns ``start(**slurm options) -> (Cluster, exp_dir, config, run ids)``."""
    bin_dir, root = tmp_path / "bin", tmp_path / "fake-slurm"
    bin_dir.mkdir()
    root.mkdir()
    for name, text in STUBS.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.setenv("FAKE_SLURM", str(root))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("UPLAB_SLURM_CONTROLLER", raising=False)

    def start(**slurm: Any) -> Any:
        exp_dir, config = make_exp(  # 6 runs, the last one already done
            executor={"kind": "slurm", "slurm": {"array_parallelism": 2, **slurm}},
            benchmarks=[{"name": "b", "source": str(tmp_path / "bench")}],
            requests=[{"name": "sat"}],
        )
        ids = build.build(exp_dir, config)
        finish(exp_dir, ids[-1:])
        return Cluster(root, exp_dir), exp_dir, config, ids[:-1]

    return start


def test_max_array_size_from_scontrol(cluster: Any, monkeypatch: Any) -> None:
    assert max_array_size() == 3
    monkeypatch.setenv("PATH", "/nonexistent")
    assert max_array_size() == 1000


def finish(exp_dir: Path, run_ids: list[str], validated: bool = True) -> None:
    """The runs end; with `validated`, their validation is done too."""
    for run_id in run_ids:
        (exp_dir / "runs" / run_id / "result.json").write_text("{}")
        if validated:
            (exp_dir / "runs" / run_id / "validation.json").write_text("{}")


@pytest.fixture
def controller(monkeypatch: Any) -> Any:
    """Makes `run_slurm` the controller; returns `(steps, collected)`.

    Each `time.sleep` of the loop pops and calls the next step.
    """
    steps: list[Callable[[], None]] = []
    collected: list[Path] = []
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds
        assert steps, "the controller loop did not end"
        steps.pop(0)()

    monkeypatch.setenv("UPLAB_SLURM_CONTROLLER", "1")
    monkeypatch.setattr(controller_module.time, "sleep", sleep)
    monkeypatch.setattr(controller_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr("up_lab.records.collect", collected.append)
    return steps, collected


def test_run_queues_one_controller_job(cluster: Any, capsys: Any) -> None:
    fake, exp_dir, config, ids = cluster(partition="cpu", controller_time=90)
    run_slurm(exp_dir, config)

    assert fake.jobs() == [101] and fake.arrays() == []
    assert fake.flag(101, "array") is None and "srun" not in fake.script(101)
    assert fake.flag(101, "time") == "90" and fake.flag(101, "partition") == "cpu"
    command = fake.controller()
    assert command.env == {"UPLAB_SLURM_CONTROLLER": "1"}
    assert command.argv[1:] == ("-m", "up_lab.cli", "run", str(exp_dir))

    run_slurm(exp_dir, config)  # the controller is queued: nothing to do
    assert fake.jobs() == [101]
    assert "already queued" in capsys.readouterr().out

    fake.set("live", "")
    finish(exp_dir, ids)
    run_slurm(exp_dir, config)  # no pending run: nothing to do
    assert fake.jobs() == [101]


def test_controller_refused(cluster: Any, capsys: Any) -> None:
    fake, exp_dir, config, _ids = cluster()
    fake.set("limit", 0)
    run_slurm(exp_dir, config)
    out = capsys.readouterr().out
    assert "Could not queue the controller job" in out
    assert f"UPLAB_SLURM_CONTROLLER=1 uplab run {exp_dir}" in out
    assert Ledger.load(exp_dir).controller is None


def test_controller_submits_independent_arrays(cluster: Any, controller: Any) -> None:
    steps, collected = controller
    fake, exp_dir, config, ids = cluster(sbatch_args=["--nice=5"])

    def arrays_end() -> None:
        assert collected == []
        finish(exp_dir, ids)
        fake.set("live", "")

    steps.append(arrays_end)
    run_slurm(exp_dir, config)

    assert fake.jobs() == [101, 102]  # arrays of 3 and 2 runs, nothing else
    assert fake.arrays() == [(101, 3), (102, 2)]
    ledger = Ledger.load(exp_dir)
    assert [r for a in ledger.arrays for r in a.items] == ids
    assert {a.stage for a in ledger.arrays} == {"plan"}
    assert fake.flag(101, "array") == "0-2%2" and fake.flag(102, "array") == "0-1%2"
    assert fake.flag(101, "dependency") is None
    # Slurm limits are the run limits (300 s, 4096 MB, 1 core) plus headroom.
    assert fake.flag(101, "time") == "15" and fake.flag(101, "mem") == "5120M"
    assert fake.flag(101, "cpus-per-task") == "1" and fake.flag(101, "nice") == "5"
    # One run id per array index, the argument of the task's pickled call.
    assert fake.args(101) == ids[:3] and fake.args(102) == ids[3:]
    assert collected == [exp_dir] and steps == []
    assert not list((exp_dir / "slurm").glob("*.tmp"))


def test_task_executes_the_run(cluster: Any, controller: Any, monkeypatch: Any) -> None:
    steps, _ = controller
    fake, exp_dir, config, ids = cluster()
    steps.append(lambda: (finish(exp_dir, ids), fake.set("live", "")))
    run_slurm(exp_dir, config)
    (call, *_rest) = fake.calls(101)
    executed: list[list[str]] = []
    monkeypatch.setattr(
        "subprocess.run",
        lambda argv, **kwargs: executed.append(argv) or SimpleNamespace(returncode=0),
    )
    call.result()  # what submitit runs on the compute node
    assert executed == [[str(exp_dir / "runs" / ids[0] / "run.sh")]]


def test_controller_refills_when_sbatch_accepts_again(
    cluster: Any, controller: Any, capsys: Any
) -> None:
    steps, collected = controller
    fake, exp_dir, config, ids = cluster()
    fake.set("limit", 1)

    def still_full() -> None:
        assert fake.arrays() == [(101, 3)]

    def room_again() -> None:
        fake.set("limit", 999)

    def all_end() -> None:
        assert fake.arrays() == [(101, 3), (102, 2)]
        assert Ledger.load(exp_dir).arrays[1].items == ids[3:]
        finish(exp_dir, ids)
        fake.set("live", "")

    steps.extend([still_full, room_again, all_end])
    run_slurm(exp_dir, config)
    assert "sbatch refused" in capsys.readouterr().out
    assert fake.jobs() == [101, 102] and collected == [exp_dir]


def test_max_queued_and_lost_runs(cluster: Any, controller: Any, capsys: Any) -> None:
    steps, collected = controller
    fake, exp_dir, config, ids = cluster(max_queued=4, max_array_size=3)

    def first_batch_ends() -> None:
        assert fake.arrays() == [(101, 3), (102, 1)]  # max_queued = 4
        finish(exp_dir, ids[1:4])  # ids[0] was killed by the scheduler
        fake.set("live", "")

    def second_batch_ends() -> None:
        assert fake.arrays()[2:] == [(103, 2)]
        assert Ledger.load(exp_dir).arrays[2].items == [ids[0], ids[4]]
        finish(exp_dir, ids[4:])
        fake.set("live", "")

    steps.extend([first_batch_ends, second_batch_ends])
    run_slurm(exp_dir, config)

    # ids[0] was submitted twice (max_submissions) and is given up; its
    # validation is skipped.
    assert fake.jobs() == [101, 102, 103] and collected == [exp_dir]
    out = capsys.readouterr().out
    assert "1 items left no output after 2 submissions" in out
    assert "plan                 5 done, 1 lost" in out
    assert "validate             5 done, 1 skipped" in out


def test_controller_resubmits_itself_before_its_time_limit(
    cluster: Any, controller: Any, monkeypatch: Any
) -> None:
    steps, collected = controller
    fake, exp_dir, config, _ids = cluster(controller_time=20, poll_interval=600)
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "4000")
    steps.append(lambda: None)  # one sleep of 600 s reaches the deadline
    run_slurm(exp_dir, config)

    # The controller's own Slurm settings must not reach the jobs it submits.
    assert not [n for n in os.environ if n.startswith("SLURM_")]
    assert "srun" not in fake.script(101) and "srun" not in fake.script(102)

    assert fake.jobs() == [101, 102, 103] and collected == []
    assert Ledger.load(exp_dir).controller == "103"
    assert fake.controller().env == {"UPLAB_SLURM_CONTROLLER": "1"}


def test_without_slurm(cluster: Any, monkeypatch: Any) -> None:
    _fake, exp_dir, config, _ids = cluster()
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(UPLabError, match="sbatch"):
        run_slurm(exp_dir, config)


def test_partition_qos_and_account_on_every_job(cluster: Any, controller: Any) -> None:
    steps, _collected = controller
    options = {"partition": "cpu", "qos": "normal", "account": "proj"}
    fake, exp_dir, config, ids = cluster(**options)

    def arrays_end() -> None:
        finish(exp_dir, ids)
        fake.set("live", "")

    steps.append(arrays_end)
    run_slurm(exp_dir, config)  # as the controller: arrays 101 and 102
    (exp_dir / "runs" / ids[0] / "result.json").unlink()
    os.environ.pop("UPLAB_SLURM_CONTROLLER")
    run_slurm(exp_dir, config)  # from the login node: controller job 103
    assert fake.jobs() == [101, 102, 103]
    for job in fake.jobs():
        assert {name: fake.flag(job, name) for name in options} == options


def _write_outputs(
    exp_dir: Path, stage: str, items: list[str], group: bool = False
) -> None:
    spec = json.loads((exp_dir / "stages" / stage / "stage.json").read_text())
    for item in items:
        output = {"hash": spec["hash"], "status": "done", "run": {}, "plans": {}}
        if group:
            path = exp_dir / "stages" / stage / "groups" / f"{item}.json"
        else:
            path = exp_dir / "runs" / item / "stages" / stage / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output))


def test_controller_runs_every_stage_as_arrays(
    cluster: Any, controller: Any, make_exp: Callable[..., Any], tmp_path: Path
) -> None:
    steps, collected = controller
    fake, exp_dir, config, _ids = cluster()
    stages = [
        {
            "name": "score",
            "function": "m:f",
            "limits": {"time": 120, "memory_mb": 1000},
        },
        {"name": "cmp", "function": "m:g", "over": "group", "after": ["score"]},
    ]
    exp_dir, config = make_exp(
        executor={"kind": "slurm", "slurm": {"array_parallelism": 2}},
        benchmarks=[{"name": "b", "source": str(tmp_path / "bench")}],
        requests=[{"name": "sat"}],
        stages=stages,
    )
    every = build.build(exp_dir, config)
    for run_id in every:  # cluster() finished one of them: start afresh
        for name in ("result.json", "validation.json"):
            (exp_dir / "runs" / run_id / name).unlink(missing_ok=True)
    groups = sorted(Layout.read(exp_dir).groups)

    def plans_end() -> None:
        assert [(int(a.job_id), a.stage) for a in Ledger.load(exp_dir).arrays] == [
            (101, "plan"),
            (102, "plan"),
        ]
        finish(exp_dir, every, validated=False)
        fake.set("live", "")

    def validations_end() -> None:
        assert fake.arrays()[2:] == [(103, 3), (104, 3)]
        # validate: its own limits (1800 s), up-lab's Python on the run directory
        assert fake.flag(103, "time") == "30" and fake.flag(103, "mem") == "4096M"
        finish(exp_dir, every)
        fake.set("live", "")

    def scores_end() -> None:
        ledger = Ledger.load(exp_dir)
        assert [a.stage for a in ledger.arrays[4:]] == ["score", "score"]
        assert fake.flag(105, "time") == "2" and fake.flag(105, "mem") == "1000M"
        assert fake.args(105) == every[:3]
        argv = fake.calls(105)[0].function.argv
        assert argv[1:3] == ("-m", "up_lab_worker.stage")
        assert argv[3] == str(exp_dir / "stages" / "score" / "stage.json")
        _write_outputs(exp_dir, "score", every)
        fake.set("live", "")

    def groups_end() -> None:
        ledger = Ledger.load(exp_dir)
        assert [a.stage for a in ledger.arrays[6:]] == ["cmp", "cmp"]
        assert sorted(i for a in ledger.arrays[6:] for i in a.items) == groups
        _write_outputs(exp_dir, "cmp", groups, group=True)
        fake.set("live", "")

    steps.extend([plans_end, validations_end, scores_end, groups_end])
    run_slurm(exp_dir, config)
    assert collected == [exp_dir] and steps == []
    assert len(fake.jobs()) == 8


def test_sbatch_args_become_submitit_parameters() -> None:
    options = sbatch_options(["--constraint=avx2", "--exclusive", "--nice=5"])
    assert options == {"constraint": "avx2", "exclusive": True, "nice": "5"}


def test_controller_records_runs_slurm_stopped(cluster: Any, controller: Any) -> None:
    steps, collected = controller
    fake, exp_dir, config, ids = cluster()
    killed = {"status": "ERROR", "error": "return code -9", "plans": {"count": 1}}

    def arrays_end() -> None:
        # Slurm stops the first run at its time limit (no result.json) and
        # the second at its memory limit (the worker saw its planner killed)
        (exp_dir / "runs" / ids[1] / "result.json").write_text(json.dumps(killed))
        finish(exp_dir, ids[2:])
        for run_id in ids[:2]:
            (exp_dir / "runs" / run_id / "validation.json").write_text("{}")
        fake.set("states", "101_0|TIMEOUT\n101_1|OUT_OF_MEMORY")
        fake.set("live", "")

    steps.append(arrays_end)
    run_slurm(exp_dir, config)

    def result(run_id: str) -> dict[str, Any]:
        return json.loads((exp_dir / "runs" / run_id / "result.json").read_text())

    assert result(ids[0])["status"] == "TIMEOUT"
    assert result(ids[0])["error"] == "Slurm stopped the task: TIMEOUT"
    assert result(ids[0])["run_id"] == ids[0]
    assert result(ids[1])["status"] == "MEMOUT"
    assert result(ids[1])["plans"] == {"count": 1}  # kept
    assert result(ids[2]) == {}  # ended by itself: untouched
    assert fake.arrays() == [(101, 3), (102, 2)]  # nothing resubmitted
    assert collected == [exp_dir]


def test_stopped_stage_item_fails(tmp_path: Path) -> None:
    spec = {"name": "score", "over": "run", "hash": "h1", "exp_dir": str(tmp_path)}
    (tmp_path / "stages" / "score").mkdir(parents=True)
    (tmp_path / "stages" / "score" / "stage.json").write_text(json.dumps(spec))

    assert not record_stop(tmp_path, "plan", "r1", "COMPLETED")
    assert not record_stop(tmp_path, "validate", "r1", "TIMEOUT")  # retried
    assert not (tmp_path / "runs").exists()

    assert record_stop(tmp_path, "score", "r1", "OUT_OF_MEMORY")
    output = tmp_path / "runs" / "r1" / "stages" / "score" / "result.json"
    found = json.loads(output.read_text())
    assert found["status"] == "failed" and found["hash"] == "h1"
    assert found["error"] == "Slurm stopped the task: OUT_OF_MEMORY"
