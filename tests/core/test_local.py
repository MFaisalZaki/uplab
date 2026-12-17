import json
from collections.abc import Callable
from typing import Any

from up_lab import build
from up_lab.executors.local import run_local
from up_lab.experiment import Experiment

STUB = """#!/bin/bash
dir="$(dirname "$(readlink -f "$0")")"
echo '{"status": "SOLVED"}' > "$dir/result.json"
"""
BROKEN = "#!/bin/bash\necho no worker here >&2\nexit 3\n"


def test_local_executor_runs_pending_runs(
    make_exp: Callable[..., Any], capsys: Any
) -> None:
    exp_dir, config = make_exp(executor={"kind": "local", "workers": 3})
    ids = build.build(exp_dir, config)
    runs = exp_dir / "runs"
    for run_id in ids:
        (runs / run_id / "run.sh").write_text(STUB)
    (runs / ids[0] / "result.json").write_text('{"status": "TIMEOUT"}')  # done: skipped
    (runs / ids[1] / "run.sh").write_text(BROKEN)

    run_local(exp_dir, config)

    out = capsys.readouterr().out
    assert "plan                 5 done, 1 lost" in out  # ids[0] was done before
    assert "validate             5 done, 1 skipped" in out  # nothing to validate
    assert (
        json.loads((runs / ids[0] / "result.json").read_text())["status"] == "TIMEOUT"
    )
    assert (runs / ids[1] / "plan.log").read_text() == "no worker here\n"
    assert all((runs / i / "validation.json").exists() for i in ids if i != ids[1])
    assert build.pending(exp_dir) == [ids[1]]
    experiment = Experiment(config, exp_dir)
    assert experiment.status() == {"TIMEOUT": 1, "PENDING": 1, "SOLVED": 4}
