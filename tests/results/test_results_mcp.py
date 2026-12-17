"""The MCP server, called as an MCP client would, on the fixture experiment."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from up_lab.mcp_server import find_experiments, make_server


@pytest.fixture
def lab(exp_copy: Path) -> Path:
    """A folder holding the collected fixture experiment, resolved and built."""
    (exp_copy / "lock.json").write_text("{}")
    lines = []
    for run_json in sorted((exp_copy / "runs").glob("*/run.json")):
        run = json.loads(run_json.read_text())
        line = {"run_id": run["run_id"], "task": run["task"]["id"], "seed": run["seed"]}
        line |= {"variant": run["variant"]["name"], "request": run["request"]["name"]}
        lines.append(json.dumps(line))
    (exp_copy / "runs" / "index.jsonl").write_text("\n".join(lines) + "\n")
    return exp_copy.parent


def call(root: Path, tool: str, **arguments: Any) -> Any:
    result = asyncio.run(make_server(root).call_tool(tool, arguments))
    return result


def text(result: Any) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


def test_finds_resolved_experiments(lab: Path) -> None:
    (lab / "unresolved").mkdir()
    (lab / "unresolved" / "experiment.yaml").write_text("name: x\n")
    assert list(find_experiments(lab)) == ["demo"]
    listed = json.loads(text(call(lab, "list_experiments")))
    assert list(listed) == ["demo"] and listed["demo"]["collected"]
    assert sum(listed["demo"]["runs"].values()) == 8


def test_status_and_tables(lab: Path) -> None:
    status = json.loads(text(call(lab, "experiment_status", experiment="demo")))
    assert [v["name"] for v in status["config"]["variants"]] == ["good", "bad"]
    described = json.loads(text(call(lab, "describe_tables", experiment="demo")))
    assert described["runs"]["rows"] == 8 and "outcome" in described["runs"]["columns"]
    rows = text(
        call(
            lab,
            "get_table",
            experiment="demo",
            table="runs",
            columns=["variant", "outcome"],
            where="outcome == 'ERROR'",
        )
    )
    assert rows.splitlines() == ["1 rows", "variant,outcome", "bad,ERROR"]


def test_errors_reach_the_llm(lab: Path) -> None:
    with pytest.raises(ToolError, match=r"unknown experiment '\.\./elsewhere'"):
        call(lab, "describe_tables", experiment="../elsewhere")
    with pytest.raises(ToolError, match="unknown table"):
        call(lab, "get_table", experiment="demo", table="nope")
    with pytest.raises(ToolError, match="nope"):
        call(lab, "get_table", experiment="demo", table="runs", where="nope > 1")


def test_sparql(lab: Path) -> None:
    assert "builtin:coverage" in json.loads(text(call(lab, "list_queries")))
    found = text(call(lab, "run_sparql", experiment="demo", sparql="builtin:coverage"))
    assert found.splitlines()[1] == "variant,domain,solved,runs"
    count = "SELECT (COUNT(?r) AS ?n) WHERE { ?r a uplab:Run }"
    assert text(call(lab, "run_sparql", experiment="demo", sparql=count)).endswith(
        "n\n8\n"
    )


def test_python_prints_draws_and_saves(lab: Path) -> None:
    code = """
solved = runs.groupby("variant")["outcome"].apply(lambda s: (s == "SOLVED").sum())
print(solved.to_string())
solved.plot.bar()
save_table(solved.reset_index(), "solved")
"""
    result = call(lab, "run_python", experiment="demo", code=code)
    assert not result.is_error
    assert "good    4" in text(result)
    assert [c.type for c in result.content] == ["text", "image"]
    (out_dir,) = (lab / "demo" / "analysis").iterdir()
    names = sorted(p.name for p in out_dir.iterdir())
    assert names == [
        "analysis.py",
        "figure-1.pdf",
        "figure-1.png",
        "solved.csv",
        "solved.tex",
    ]


def test_python_errors_are_returned(lab: Path) -> None:
    result = call(lab, "run_python", experiment="demo", code="print(no_such_name)")
    assert "NameError" in text(result)
