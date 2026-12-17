"""Writing the JSON files of a run so that readers never see half of one."""

import json
import os
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """
    Writes ``data`` as JSON to ``path`` atomically: to a temporary file next
    to it, then renamed over it, so the file appears only when complete.

    :param path: the file to write; its directory is created if needed.
    :param data: the data; values JSON does not know are written with ``str``.
    :param indent: the indentation of the JSON text.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=indent, default=str) + "\n", "utf-8")
    os.replace(tmp, path)
