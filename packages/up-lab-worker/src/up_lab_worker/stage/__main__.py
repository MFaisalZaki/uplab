"""``python -m up_lab_worker.stage STAGE_JSON ITEM``: see :mod:`.runner`."""

import sys

from up_lab_worker.stage.runner import run_stage


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python -m up_lab_worker.stage STAGE_JSON ITEM", file=sys.stderr)
        return 2
    return 0 if run_stage(argv[1], argv[2]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
