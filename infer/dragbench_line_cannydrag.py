"""Run CannyDrag on DragBench-Line using the shared benchmark runner."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer.dragbench_cannydrag import run

if __name__ == "__main__":
    run("line")
