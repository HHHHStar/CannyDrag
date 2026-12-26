#!/usr/bin/env bash
# Run DragBench from any directory. Pass --help for task defaults.
set -euo pipefail

cd "$(dirname "$0")/.."

exec python -u infer/dragbench_cannydrag.py "$@"
