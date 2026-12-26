#!/usr/bin/env bash
# Run DragBench-Region from any directory. Pass --help for task defaults.
set -euo pipefail

cd "$(dirname "$0")/.."

exec python -u infer/dragbench_region_cannydrag.py "$@"
