#!/usr/bin/env bash
# One-command Table 9 reproducer.
# Default: GPUs 0 and 1, all 12 datasets, full warmup/runs settings.
#
# Usage:
#   bash scripts/benchmark/run_table9.sh                  # default GPUs 0,1
#   POLYSPLAT_GPUS=2,3 bash scripts/benchmark/run_table9.sh
#   POLYSPLAT_SMOKE=1  bash scripts/benchmark/run_table9.sh   # quick check
#
# All env vars accepted by run_table9.py are forwarded as-is. See the
# docstring at the top of run_table9.py for the complete list, including
# how to retarget data / backend trees on a new machine.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "${HERE}/run_table9.py" "$@"
