#!/usr/bin/env bash
# Run CPU contracts on an isolated Ray instance using the existing pinned environment.
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
: "${POLAR_ROOT:?Set POLAR_ROOT to the pinned Polar checkout}"
: "${DATASET_ROOT:?Set DATASET_ROOT to the pinned KernelGen checkout}"
train_python="${TRAIN_PYTHON:-python3}"
export PYTHONPATH="$repo_root:$repo_root/verl:$POLAR_ROOT/src${TEST_DEPS:+:$TEST_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
export ASCENDC_KERNELGEN_ROOT="$DATASET_ROOT/rl-seed-task" ASCENDC_POLAR_ROOT="$POLAR_ROOT"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export RAY_ADDRESS=local
export RAY_TMPDIR="${RAY_TMPDIR:-$(mktemp -d /tmp/lilac-core-tests.XXXXXX)}"
cd "$repo_root"
"$train_python" scripts/bootstrap_verl.py --check
"$train_python" -m pytest -p pytest_asyncio.plugin -q tests "$@"
