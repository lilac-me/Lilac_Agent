#!/usr/bin/env bash
# Execute only in the isolated GPU job created by the platform controller.
set -euo pipefail
cd /tmp/uni-polar-qualification
export PYTHONPATH="$PWD:$PWD/npu-kernelbench/src"
export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=2 MAX_JOBS=2 TORCH_EXTENSIONS_DIR="$PWD/extension-cache"
python3 -m examples.cuda_operator.judge --op "$UNI_AGENT_OP_NAME"
for n in $(seq 1 90); do test ! -f collected || break; sleep 2; done
