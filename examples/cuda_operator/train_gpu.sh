#!/usr/bin/env bash
set -euo pipefail
: "${TRAIN_FILE:?Set TRAIN_FILE}"
: "${TEST_FILE:?Set TEST_FILE}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${RUNTIME_ENV:?Set RUNTIME_ENV}"
: "${NNODES:?Set NNODES}"
: "${NGPUS_PER_NODE:?Set NGPUS_PER_NODE}"
cd "$(dirname "$0")/../.."
python3 scripts/bootstrap_verl.py --check >/dev/null
export TASK_CONFIG="${TASK_CONFIG:-examples/ascendc_operator/task_config.yaml}"
export PROJECT_NAME="${PROJECT_NAME:-Uni-Agent-CUDA}"
exec bash examples/cuda_operator/recipe_gpu.sh \
    reward.custom_reward_function.path=pkg://uni_agent.tasks.ascendc.reward \
    reward.custom_reward_function.name=score \
    'trainer.logger=["console","tensorboard"]' "$@"
