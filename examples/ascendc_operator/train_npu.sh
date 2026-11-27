#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_FILE:?Set TRAIN_FILE to the converted AscendC training split}"
: "${TEST_FILE:?Set TEST_FILE to the converted AscendC evaluation split}"
: "${MODEL_PATH:?Set MODEL_PATH to the training model}"
: "${RUNTIME_ENV:?Set RUNTIME_ENV to the Ray runtime YAML containing UNI_AGENT_POLAR_URL}"
: "${NNODES:?Set NNODES to the number of training nodes}"
: "${NGPUS_PER_NODE:?Set NGPUS_PER_NODE to the number of training NPUs per node}"
cd "$(dirname "$0")/../.."
python3 scripts/bootstrap_verl.py --check >/dev/null
export TASK_CONFIG="${TASK_CONFIG:-examples/ascendc_operator/task_config.yaml}"
export PROJECT_NAME="${PROJECT_NAME:-Uni-Agent-AscendC}"
export CONCURRENCY="${CONCURRENCY:-4}"
export N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT:-8}"
exec bash examples/ascendc_operator/recipe_npu.sh \
    reward.custom_reward_function.path=pkg://uni_agent.tasks.ascendc.reward \
    reward.custom_reward_function.name=score \
    'trainer.logger=["console","tensorboard"]' "$@"
