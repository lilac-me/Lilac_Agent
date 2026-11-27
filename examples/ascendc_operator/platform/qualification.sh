#!/usr/bin/env bash
# Runs in an independently allocated, disposable platform pod, never the training container.
set -eo pipefail
cd /tmp/uni-polar-qualification
root="$PWD"
python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import shutil
Path('deps').mkdir(exist_ok=True)
for name in ('pybind11', 'pydantic', 'pydantic_core', 'annotated_types', 'typing_inspection', 'typing_extensions'):
    spec = find_spec(name)
    if spec is None:
        continue
    if spec.submodule_search_locations:
        shutil.copytree(next(iter(spec.submodule_search_locations)), Path('deps')/name,
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    else:
        shutil.copy2(spec.origin, Path('deps')/Path(spec.origin).name)
PY
export TMPDIR="$root/tmp" HOME="$root/home" WORKSPACE_BASE="$root"
mkdir -p "$HOME" "$TMPDIR" "$root/input" "$root/judge_out"
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
export PYTHONPATH="$root/deps:$root/npu-kernelbench/src"
export ASCENDC_SKILLS_SRC="$root/skills"
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export ASCEND_SETENV="$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_SETENV"
export SOC_VERSION=Ascend910B2 ASCENDC_SOC_VERSION=Ascend910B2
export OPERATOR_PYTHON="$(command -v python3)" AST_CHECK_PYTHON="$(command -v python3)" PY_BIN="$(command -v python3)"
python3 - <<'PY'
import os, re, torch, torch_npu
assert re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', os.environ['UNI_AGENT_OP_NAME'])
assert torch.npu.device_count() == int(os.environ['POLAR_JOB_CARDS'])
for card in range(torch.npu.device_count()):
    assert (torch.ones(1, device=f'npu:{card}') + 1).item() == 2
print('POLAR_NPU_OK', flush=True)
PY
export ASCEND_RT_VISIBLE_DEVICES=0
test "$(sha256sum "${UNI_AGENT_OP_NAME}_impl.tar.gz" | cut -d' ' -f1)" = "$(cat candidate.sha256)"
test ! -e "$root/$UNI_AGENT_OP_NAME"
bash tools/ascendc_eval_pipeline.sh --op_name "$UNI_AGENT_OP_NAME" \
    --impl "$root/${UNI_AGENT_OP_NAME}_impl.tar.gz" --out_dir "$root/judge_out" > "$root/pipeline.log" 2>&1 || pipeline_rc=$?
if test -s "$root/judge_out/metrics.json"; then
    python3 - <<'PY'
import hashlib, json, os
from pathlib import Path
from operator_reward import candidate_reward_from_metrics, is_infra_failure
metrics = json.loads(Path('judge_out/metrics.json').read_text())
sha = hashlib.sha256(Path(os.environ['UNI_AGENT_OP_NAME'] + '_impl.tar.gz').read_bytes()).hexdigest()
if metrics.get('evaluated_candidate_sha256') != sha:
    raise ValueError('Judge candidate digest differs from the submitted archive')
result = {'candidate_sha256':sha,'seed':int(os.environ['UNI_AGENT_WORKLOAD_SEED']),
          'task_sha256':os.environ['UNI_AGENT_TASK_SHA256'], 'metrics':metrics,
          'infrastructure_failure':is_infra_failure(metrics),
          'ladder_reward':candidate_reward_from_metrics(metrics, 'correctness_banded')}
Path('judge_out/qualification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print('POLAR_QUALIFICATION_READY', flush=True)
PY
else
    tail -25 "$root/pipeline.log"
    exit "${pipeline_rc:-75}"
fi
for n in $(seq 1 90); do test ! -f "$root/collected" || break; sleep 2; done
