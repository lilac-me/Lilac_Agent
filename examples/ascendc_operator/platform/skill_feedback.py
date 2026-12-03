"""Export the skill route produced by the same Polar classifier as the independent job."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from build_job import settings


PIPELINE_SHA = "d17b5f478f3d3ecb860c928216a54dca54aef1461b10bb4bb24d4b79cece6323"


@lru_cache(maxsize=1)
def classifier():
    with tarfile.open(Path(settings()["support_archive"])) as archive:
        script = archive.extractfile("tools/ascendc_eval_pipeline.sh").read()
    if hashlib.sha256(script).hexdigest() != PIPELINE_SHA:
        raise ValueError("Review the classifier when updating the Polar runtime")
    return script.decode().split("<<'CLASSIFY' 2>/dev/null || true\n", 1)[1].split("\nCLASSIFY\n", 1)[0]


def skill_feedback(work, record):
    if settings().get("operator_backend", "ascendc") == "cuda_cpp":
        correct = record["metrics"].get("correctness_ok") is True
        skill = "cuda-performance" if correct else "cuda-debugging"
        return {"guidance": "调用 Skill " + skill + "，读取 judge_out 中的编译、精度及性能证据，再修改 CUDA 源码并 CheckProject。",
                "skills": [skill], "classifier": "cuda_cpp_v1", "next_stage": "optimize" if correct else "repair"}
    with TemporaryDirectory() as tmp:
        metrics = Path(tmp)/"metrics.json"
        metrics.write_text(json.dumps(record["metrics"]))
        error = work/"native-results"/"metrics_error.log"
        if not error.is_file():
            error = Path(tmp)/"metrics_error.log"
            error.write_text(record.get("diagnostics", ""))
        proc = subprocess.run([sys.executable, "-I", "-c", classifier(), str(metrics), str(error),
                               "/opt/workspace/agent_workdir"], check=True, capture_output=True, text=True, timeout=10)
    prefix = "[ascendc-eval] 错误分类: "
    route, = [s[len(prefix):] for s in proc.stdout.splitlines() if s.startswith(prefix)]
    return {"guidance": route, "skills": list(dict.fromkeys(re.findall(r"调用 Skill ([\w-]+)", route))),
            "pipeline_sha256": PIPELINE_SHA}
