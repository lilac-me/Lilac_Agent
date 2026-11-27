"""Prepare a dedicated Uni-Agent topology from Polar's already rendered AscendC topology."""

import argparse
import shlex
from copy import deepcopy
from pathlib import Path

import yaml

from uni_agent.skills import SkillBundle


def bind_topology(original: dict, assets: Path, source_profile: str, skill_bundle: Path | None = None) -> dict:
    topology = deepcopy(original)
    rollout = topology["rollout"]
    profile = rollout["operator_profiles"][source_profile]
    evaluator = profile["evaluator"]
    grading = evaluator["config"]
    if (evaluator["strategy"] != "operator_judge" or evaluator.get("refresh_runtime") is not True
        or grading.get("reward_scheme") != "correctness_banded"
        or "ascendc_eval_pipeline.sh" not in grading.get("judge_command", "")
        or not any(path.endswith(".best.tar.gz") for path in grading.get("submission_candidates", []))):
        raise ValueError("Expected the AscendC tarball profile with best-candidate selection and a fresh banded judge")
    agent = profile["agent"]
    if agent.get("harness") != "claude_code":
        raise ValueError("Expected Polar's Claude Code harness")
    for runtime in (profile["runtime"], evaluator["runtime"]):
        lease = runtime.get("kwargs", {}).get("ascend", {})
        env = runtime.get("env", {})
        if not (lease.get("pool") and lease.get("lock_dir") and env.get("POLAR_NPU_LEASE_POOL")
                and env.get("POLAR_NPU_LOCK_DIR") == lease["lock_dir"]):
            raise ValueError("Expected a configured Polar NPU lease in both runtimes")
    runtime = profile["runtime"]
    if skill_bundle:
        bundle = SkillBundle(skill_bundle)
        for name in bundle.skills:
            target = str(Path(runtime["workdir"]) / ".claude/skills" / name)
            dest = shlex.quote(target)
            # Stage after Polar's canonical project setup. Replace a same-named
            # skill as one directory so stale references from its old version cannot leak in.
            runtime["prepare"].extend([
                {"type": "exec", "command": f'if test -e {dest}; then mv -- {dest} "$(mktemp -d)/previous"; fi'},
                {"type": "upload_dir", "source": str(bundle.root / name), "target": target},
            ])
    if runtime["kwargs"]["ascend"]["lock_dir"] != evaluator["runtime"]["kwargs"]["ascend"]["lock_dir"]:
        raise ValueError("Agent and fresh judge require the same host lease directory")
    assets = assets.resolve(strict=True)
    if not any(assets.glob("*.py")):
        raise ValueError(f"No operator references in {assets}")
    # Some benchmarks have self-contained references. NPUKernelBench additionally needs per-op cases.
    with_cases = any(assets.glob("*.json"))
    for actions in (runtime["prepare"], runtime["eval_prepare"], evaluator["runtime"]["eval_prepare"]):
        if not actions:
            continue
        uploads = [a for a in actions if a["type"] == "upload_file"]
        ref = next(a for a in uploads if a["target"].endswith("/input/{op_name}.py"))
        ref["source"] = str(assets / "{op_name}.py")
        cases = next((a for a in uploads if a["target"].endswith("/input/{op_name}.json")), None)
        if with_cases:
            if not cases:
                cases = {"type": "upload_file", "target": ref["target"][:-3] + ".json"}
                actions.insert(actions.index(ref) + 1, cases)
            cases["source"] = str(assets / "{op_name}.json")
        elif cases:
            raise ValueError("Topology requires case sidecars but the assets directory has none")
    agent["model_name"] = "{metadata.uni_agent_model}"
    agent.setdefault("env", {}).update({
        "ANTHROPIC_BASE_URL": "{metadata.uni_agent_endpoint}",
        "ANTHROPIC_API_KEY": "EMPTY",
        "OPENAI_BASE_URL": "{metadata.uni_agent_endpoint}/v1",
        "OPENAI_API_KEY": "EMPTY",
    })
    profile["builder"] = {"strategy": "examples.ascendc_operator.polar_builder:ExternalTrajectoryBuilder"}
    rollout["operator_profiles"] = {"uni_agent_ascendc": profile}
    rollout["default_operator_profile"] = "uni_agent_ascendc"
    for node in topology["gateway"]["nodes"]:
        node.pop("session_affinity_release_url", None)
        # Polar's schema requires an inference URL. This dedicated node only serves operator controls.
        node["inference"]["base_url"] = "http://127.0.0.1:1"
    return topology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=Path, required=True, help="Rendered Polar topology on the sandbox host")
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--source-profile", default="operator_npu")
    parser.add_argument("--skill-bundle", type=Path, help="Prepared project skills on the Polar gateway host")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    topology = bind_topology(yaml.safe_load(args.topology.read_text()), args.assets_dir, args.source_profile, args.skill_bundle)
    with args.output.open("x") as f:
        yaml.safe_dump(topology, f, sort_keys=False)


if __name__ == "__main__":
    main()
