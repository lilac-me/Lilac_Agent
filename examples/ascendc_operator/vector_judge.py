"""Fresh-build a restricted AscendC vector program, then measure the seven official GELU cases."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

from .vector_build import CandidateCompileError, build


def judge(candidate, run, seed):
    import torch
    import torch_npu
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.workload import Workload
    from npu_kernelbench.evaluator.generator import gen_inputs

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if card not in {"0", "1", "2", "3"} or torch.npu.device_count() != 1:
        raise RuntimeError(f"Unexpected evaluator allocation {card}")
    op = Path(os.environ["GELU_SPEC_DIR"])
    definition = Definition.model_validate_json((op / "definition.json").read_text())
    if definition.reference.strip() != "import torch\n\ndef run(x):\n    return torch.nn.functional.gelu(x)":
        raise ValueError("Unexpected reference identity")
    cases = [Workload.model_validate_json(s) for s in (op / "workload.jsonl").read_text().splitlines() if s.strip()]
    if len(cases) != 7:
        raise RuntimeError("Missing official cases")
    run.mkdir(parents=True, exist_ok=False)
    records = []
    with TemporaryDirectory(prefix="gelu-fresh-judge-") as fresh:
        binary_dir = Path(fresh) / "build"
        try:
            build(candidate, binary_dir)
        except CandidateCompileError as exc:
            (run / "compile.log").write_bytes((binary_dir / "compile.log").read_bytes())
            metrics = {"success": False, "correctness_ok": False, "ast_check_ok": True, "error_type": "compile_failed",
                       "error": str(exc), "cases_passed": 0, "cases_total": len(cases)}
            save_report(run, seed, card, (binary_dir / "gelu.asc").read_bytes(), None, [], metrics)
            return
        kernel_file = binary_dir / "gelu.so"
        digest = hashlib.sha256(kernel_file.read_bytes()).hexdigest()
        source = (binary_dir / "gelu.asc").read_bytes()
        (run / "judged.asc").write_bytes(source)
        (run / "compile.log").write_bytes((binary_dir / "compile.log").read_bytes())
        # Load only the fresh build from the trusted, bounds-checked vector grammar.
        # The request supplies neither a host library nor a shell command.
        kernel = ctypes.CDLL(str(kernel_file)).launch_gelu
        kernel.restype = None
        kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        stream = torch.npu.current_stream()
        types = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
        for i, case in enumerate(cases):
            (x,) = gen_inputs(definition, case, "cpu", seed=seed+i)
            ref = torch.nn.functional.gelu(x).float()
            xdev = x.contiguous().to("npu:0")
            guarded = torch.full((x.numel()+64,), -123.0, dtype=x.dtype, device="npu:0")
            ydev = guarded[32:-32].reshape(x.shape)
            ydev.fill_(float("nan"))
            params = (stream.npu_stream, xdev.data_ptr(), ydev.data_ptr(), xdev.numel(), types[x.dtype])
            kernel(*params)
            stream.synchronize()
            result = ydev.float().cpu()
            guards_ok = (guarded[:32] == -123.0).all() & (guarded[-32:] == -123.0).all()
            if not bool(guards_ok.item()):
                raise RuntimeError("Output guard changed")
            close = torch.isclose(result, ref, atol=case.tolerance.max_atol, rtol=case.tolerance.max_rtol)
            matched = close.float().mean().item()
            passed = bool(torch.isfinite(result).all() and matched >= case.tolerance.required_matched_ratio)
            record = {"case": case.uuid, "shape": list(x.shape), "dtype": str(x.dtype), "matched_ratio": matched,
                      "required_ratio": case.tolerance.required_matched_ratio, "passed": passed}
            if not passed:
                bad = (~close | ~torch.isfinite(result)).reshape(-1).nonzero()
                if len(bad):
                    pos = int(bad[0].item())
                    actual = result.reshape(-1)[pos].item()
                    record["mismatch"] = {"input": float(x.reshape(-1)[pos]), "expected": ref.reshape(-1)[pos].item(),
                                          "actual": actual if math.isfinite(actual) else str(actual)}
            if passed:
                def candidate_call():
                    kernel(*params)
                def reference_call():
                    return torch.nn.functional.gelu(xdev)
                def latency(fn):
                    fn()
                    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    start.record(stream)
                    for _ in range(10):
                        fn()
                    end.record(stream)
                    end.synchronize()
                    return 1000 * start.elapsed_time(end) / 10
                candidate_us, reference_us = [], []
                for order in range(4):
                    for fn, dest in ([(candidate_call, candidate_us), (reference_call, reference_us)]
                                     if order % 2 == 0 else [(reference_call, reference_us), (candidate_call, candidate_us)]):
                        dest.append(latency(fn))
                record.update(candidate_us=median(candidate_us), torch_us=median(reference_us))
            records.append(record)
    passed = sum(r["passed"] for r in records)
    correct = passed == len(records)
    metrics = {"success": correct, "correctness_ok": correct, "ast_check_ok": True,
               "error_type": "" if correct else "correctness_failed", "cases_passed": passed, "cases_total": len(cases)}
    if correct:
        ratios = [r["torch_us"] / r["candidate_us"] for r in records]
        if not all(math.isfinite(x) and x > 0 for x in ratios):
            raise RuntimeError("Invalid NPU timing")
        metrics["perf_data"] = {"speedup_vs_torch": math.exp(sum(map(math.log, ratios)) / len(ratios))}
    save_report(run, seed, card, source, digest, records, metrics)


def save_report(run, seed, card, source, digest, records, metrics):
    from polar.trajectory.evaluator.operator_reward import banded_reward_from_metrics, judge_outcome

    if judge_outcome(metrics)["retry"]:
        raise RuntimeError("Polar classified the measurement as infrastructure failure")
    report = {"source_sha256": hashlib.sha256(source).hexdigest(), "binary_sha256": digest,
              "physical_card": int(card), "cases": records, "metrics": metrics,
              "reward": banded_reward_from_metrics(metrics), "reward_scheme": "correctness_banded",
              "execution": "isolated compilation and typed NPU executor", "seed": seed}
    measurement_id = uuid4().hex
    metrics["measurement_id"] = measurement_id
    text = json.dumps(report, indent=2, allow_nan=False)
    archive = Path(os.environ["GELU_VERDICT_DIR"])
    archive.mkdir(parents=True, exist_ok=True)
    source_tmp = archive / (measurement_id + ".asc.tmp")
    source_tmp.write_bytes(source)
    source_tmp.replace(archive / (report["source_sha256"] + ".asc"))
    tmp = archive / (measurement_id + ".tmp")
    tmp.write_text(text)
    tmp.replace(archive / (measurement_id + ".json"))
    (run / "verdict.json").write_text(text)
    print(json.dumps({k: report[k] for k in ("physical_card", "metrics", "reward")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    judge(args.candidate, args.output, args.seed)
