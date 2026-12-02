"""Telemetry must distinguish unmeasured cases from measured failures."""
import json

import pytest

from uni_agent.ascendc.telemetry import snapshot


@pytest.mark.parametrize("measured_passed", [None, 0, 2, 5])
def test_finalized_compile_failure_keeps_reward_but_has_no_device_measurement(tmp_path, measured_passed):
    records = [{"reward": .01, "compile_ok": False, "cases_total": 5, "cases_passed": None}]
    if measured_passed is not None:
        records.append({"reward": .5, "compile_ok": True, "cases_total": 5,
                        "cases_passed": measured_passed})
    for index, record in enumerate(records):
        directory = tmp_path / "managed-episodes" / str(index)
        directory.mkdir(parents=True)
        (directory / "final.json").write_text(json.dumps(record))
    metrics = snapshot(tmp_path)["metrics"]
    assert metrics["finalized_episodes"] == len(records)
    assert metrics["reward_mean"] == pytest.approx(sum(r["reward"] for r in records) / len(records))
    assert metrics["device_measured_episodes"] == len(records) - 1
    assert metrics["all_cases_passed_episodes"] == int(measured_passed == 5)
    assert metrics["all_cases_passed_rate"] == int(measured_passed == 5) / len(records)
    if measured_passed is None:
        assert "case_pass_rate" not in metrics
        assert "all_cases_passed" not in metrics
    else:
        assert metrics["case_pass_rate"] == measured_passed / 5
        assert metrics["all_cases_passed"] == int(measured_passed == 5)


def test_missing_final_is_not_reported_as_an_active_agent(tmp_path):
    episode = tmp_path / "managed-episodes" / "failed"
    episode.mkdir(parents=True)
    (episode / "session.json").write_text('{"session_id": "failed"}')
    metrics = snapshot(tmp_path)["metrics"]
    assert metrics["started_episodes"] == 1
    assert metrics["unfinalized_episodes"] == 1
    assert metrics["finalized_episodes"] == 0
    assert "active_episodes" not in metrics


def test_context_exhaustion_is_separate_from_optimization_budget(tmp_path):
    for index, reason in enumerate(("token_limit", "optimization_budget", "performance_target")):
        episode = tmp_path / "managed-episodes" / str(index)
        episode.mkdir(parents=True)
        record = {"reward": .9, "cases_passed": 5, "cases_total": 5, "compile_ok": True,
                  "stop_reason": reason, "truncated": reason != "performance_target"}
        (episode / "final.json").write_text(json.dumps(record))
    metrics = snapshot(tmp_path)["metrics"]
    assert metrics["token_limit_rate"] == pytest.approx(1/3)
    assert metrics["truncation_rate"] == pytest.approx(2/3)
