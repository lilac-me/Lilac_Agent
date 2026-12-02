import json

import pytest

from uni_agent.ascendc.report import markdown, summarize


def episode(run, session_id, final=None, step=1):
    directory = run / "managed-episodes" / session_id
    directory.mkdir(parents=True)
    (directory / "session.json").write_text(json.dumps({"session_id": session_id, "op_name": "Add"}))
    if final is not None:
        (directory / "final.json").write_text(json.dumps({"session_id": session_id, **final}))
    (run / "logs/agents" / f"step_{step}" / session_id).mkdir(parents=True)


def test_report_keeps_compile_failures_and_unfinished_sessions_in_their_denominators(tmp_path):
    episode(tmp_path, "passed", {"cases_total": 5, "cases_passed": 5, "stop_reason": "performance_target"})
    episode(tmp_path, "compile_failure", {"cases_total": 5, "cases_passed": None, "stop_reason": "token_limit"})
    episode(tmp_path, "unfinished")
    # A trainer's synthetic padding entry is not a real operator session.
    (tmp_path / "logs/agents/step_1/padding").mkdir()
    result = summarize(tmp_path, {1: .31})
    row = result["steps"][0]
    assert row["started"] == 3 and row["finalized"] == 2 and row["without_final"] == 1
    assert row["device_measured"] == 1 and row["all_cases_passed"] == 1
    assert row["pass_rate_finalized"] == .5 and row["pass_rate_started"] == pytest.approx(1/3)
    assert row["reward"] == .31 and row["token_limit"] == 1
    assert "50.0%" in markdown(result)


def test_report_handles_unfinished_step_without_inventing_reward(tmp_path):
    episode(tmp_path, "running", step=2)
    result = summarize(tmp_path, {})
    assert result["steps"][0]["reward"] is None
    assert result["steps"][0]["pass_rate_finalized"] is None
    assert "| 2 | — | 0/1 | 0 | — | 1 | 0 |" in markdown(result)


def test_report_rejects_duplicate_step_assignment(tmp_path):
    episode(tmp_path, "session")
    (tmp_path / "logs/agents/step_2/session").mkdir(parents=True)
    with pytest.raises(ValueError, match="multiple optimizer steps"):
        summarize(tmp_path, {})


def test_report_rejects_mismatched_final_identity(tmp_path):
    episode(tmp_path, "session", {"session_id": "another"})
    with pytest.raises(ValueError, match="another session"):
        summarize(tmp_path, {})
