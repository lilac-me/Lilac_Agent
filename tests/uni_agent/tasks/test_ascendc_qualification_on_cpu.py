from copy import deepcopy

import pytest

from examples.ascendc_operator.qualification import validate_qualification


def sample():
    return {"qualification_goal":"reward_signal", "policy_tokens":100,
            "starting_sha256":"a"*64, "starting_judgment":"initial-job",
            "signal_revised_source":True, "followed_skill_route":True,
            "truncated":True, "final_reward_parity_verified":True,
            "metrics":{"score":0.03, "cases_passed":0, "cases_total":7, "acc":0},
            "reward_signal":{"job_id":"revision-job", "candidate_sha256":"b"*64,
                             "score":0.03, "cases_passed":0, "cases_total":7,
                             "reward_parity_verified":True}}


def test_real_device_reward_can_pass_without_correct_cases_or_complete_episode():
    record=sample()
    before=deepcopy(record)
    validate_qualification(record,{"sha256":"a"*64})
    assert record==before
    record["qualification_goal"]="correctness"
    with pytest.raises(ValueError):
        validate_qualification(record)


@pytest.mark.parametrize("field,value", [("score",float("nan")), ("cases_total",None),
                                        ("reward_parity_verified",False), ("job_id","initial-job")])
def test_missing_real_revision_evidence_cannot_open_training(field,value):
    record=sample()
    record["reward_signal"][field]=value
    with pytest.raises(ValueError):
        validate_qualification(record)


@pytest.mark.parametrize("field,value", [("policy_tokens",0), ("signal_revised_source",False),
                                        ("followed_skill_route",False), ("truncated",None),
                                        ("final_reward_parity_verified",False)])
def test_missing_policy_or_reward_metadata_cannot_open_training(field,value):
    record=sample()
    record[field]=value
    with pytest.raises(ValueError):
        validate_qualification(record)
