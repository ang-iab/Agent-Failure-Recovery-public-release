from copy import deepcopy

import pytest

from agent_error.data import extract_examples, model_text, validate_alignment


@pytest.fixture
def trajectory():
    return {
        "domain": "bfcl", "data_source": "bfcl", "query_index": 2, "sample_index": 0,
        "question": "PRIVILEGED_QUESTION", "ground_truth": "GOLD_SECRET",
        "task_description": "PRIVATE_SIMULATOR", "answer_text": "FUTURE_ANSWER",
        "final_label": -1, "tool_metrics": {"evaluation": "JUDGE_SECRET"},
        "messages": [
            {"role": "system", "content": "Visible policy"},
            {"role": "system", "content": "<state_info>PRIVATE_STATE</state_info>"},
            {"role": "user", "content": "Create report"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "MODEL_SECRET_ID", "function": {"name": "open", "arguments": '{"path":"report"}'}}]},
            {"role": "tool", "content": "Opened", "tool_call_id": "MODEL_SECRET_ID", "name": "open"},
            {"role": "user", "content": "NOW_NEW_REQUEST"},
            {"role": "assistant", "content": "Next action"},
            {"role": "tool", "content": "Legacy result"},
            {"role": "assistant", "content": "FUTURE_STEP"},
        ],
        "step_labels": {"3": 1, "6": 0, "8": -1},
    }


def test_labels_are_message_indices_not_assistant_positions(trajectory):
    assert validate_alignment(trajectory) == [3, 6, 8]
    examples = extract_examples(trajectory)
    assert [(e["message_index"], e["label"]) for e in examples] == [(3, 1), (6, 0), (8, -1)]
    bad = deepcopy(trajectory)
    bad["step_labels"] = {"0": 1, "1": 0, "2": -1}
    with pytest.raises(AssertionError):
        extract_examples(bad)


def test_missing_extra_and_invalid_labels_fail(trajectory):
    for labels in [{"3": 1, "6": 0}, {"3": 1, "6": 0, "8": 2},
                   {"3": 1, "6": 0, "8": -1, "4": 1}]:
        bad = deepcopy(trajectory)
        bad["step_labels"] = labels
        with pytest.raises(AssertionError):
            validate_alignment(bad)


def test_causal_current_results_and_history(trajectory):
    first, second, third = extract_examples(trajectory, history_window=1)
    assert first["tool_message_indices"] == [4]
    assert first["prediction_end_index"] == 4
    assert first["history_text"] == ""
    assert "NOW_NEW_REQUEST" not in model_text(first, True)
    assert "FUTURE_STEP" not in model_text(second, True)
    assert second["history_assistant_indices"] == [3]
    assert "Opened" in second["history_text"]
    assert third["history_assistant_indices"] == [6]
    assert "Opened" not in third["history_text"]
    assert "Legacy result" in third["history_text"]
    assert extract_examples(trajectory, 0)[2]["history_text"] == ""


def test_future_changes_cannot_change_prefix_features(trajectory):
    before = extract_examples(trajectory)[0]
    changed = deepcopy(trajectory)
    changed["messages"][5]["content"] = "CHANGED_FUTURE_USER"
    changed["messages"][8]["content"] = "CHANGED_FUTURE_ASSISTANT"
    changed["step_labels"]["8"] = 1
    after = extract_examples(changed)[0]
    assert before == after


def test_privileged_fields_and_ids_never_become_features(trajectory):
    examples = extract_examples(trajectory)
    text = "\n".join(model_text(e, True) for e in examples)
    for secret in ["PRIVILEGED_QUESTION", "GOLD_SECRET", "PRIVATE_SIMULATOR", "FUTURE_ANSWER",
                   "JUDGE_SECRET", "MODEL_SECRET_ID", "PRIVATE_STATE"]:
        assert secret not in text
    changed = deepcopy(trajectory)
    for key in ["question", "ground_truth", "task_description", "answer_text", "tool_metrics", "final_label"]:
        changed[key] = "DIFFERENT_SECRET"
    changed["step_labels"] = {"3": -1, "6": 1, "8": 0}
    assert [model_text(e, True) for e in extract_examples(changed)] == [model_text(e, True) for e in examples]


def test_user_tool_exchange_is_private_and_not_assistant_result(trajectory):
    row = deepcopy(trajectory)
    row["messages"] = [
        {"role": "assistant", "content": "Check settings"},
        {"role": "user", "content": "", "tool_calls": [{"id": "u", "function": {"name": "PRIVATE_TOOL"}}]},
        {"role": "tool", "tool_call_id": "u", "content": "PRIVATE_RESULT"},
        {"role": "user", "content": "Visible settings summary"},
        {"role": "assistant", "content": "Thanks"},
    ]
    row["step_labels"] = {"0": 1, "4": 1}
    first, last = extract_examples(row)
    assert first["prediction_end_index"] == 0
    text = model_text(last, True)
    assert "PRIVATE" not in text
    assert "Visible settings summary" in text


def test_parallel_results_and_mismatched_id(trajectory):
    row = deepcopy(trajectory)
    row["messages"].insert(5, {"role": "tool", "content": "Second result", "tool_call_id": "MODEL_SECRET_ID"})
    row["step_labels"] = {"3": 1, "7": 0, "9": -1}
    assert extract_examples(row)[0]["tool_message_indices"] == [4, 5]
    row["messages"][5]["tool_call_id"] = "WRONG"
    with pytest.raises(AssertionError, match="Unmatched"):
        extract_examples(row)


def test_current_model_excludes_past_actions(trajectory):
    example = extract_examples(trajectory)[1]
    assert "Opened" in model_text(example, True)
    assert "Opened" not in model_text(example, False)
    example["label"] = "LABEL_SECRET"
    example["leakage_group_id"] = "GROUP_SECRET"
    assert "SECRET" not in model_text(example, False)
