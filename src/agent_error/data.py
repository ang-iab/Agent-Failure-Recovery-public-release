"""Strict label alignment and causal, allowlisted feature extraction.

Only message content and assistant function names/arguments become text. Top-level
questions can contain future requests or simulator instructions and are NEVER
features. Labels are zero-based indices into the original messages array.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import LABELS
from .io import read_jsonl

DOMAINS = ("bfcl", "gaia_dev", "hotpotqa", "tau2")


def load_trajectories(raw: Path) -> list[dict[str, Any]]:
    rows = []
    for domain in DOMAINS:
        for row in read_jsonl(raw / domain / "test.jsonl"):
            row["domain"] = domain
            rows.append(row)
    assert len({trajectory_id(row) for row in rows}) == len(rows)
    return rows


def task_id(row: dict[str, Any]) -> str:
    return f"{row['data_source']}:{int(row['query_index'])}"


def trajectory_id(row: dict[str, Any]) -> str:
    return f"{task_id(row)}:{int(row['sample_index'])}"


def validate_alignment(row: dict[str, Any]) -> list[int]:
    messages = row["messages"]
    assert isinstance(messages, list) and messages, "Missing messages"
    for message in messages:
        assert message["role"] in {"system", "user", "assistant", "tool"}
        assert isinstance(message.get("content"), str), "Unexpected content schema"
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    labels = row["step_labels"]
    assert isinstance(labels, dict)
    assert all(str(int(key)) == key for key in labels), "Noncanonical message index"
    assert set(map(int, labels)) == set(assistant_indices), (
        "Labels must exactly match zero-based assistant message indices", trajectory_id(row)
    )
    assert all(type(value) is int and value in LABELS for value in labels.values())
    return assistant_indices


def assistant_results(messages: list[dict[str, Any]], index: int) -> list[int]:
    """Only contiguous tool results directly after this assistant action.

    ID-bearing results must belong to its native calls. BFCL's legacy textual
    calls have ID-less results and are paired by immediate adjacency. Stop at
    ANY other role; in particular never consume the next user response.
    """
    assert messages[index]["role"] == "assistant"
    call_ids = {call.get("id") for call in messages[index].get("tool_calls", [])}
    indices = []
    cursor = index + 1
    while cursor < len(messages) and messages[cursor]["role"] == "tool":
        call_id = messages[cursor].get("tool_call_id")
        assert not call_id or call_id in call_ids, (index, cursor, "Unmatched tool result")
        indices.append(cursor)
        cursor += 1
    return indices


def render_message(message: dict[str, Any]) -> str:
    """Allowlist fields; omit call IDs, generator IDs, labels and metadata."""
    role = message["role"]
    text = [f"[{role.upper()}]", message["content"]]
    if role == "assistant":
        for call in message.get("tool_calls", []):
            function = call["function"]
            args = function["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            text.extend(["[FUNCTION]", function["name"], "[ARGUMENTS]",
                         json.dumps(args, sort_keys=True, ensure_ascii=False)
                         if not isinstance(args, str) else args])
    elif role == "tool" and message.get("name"):
        text.extend(["[TOOL_NAME]", message["name"]])
    return "\n".join(text)


def instruction_indices(messages: list[dict[str, Any]], index: int) -> list[int]:
    """Visible policies and user utterances before the current action.

    State-info dumps have unverified agent visibility and are conservatively
    omitted. User-simulator tool calls (and their results) are not instructions.
    """
    return [i for i, m in enumerate(messages[:index])
            if (m["role"] == "system" and "<state_info" not in m["content"])
            or (m["role"] == "user" and not m.get("tool_calls") and m["content"])]


def extract_examples(row: dict[str, Any], history_window: int = 3) -> list[dict[str, Any]]:
    assert history_window >= 0
    assistant_indices = validate_alignment(row)
    messages = row["messages"]
    examples = []
    for step, index in enumerate(assistant_indices):
        result_indices = assistant_results(messages, index)
        instructions = instruction_indices(messages, index)
        previous = assistant_indices[max(0, step - history_window):step]
        history_indices = []
        blocks = []
        for past in previous:
            block_indices = [past] + assistant_results(messages, past)
            assert all(i < index for i in block_indices)
            history_indices.extend(block_indices)
            blocks.append("[PREVIOUS_STEP]\n" + "\n".join(
                render_message(messages[i]) for i in block_indices))
        end_index = result_indices[-1] if result_indices else index
        source_indices = sorted(set(instructions + history_indices + [index] + result_indices))
        assert all(i <= end_index for i in source_indices)
        examples.append({
            "example_id": f"{trajectory_id(row)}:{index}",
            "trajectory_id": trajectory_id(row), "task_id": task_id(row),
            "domain": row["domain"], "data_source": row["data_source"],
            "query_index": int(row["query_index"]), "sample_index": int(row["sample_index"]),
            "step_index": step, "message_index": index, "prediction_end_index": end_index,
            "instruction_message_indices": instructions, "tool_message_indices": result_indices,
            "history_assistant_indices": previous, "history_message_indices": history_indices,
            "source_message_indices": source_indices,
            "task_text": "\n".join(render_message(messages[i]) for i in instructions),
            "current_text": render_message(messages[index]),
            "observation_text": "\n".join(render_message(messages[i]) for i in result_indices),
            "history_text": "\n".join(blocks),
            "label": row["step_labels"][str(index)],
        })
    return examples


def model_text(example: dict[str, Any], history: bool) -> str:
    """The sole text entry point to models; no serialization of metadata/labels."""
    parts = ["[AVAILABLE_INSTRUCTIONS]", example["task_text"]]
    if history:
        parts.extend(["[HISTORY]", example["history_text"], "[END_HISTORY]"])
    parts.extend(["[CURRENT_STEP]", example["current_text"],
                  "[CURRENT_TOOL_RESULTS]", example["observation_text"]])
    return "\n".join(parts)

