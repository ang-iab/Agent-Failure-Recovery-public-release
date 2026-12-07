"""Audit the pinned release and materialize causal examples and split summaries."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from .data import (DOMAINS, extract_examples, load_trajectories, model_text,
                   trajectory_id, validate_alignment)
from .io import sha256, write_json, write_jsonl
from .splitting import make_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--summary", type=Path, default=Path("results/data"))
    parser.add_argument("--config", type=Path, default=Path("configs/midterm.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    args.summary.mkdir(parents=True, exist_ok=True)
    raw_manifest = json.loads((args.raw / "manifest.json").read_text())
    for domain, info in raw_manifest["files"].items():
        assert sha256(args.raw / domain / "test.jsonl") == info["sha256"]
    rows = load_trajectories(args.raw)
    assert len(rows) == 1000
    assert sum(len(validate_alignment(row)) for row in rows) == 8509
    manifest, audit = make_splits(rows, config["seed"])
    membership = {r["trajectory_id"]: r for r in manifest}
    splits = {split: [] for split in ["train", "dev", "test"]}
    lengths, schema = [], Counter()
    for row in rows:
        info = membership[trajectory_id(row)]
        examples = extract_examples(row, config["history_window"])
        for example in examples:
            example["split"] = info["split"]
            example["leakage_group_id"] = info["leakage_group_id"]
        splits[info["split"]].extend(examples)
        lengths.append({**info, "labeled_steps": len(examples),
                        "messages": len(row["messages"]),
                        "max_current_chars": max(len(model_text(e, False)) for e in examples),
                        "max_history_chars": max(len(model_text(e, True)) for e in examples)})
        for m in row["messages"]:
            schema[(m["role"], tuple(sorted(m.keys())))] += 1
    all_examples = [r for split in splits.values() for r in split]
    assert len({r["example_id"] for r in all_examples}) == 8509
    for split, examples in splits.items():
        assert {e["label"] for e in examples} == {-1, 0, 1}
        write_jsonl(args.output / f"{split}.jsonl", examples)
    pd.DataFrame(manifest).to_csv(args.summary / "split_manifest.csv", index=False)
    pd.DataFrame(lengths).to_csv(args.summary / "trajectory_lengths.csv", index=False)
    frame = pd.DataFrame([{k: e[k] for k in ["split", "domain", "label", "task_id",
                                            "leakage_group_id", "trajectory_id"]} for e in all_examples])
    label_counts = frame.groupby(["split", "domain", "label"]).size().rename("count").reset_index()
    label_counts["percent_within_split_domain"] = (
        100 * label_counts["count"] / label_counts.groupby(["split", "domain"])["count"].transform("sum"))
    label_counts.to_csv(args.summary / "labels_by_split_domain.csv", index=False)
    summaries = []
    for split in ["all", "train", "dev", "test"]:
        for domain in ["all", *DOMAINS]:
            sub = frame
            if split != "all":
                sub = sub[sub.split == split]
            if domain != "all":
                sub = sub[sub.domain == domain]
            summary = {"split": split, "domain": domain, "steps": len(sub),
                       "trajectories": sub.trajectory_id.nunique(), "tasks": sub.task_id.nunique(),
                       "leakage_groups": sub.leakage_group_id.nunique()}
            for label in [-1, 0, 1]:
                summary[f"label_{label}_count"] = int((sub.label == label).sum())
                summary[f"label_{label}_percent"] = 100 * summary[f"label_{label}_count"] / len(sub)
            summaries.append(summary)
    pd.DataFrame(summaries).to_csv(args.summary / "summary.csv", index=False)
    lengths_frame = pd.DataFrame(lengths)
    length_stats = lengths_frame.groupby("domain")["labeled_steps"].describe(percentiles=[.25, .5, .75, .95])
    length_stats.to_csv(args.summary / "length_statistics.csv")
    audit.update({"total_trajectories": len(rows), "total_labeled_steps": len(all_examples),
                  "alignment_exact_trajectories": len(rows),
                  "alignment": "zero-based index into original messages; all and only assistants",
                  "history_window": config["history_window"],
                  "excluded_state_messages": sum("<state_info" in m["content"] for r in rows
                                                 for m in r["messages"] if m["role"] == "system"),
                  "excluded_user_tool_calls": sum(bool(m.get("tool_calls")) for r in rows
                                                 for m in r["messages"] if m["role"] == "user"),
                  "message_schemas": [{"role": role, "keys": list(keys), "count": count}
                                      for (role, keys), count in sorted(schema.items())]})
    write_json(args.summary / "audit.json", audit)
    write_json(args.summary / "download_manifest.json", raw_manifest)
    processed_manifest = {"config": config, "raw": raw_manifest,
                          "splits": {s: {"examples": len(v), "sha256": sha256(args.output / f"{s}.jsonl")}
                                     for s, v in splits.items()}}
    write_json(args.output / "manifest.json", processed_manifest)
    write_json(args.summary / "processed_manifest.json", processed_manifest)
    # Representative TRAINING trajectories only: three different tasks per domain.
    representatives = []
    for domain in DOMAINS:
        seen = set()
        for row in rows:
            info = membership[trajectory_id(row)]
            if row["domain"] != domain or info["split"] != "train" or info["task_id"] in seen:
                continue
            seen.add(info["task_id"])
            representatives.append({**info, "label_indices": row["step_labels"],
                                    "messages": [{"index": i, **m} for i, m in enumerate(row["messages"])]})
            if len(seen) == 3:
                break
    write_jsonl(Path("artifacts/audit/representative_trajectories.jsonl"), representatives)
    print(pd.DataFrame(summaries).query("domain == 'all'").to_string(index=False))
    print("Audit:", json.dumps({k: audit[k] for k in ["query_groups", "leakage_groups",
                                                    "task_overlap", "duplicate_question_overlap"]}))
    print("Representative training trajectories saved: 3 per domain.")


if __name__ == "__main__":
    raise SystemExit("The archival all-split preparation CLI is disabled. Use python -m agent_error.release prepare-data with the fixed manifest.")
