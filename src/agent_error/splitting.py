"""Deterministic domain-balanced task splitting without consulting labels."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Any

import numpy as np

from .data import task_id, trajectory_id


def make_splits(rows: list[dict[str, Any]], seed: int) -> tuple[list[dict], dict]:
    """Keep each task's rollouts and identical source/question tasks together.

    Allocate 70/15/15 of query groups, stratified by domain. Equal-size remainder
    ties alternate between dev and test. Assign large duplicate components
    first to a capacity that can hold them, then seeded singleton components.
    The release has 12 same-question telecom query groups; all fit in train.
    """
    tasks = defaultdict(list)
    for row in rows:
        tasks[task_id(row)].append(row)
    question_tasks = defaultdict(list)
    for tid, trajectories in sorted(tasks.items()):
        questions = {" ".join(r["question"].split()) for r in trajectories}
        assert len(questions) == 1, f"Task has inconsistent question: {tid}"
        assert len({r["domain"] for r in trajectories}) == 1
        assert len({r["sample_index"] for r in trajectories}) == len(trajectories)
        question = questions.pop()
        assert question, "Cannot audit empty task question"
        question_tasks[(trajectories[0]["data_source"], question)].append(tid)

    components = defaultdict(list)
    for (source, question), tids in sorted(question_tasks.items()):
        group_id = hashlib.sha256((source + "\n" + question).encode()).hexdigest()[:20]
        domain = tasks[tids[0]][0]["domain"]
        components[domain].append((group_id, sorted(tids)))
    rng = np.random.default_rng(seed)
    assignments = {}
    allocations = {}
    for domain_index, (domain, groups) in enumerate(sorted(components.items())):
        count = sum(len(tids) for _, tids in groups)
        train_count = round(count * 0.70)
        remaining = count - train_count
        dev_count = remaining // 2 + (remaining % 2 if domain_index % 2 else 0)
        capacity = {"train": train_count, "dev": dev_count, "test": remaining - dev_count}
        allocations[domain] = dict(capacity)
        groups = [groups[i] for i in rng.permutation(len(groups))]
        groups.sort(key=lambda g: -len(g[1]))  # stable seeded tie ordering
        for group_id, tids in groups:
            options = [split for split, left in capacity.items() if left >= len(tids)]
            if not options:
                raise ValueError("Duplicate components cannot fit exact requested split quotas")
            # Weighted random capacity allocation; no class labels or metrics are inspected.
            weights = np.array([capacity[split] for split in options], dtype=float)
            split = str(rng.choice(options, p=weights / weights.sum()))
            capacity[split] -= len(tids)
            for tid in tids:
                assignments[tid] = (split, group_id)
        assert not any(capacity.values())
    manifest = []
    for row in rows:
        tid = task_id(row)
        split, group_id = assignments[tid]
        manifest.append({"trajectory_id": trajectory_id(row), "task_id": tid,
                         "leakage_group_id": group_id, "domain": row["domain"],
                         "data_source": row["data_source"], "query_index": row["query_index"],
                         "sample_index": row["sample_index"], "split": split})
    for key in ["task_id", "leakage_group_id"]:
        seen = defaultdict(set)
        for item in manifest:
            seen[item[key]].add(item["split"])
        assert all(len(splits) == 1 for splits in seen.values()), f"Split leakage: {key}"
    audit = {"seed": seed, "query_groups": len(tasks), "leakage_groups": len(question_tasks),
             "trajectories_per_query_group": sorted({len(v) for v in tasks.values()}),
             "duplicate_question_components": [tids for tids in question_tasks.values() if len(tids) > 1],
             "question_consistency_within_query_group": True,
             "domain_query_group_allocations": allocations,
             "task_overlap": 0, "duplicate_question_overlap": 0}
    return manifest, audit
