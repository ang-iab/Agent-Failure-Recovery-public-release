from collections import defaultdict

from agent_error.splitting import make_splits


def fixture_rows():
    rows = []
    for domain in ["bfcl", "gaia_dev", "hotpotqa", "tau2"]:
        for task in range(50):
            question = "duplicate task" if domain == "tau2" and task < 12 else f"{domain} task {task}"
            for sample in range(5):
                rows.append({"domain": domain, "data_source": domain, "query_index": task,
                             "sample_index": sample, "question": question})
    return rows


def test_exact_sizes_determinism_domain_balance_and_no_leakage():
    rows = fixture_rows()
    first, audit = make_splits(rows, 467)
    again, _ = make_splits(rows, 467)
    reverse, _ = make_splits(list(reversed(rows)), 467)
    assert first == again
    assert {r["trajectory_id"]: r for r in first} == {r["trajectory_id"]: r for r in reverse}
    assert {s: sum(r["split"] == s for r in first) for s in ["train", "dev", "test"]} == {
        "train": 700, "dev": 150, "test": 150}
    for key in ["task_id", "leakage_group_id"]:
        seen = defaultdict(set)
        for row in first:
            seen[row[key]].add(row["split"])
        assert all(len(v) == 1 for v in seen.values())
    for domain in {r["domain"] for r in first}:
        assert sum(r["split"] == "train" and r["domain"] == domain for r in first) == 175
    assert audit["query_groups"] == 200 and audit["leakage_groups"] == 189
    assert len(audit["duplicate_question_components"][0]) == 12


def test_splits_do_not_consult_labels():
    rows = fixture_rows()
    first, _ = make_splits(rows, 467)
    for row in rows:
        row["step_labels"] = {"1": -1}
        row["final_label"] = 1
    assert make_splits(rows, 467)[0] == first
