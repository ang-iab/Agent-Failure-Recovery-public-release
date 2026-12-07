"""Predeclared retrospective transition and group-resampling analyses."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .history_neural import trajectory_indices


def transition_categories(examples: list[dict]) -> list[str]:
    categories = ["other"] * len(examples)
    for indices in trajectory_indices(examples):
        previous = None
        for i in indices:
            current = examples[i]["label"]
            if current == -1:
                categories[i] = "continuing" if previous == -1 else "onset"
            elif previous == -1:
                categories[i] = "exit"
            previous = current
    return categories


def transitions(examples: list[dict], predictions: np.ndarray) -> dict:
    categories = np.array(transition_categories(examples))
    result = {}
    for category in ["onset", "continuing", "exit"]:
        indices = np.flatnonzero(categories == category)
        result[category] = {"n_steps": len(indices),
                            "n_task_groups": len({examples[i]["leakage_group_id"] for i in indices}),
                            "n_trajectories": len({examples[i]["trajectory_id"] for i in indices}),
                            "metric": "false_incorrect_rate" if category == "exit" else "incorrect_recall",
                            "value": float(np.mean(np.asarray(predictions)[indices] == -1)) if len(indices) else None}
    return result


def grouped_folds(examples: list[dict], seed: int = 467, n_splits: int = 3):
    assert all(e.get("split", "train") == "train" for e in examples)
    labels = [e["label"] for e in examples]
    groups = np.array([e["leakage_group_id"] for e in examples])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(examples)), labels, groups))
    for train, valid in folds:
        assert not set(groups[train]) & set(groups[valid])
        for key in ["task_id", "trajectory_id"]:
            assert not {examples[i][key] for i in train} & {examples[i][key] for i in valid}
    assert sorted(np.concatenate([valid for _, valid in folds]).tolist()) == list(range(len(examples)))
    return folds


def group_bootstrap(examples: list[dict], left: list[np.ndarray], right: list[np.ndarray],
                    seed: int = 467, replicates: int = 2000) -> dict:
    """Paired groups; average seed-specific F1 differences, never probabilities.

    If one method is deterministic its one prediction array is replicated across
    the other method's seeds. Seeds stay fixed in bootstrap draws. Thus interval
    measures sampled-task uncertainty conditional on the training runs.
    """
    if len(left) == 1 and len(right) > 1:
        left = left * len(right)
    if len(right) == 1 and len(left) > 1:
        right = right * len(left)
    assert len(left) == len(right)
    grouped = defaultdict(list)
    for i, ex in enumerate(examples):
        grouped[ex["leakage_group_id"]].append(i)
    truth = np.array([e["label"] for e in examples])
    matrices = np.array([[[confusion_matrix(truth[ids], pred[ids], labels=[-1, 0, 1])
                           for pred in predictions] for predictions in [left, right]]
                         for _, ids in sorted(grouped.items())])

    def difference(cm):
        diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
        denominator = cm.sum(-1) + cm.sum(-2)
        f1 = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                       where=denominator > 0).mean(-1)
        return float((f1[1] - f1[0]).mean())

    rng = np.random.default_rng(seed)
    values = [difference(matrices[rng.integers(len(grouped), size=len(grouped))].sum(0))
              for _ in range(replicates)]
    return {"difference": difference(matrices.sum(0)),
            "ci95_percentile": np.quantile(values, [.025, .975]).tolist(),
            "n_groups": len(grouped), "replicates": replicates, "seed": seed,
            "resampling_unit": "complete leakage_group_id", "training_seeds_per_method": len(left),
            "estimand": "mean of seed-specific macro-F1 differences (right minus left)",
            "note": "Conditional on fixed trained seeds; not a seed ensemble or correction for selection."}
