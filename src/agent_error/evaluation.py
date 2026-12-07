"""Step classification and trajectory localization, with explicit denominators."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from . import LABELS, LABEL_NAMES


def evaluate(examples: list[dict], predictions: np.ndarray | list[int]) -> dict[str, Any]:
    predictions = np.asarray(predictions, dtype=int)
    assert len(examples) == len(predictions) and len(examples) > 0
    assert set(predictions).issubset(LABELS)
    truth = np.array([e["label"] for e in examples])
    assert set(truth).issubset(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=LABELS, zero_division=0)
    trajectories = defaultdict(list)
    for e, pred in zip(examples, predictions):
        trajectories[e["trajectory_id"]].append((e["message_index"], e["label"], int(pred)))
    first_all, first_error, error_count, clean_count, alarms = 0, 0, 0, 0, 0
    for steps in trajectories.values():
        steps.sort()
        assert len({i for i, _, _ in steps}) == len(steps)
        true_first = next((i for i, y, _ in steps if y == -1), None)
        predicted_first = next((i for i, _, p in steps if p == -1), None)
        first_all += true_first == predicted_first
        if true_first is None:
            clean_count += 1
            alarms += predicted_first is not None
        else:
            error_count += 1
            first_error += true_first == predicted_first
    return {
        "n_steps": len(examples), "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(np.mean(f1)), "label_order": LABELS,
        "per_class": {str(label): {"name": LABEL_NAMES[label], "precision": float(precision[i]),
                                  "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
                      for i, label in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
        "incorrect_precision": float(precision[0]), "incorrect_recall": float(recall[0]),
        "first_error_accuracy_all": first_all / len(trajectories),
        "first_error_accuracy_errors_only": first_error / error_count if error_count else None,
        "clean_trajectory_false_alarm_rate": alarms / clean_count if clean_count else None,
        "n_trajectories": len(trajectories), "n_error_trajectories": error_count,
        "n_clean_trajectories": clean_count, "n_clean_false_alarms": alarms,
        "n_first_error_correct_all": first_all, "n_first_error_correct_errors_only": first_error,
    }


def evaluate_by_domain(examples: list[dict], predictions: np.ndarray) -> dict[str, dict]:
    result = {"all": evaluate(examples, predictions)}
    for domain in sorted({e["domain"] for e in examples}):
        indices = [i for i, e in enumerate(examples) if e["domain"] == domain]
        result[domain] = evaluate([examples[i] for i in indices], np.asarray(predictions)[indices])
    return result


def paired_group_bootstrap(examples: list[dict], m1: np.ndarray, m2: np.ndarray,
                           seed: int, replicates: int = 2000) -> dict:
    """Percentile CI for M2 minus M1 macro-F1; resample independent task groups."""
    grouped = defaultdict(list)
    for i, example in enumerate(examples):
        grouped[example["leakage_group_id"]].append(i)
    groups = sorted(grouped)
    truth = np.array([e["label"] for e in examples])
    matrices = []
    for group in groups:
        indices = grouped[group]
        matrices.append([confusion_matrix(truth[indices], pred[indices], labels=LABELS)
                         for pred in [m1, m2]])
    matrices = np.asarray(matrices)

    def macro(cm: np.ndarray) -> np.ndarray:
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        denom = cm.sum(axis=-1) + cm.sum(axis=-2)
        return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0).mean(axis=-1)

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(replicates):
        sampled = matrices[rng.integers(0, len(groups), size=len(groups))].sum(axis=0)
        values = macro(sampled)
        differences.append(values[1] - values[0])
    observed = macro(matrices.sum(axis=0))
    return {"contrast": "M2 minus M1 macro-F1", "resampling_unit": "leakage_group_id",
            "groups": len(groups), "replicates": replicates, "seed": seed,
            "difference": float(observed[1] - observed[0]),
            "ci95_percentile": np.quantile(differences, [.025, .975]).tolist(),
            "note": "Single-split uncertainty; development CI does not account for hyperparameter selection."}
