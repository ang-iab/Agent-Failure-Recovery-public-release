"""Persist prediction-level results, metrics and exportable confusion matrices."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import LABELS
from .evaluation import evaluate_by_domain
from .io import write_json


def save_predictions(path: Path, examples: list[dict], predictions: np.ndarray,
                     probabilities: np.ndarray) -> None:
    assert probabilities.shape == (len(examples), 3)
    assert np.allclose(probabilities.sum(axis=1), 1)
    rows = []
    for example, prediction, probs in zip(examples, predictions, probabilities):
        row = {k: example[k] for k in ["example_id", "trajectory_id", "task_id", "leakage_group_id",
                                      "domain", "message_index", "step_index", "label"]}
        row.update({"prediction": int(prediction), **{f"prob_{label}": float(p) for label, p in zip(LABELS, probs)}})
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def save_evaluation(output: Path, split: str, predictions: dict[str, tuple], examples: list[dict]) -> dict:
    metrics = {}
    for name, (pred, probs) in predictions.items():
        metrics[name] = evaluate_by_domain(examples, pred)
        save_predictions(output / "predictions" / f"{split}_{name}.csv", examples, pred, probs)
    write_json(output / f"{split}_metrics.json", metrics)
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 3.4), constrained_layout=True)
    for ax, (name, domains) in zip(np.atleast_1d(axes), metrics.items()):
        cm = np.asarray(domains["all"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * .5 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
               xlabel="Predicted label", ylabel="True label", title=f"{name} ({split})")
    (output / "figures").mkdir(exist_ok=True)
    for extension in ["pdf", "png"]:
        fig.savefig(output / "figures" / f"{split}_confusion.{extension}", dpi=180)
    plt.close(fig)
    return metrics


def comparison_table(output: Path) -> pd.DataFrame:
    import json
    rows = []
    for split in ["dev", "test"]:
        path = output / f"{split}_metrics.json"
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())
        for model, domains in metrics.items():
            for domain, result in domains.items():
                row = {"split": split, "model": model, "domain": domain}
                row.update({k: v for k, v in result.items() if isinstance(v, (int, float)) or v is None})
                for label, values in result["per_class"].items():
                    for metric in ["precision", "recall", "f1", "support"]:
                        row[f"{metric}_{label}"] = values[metric]
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "comparison_by_domain.csv", index=False)
    frame[frame.domain == "all"].to_csv(output / "main_results.csv", index=False)
    return frame
