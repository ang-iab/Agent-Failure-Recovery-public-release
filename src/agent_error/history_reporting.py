"""Fixed development/test analyses, seed summaries and review exports."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .history_analysis import group_bootstrap
from .io import read_jsonl, write_json, write_jsonl


def root_dir() -> Path:
    # Resolve at call time so CLI --output also governs reporting.
    from .history_experiment import ROOT
    return ROOT


def read_predictions(path: Path, examples: list[dict]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    assert frame.example_id.tolist() == [e["example_id"] for e in examples]
    return frame


def analysis_plan(selection: dict) -> dict:
    history = selection["history_sweep_family"]
    return {"primary_metric": "macro-F1 over fixed labels [-1,0,1]",
            "comparisons": [["M1", "L0"], ["M2", "L1"], ["L0", "L1"], ["L0", "E0"],
                            ["E0", "E1"], ["E1", "E2"], ["E2", "E3"], ["E2", "E3_k3"],
                            ["E2", "E2_kfull"], ["E2_kfull", "E3"], ["L1", "E3"],
                            ["E1", "E3"], ["M1", "E3"], ["M2", "E3"],
                            ["E1wide", "E3"], [f"{history}_k0", f"{history}_k3"],
                            [f"{history}_k3", f"{history}_kfull"]],
            "history_lengths": [0, 1, 3, "full"], "history_family": history,
            "transition_categories": ["onset", "continuing", "exit"],
            "transition_interpretation": "annotation transitions, not causal origins or verified repairs",
            "bootstrap": "paired complete task/duplicate groups, percentile 95%, average seed-specific score differences",
            "seed_variability": "sample standard deviation (ddof=1); no best-seed selection or probability ensemble",
            "figures": "confusion matrices of prespecified seed 467, learning curves, history length",
            "qualitative": "up to 16 development examples from available category/domain cells, excluding previously reviewed IDs; assistant-conducted review",
            "test_protocol": "single additional frozen round; original baseline test exposure disclosed"}


def analyze(split: str, config: dict, root: Path | None = None) -> None:
    root = root or root_dir()
    if split == "test":
        assert (root / "test_completed.json").exists()
    examples = read_jsonl(Path("data/processed") / f"{split}.jsonl")
    selection = json.loads((root / "selection.json").read_text())
    rows, transition_rows, prediction_sets = [], [], {}
    for model, ids in selection["models"].items():
        prediction_sets[model] = []
        for rid in ids:
            path = root / "runs" / rid
            metadata = json.loads((path / "run.json").read_text())
            metrics = json.loads((path / f"{split}_metrics.json").read_text())
            pred = read_predictions(path / f"{split}_predictions.csv", examples)
            prediction_sets[model].append(pred.prediction.to_numpy())
            for domain, values in metrics.items():
                row = {"model": model, "run_id": rid, "seed": metadata["config"]["seed"], "domain": domain}
                row.update({k: v for k, v in values.items() if isinstance(v, (float, int)) or v is None})
                row.update({f"{metric}_{label}": score[metric] for label, score in values["per_class"].items()
                            for metric in ["precision", "recall", "f1", "support"]})
                row.update(trainable_parameters=metadata["info"]["trainable_parameters"],
                           training_seconds=metadata["info"]["training_seconds"],
                           classifier_inference_seconds=metadata["info"].get("dev_classifier_inference_seconds", 0))
                if split == "test":
                    cost = json.loads((path / "test_cost.json").read_text())
                    row["classifier_inference_seconds"] = cost["classifier_load_and_inference_seconds"]
                rows.append(row)
            transitions = json.loads((path / f"{split}_transitions.json").read_text())
            for category, values in transitions.items():
                transition_rows.append({"model": model, "run_id": rid, "category": category, **values})
    # Old baseline predictions are read for development analysis, and only after
    # the final round for the predeclared test comparisons. Never used for fitting.
    old_metrics = json.loads(Path(f"results/midterm/{split}_metrics.json").read_text())
    for model in ["M0", "M1", "M2"]:
        prediction_sets[model] = [read_predictions(Path(f"results/midterm/predictions/{split}_{model}.csv"), examples).prediction.to_numpy()]
        for domain, values in old_metrics[model].items():
            row = {"model": model, "run_id": "preserved_midterm", "seed": 467, "domain": domain}
            row.update({k: v for k, v in values.items() if isinstance(v, (float, int)) or v is None})
            row.update({f"{metric}_{label}": score[metric] for label, score in values["per_class"].items()
                        for metric in ["precision", "recall", "f1", "support"]})
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / f"{split}_individual_results.csv", index=False)
    numeric = [c for c in frame.select_dtypes(include="number").columns if c != "seed"]
    summary_rows = []
    for (model, domain), group in frame.groupby(["model", "domain"], sort=False):
        row = {"model": model, "domain": domain, "n_seeds": len(group)}
        for key in numeric:
            row[f"{key}_mean"] = group[key].mean()
            row[f"{key}_std"] = group[key].std(ddof=1) if len(group) > 1 else 0.
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(root / f"{split}_summary.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(root / f"{split}_transitions.csv", index=False)
    plan_path = root / "analysis_plan.json"
    if split == "dev":
        write_json(plan_path, analysis_plan(selection))
    plan = json.loads(plan_path.read_text())
    intervals = {}
    for left, right in plan["comparisons"]:
        intervals[f"{right} minus {left}"] = group_bootstrap(examples, prediction_sets[left], prediction_sets[right],
                seed=config["seeds"][0], replicates=config["bootstrap_replicates"])
    write_json(root / f"{split}_paired_intervals.json", intervals)
    figures(split, selection, frame, root)
    if split == "dev":
        export_review(examples, selection, root, config["seeds"][0])


def figures(split: str, selection: dict, frame: pd.DataFrame, root: Path) -> None:
    from .outputs import plt
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    names = ["L0", "L1", "E0", "E1", "E1wide", "E2", "E3", "E3_k3"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        rid = selection["models"][name][0]  # Prespecified first seed, never best seed.
        cm = np.array(json.loads((root / "runs" / rid / f"{split}_metrics.json").read_text())["all"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=f"{name} ({split}, seed 467)", xticks=range(3), yticks=range(3),
               xticklabels=[-1, 0, 1], yticklabels=[-1, 0, 1], xlabel="Predicted", ylabel="True")
    for ext in ["pdf", "png"]:
        fig.savefig(destination / f"{split}_confusion.{ext}", dpi=180)
    plt.close(fig)
    family = selection["history_sweep_family"]
    names = [f"{family}_k{k}" for k in [0, 1, 3, "full"]]
    groups = [frame[(frame.model == name) & (frame.domain == "all")].macro_f1 for name in names]
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    ax.errorbar(range(4), [g.mean() for g in groups], yerr=[g.std(ddof=1) for g in groups], marker="o", capsize=4)
    ax.set(xticks=range(4), xticklabels=["0", "1", "3", "full"], xlabel="Previous steps k",
           ylabel="Macro-F1 (mean ± seed SD)", title=f"{family} history length ({split})")
    for ext in ["pdf", "png"]:
        fig.savefig(destination / f"{split}_history_length.{ext}", dpi=180)
    plt.close(fig)
    if split == "dev":
        fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
        for ax, name in zip(axes, ["E1", "E2", "E3"]):
            for rid in selection["models"][name]:
                curve = pd.read_csv(root / "runs" / rid / "learning_curve.csv")
                ax.plot(curve.epoch, curve.dev_macro_f1, label=rid.split("_s")[-1])
            ax.set(title=name, xlabel="Epoch", ylabel="Development macro-F1")
            ax.legend(title="Seed")
        fig.savefig(destination / "learning_curves.pdf")
        plt.close(fig)


def export_review(examples: list[dict], selection: dict, root: Path, seed: int) -> None:
    names = ["L0", "L1", "E0", "E1", "E1wide", "E2", "E3", "E3_k3"]
    frames = {name: read_predictions(root / "runs" / selection["models"][name][0] / "dev_predictions.csv", examples) for name in names}
    truth = np.array([e["label"] for e in examples])
    current = frames["E1"].prediction.to_numpy()
    history_name = selection["history_sweep_family"]
    history = frames[history_name].prediction.to_numpy()
    masks = {
        "current_correct_history_wrong": (current == truth) & (history != truth),
        "history_correct_current_wrong": (history == truth) & (current != truth),
        "all_new_models_wrong": np.logical_and.reduce([f.prediction.to_numpy() != truth for f in frames.values()]),
        "neutral_error": (truth == 0) & ((current != truth) | (history != truth)),
    }
    # Exclude the twelve previously inspected records to ensure a new review.
    old = {r["example_id"] for r in read_jsonl(Path("results/midterm/sampled_dev_errors.jsonl"))}
    rng = np.random.default_rng(seed)
    chosen, seen_tasks = [], set()
    for category, mask in masks.items():
        for domain in ["bfcl", "gaia_dev", "hotpotqa", "tau2"]:
            candidates = [i for i, ex in enumerate(examples) if mask[i] and ex["domain"] == domain
                          and ex["example_id"] not in old and ex["task_id"] not in seen_tasks]
            if not candidates:
                candidates = [i for i, ex in enumerate(examples) if mask[i] and ex["domain"] == domain
                              and ex["example_id"] not in old and i not in [j for _, j in chosen]]
            if candidates:
                i = int(rng.choice(candidates))
                chosen.append((category, i)); seen_tasks.add(examples[i]["task_id"])
    rows = []
    for category, i in chosen:
        ex = examples[i]
        row = {k: ex[k] for k in ["example_id", "task_id", "trajectory_id", "leakage_group_id", "domain",
                                  "step_index", "message_index", "label", "task_text", "current_text", "observation_text", "history_text"]}
        row.update(category=category, history_comparator=history_name, seed=seed)
        row["predictions"] = {name: {"label": int(frame.iloc[i].prediction),
                                    "probabilities": {str(label): float(frame.iloc[i][f"prob_{label}"]) for label in [-1, 0, 1]}}
                              for name, frame in frames.items()}
        # Full visible prefix of preceding blocks, including blocks beyond k=3,
        # is exported separately for reviewing full-prefix GRU decisions.
        row["full_preceding_steps"] = [{"step_index": past["step_index"], "current_text": past["current_text"],
                                        "observation_text": past["observation_text"]}
                                       for past in examples if past["trajectory_id"] == ex["trajectory_id"]
                                       and past["step_index"] < ex["step_index"]]
        rows.append(row)
    write_jsonl(root / "sampled_dev_disagreements.jsonl", rows)
    pd.DataFrame([{k: r[k] for k in ["example_id", "task_id", "domain", "category", "label"]} for r in rows]).to_csv(root / "sampled_dev_index.csv", index=False)
    parts = ["<!doctype html><meta charset='utf-8'><title>Development disagreement review</title>",
             "<style>body{max-width:1000px;margin:auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:1em 0}table{border-collapse:collapse}td,th{padding:.4em;border:1px solid #ccc}</style>",
             "<h1>Assistant-conducted development review</h1><p>Stratified disagreements; not a prevalence estimate or independent human study. Seed 467 is fixed, not selected by performance. Full exported inputs are available below.</p>"]
    review_path = root / "manual_review.json"
    notes = {r["example_id"]: r for r in json.loads(review_path.read_text())["examples"]} if review_path.exists() else {}
    for r in rows:
        parts.append(f"<hr><h2>{html.escape(r['example_id'])}</h2><p>{html.escape(r['category'])}; true label {r['label']}</p>")
        if r["example_id"] in notes:
            note = notes[r["example_id"]]
            parts.append("<p><b>Observed:</b> " + html.escape(note["observation"]) + "</p><p><b>Limits:</b> " + html.escape(note["limits"]) + "</p>")
        parts.append("<pre>" + html.escape(json.dumps(r["predictions"], indent=2)) + "</pre>")
        for field in ["task_text", "history_text", "current_text", "observation_text", "full_preceding_steps"]:
            text = r[field] if isinstance(r[field], str) else json.dumps(r[field], indent=2, ensure_ascii=False)
            parts.append(f"<details><summary>{field}</summary><pre>{html.escape(text)}</pre></details>")
    (root / "development_review.html").write_text("\n".join(parts))
