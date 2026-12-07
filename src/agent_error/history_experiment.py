"""Bounded development experiments and an explicitly gated final test round.

Examples: python -m agent_error.history_experiment screen --device cuda
          python -m agent_error.history_experiment train --family E3 --hidden 128
"""
from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .evaluation import evaluate_by_domain
from .history_analysis import grouped_folds, transitions
from .history_linear import channel_features, fit_channels, fit_linear, linear_predict
from .history_neural import (build_model, predict_checkpoint, sanity_check, seed_everything,
                             train_neural)
from .io import read_jsonl, sha256, write_json
from .outputs import save_predictions
from .representations import generate, load_embeddings

ROOT = Path("results/history_models")
MODELS = Path("artifacts/models/history_models")
CONFIG = Path("configs/history_models.json")
MODEL_SOURCES = [Path("src/agent_error") / f for f in
                 ["data.py", "representations.py", "history_neural.py", "history_linear.py", "evaluation.py"]]


def hashes(paths) -> dict:
    return {str(p): sha256(p) for p in paths}


def load_data(split: str, config: dict, permit_test: bool = False):
    assert split in {"train", "dev"} or permit_test, "Test unavailable during model search"
    ex = read_jsonl(Path("data/processed") / f"{split}.jsonl")
    return ex, load_embeddings(ex, split, config["encoder"])


def neural_config(config: dict, family: str, hidden: int, lr: float, seed: int,
                  window: int | None = 3) -> dict:
    result = {k: v for k, v in config["neural"].items() if not k.endswith("_grid")}
    result.update(family=family, hidden=hidden, learning_rate=lr, seed=seed,
                  window=0 if family == "E1" else window)
    return result


def run_id(config: dict, prefix: str = "") -> str:
    if config["family"] in {"L0", "L1", "E0"}:
        name = f"{config['family']}_C{config['C']:g}_s{config['seed']}"
    else:
        window = "full" if config["window"] is None else str(config["window"])
        name = (f"{config['family']}_k{window}_h{config['hidden']}_"
                f"lr{config['learning_rate']:g}_s{config['seed']}")
    return prefix + name.replace(".", "p")


def persist_result(rid: str, config: dict, examples: list[dict], probs: np.ndarray,
                   info: dict, validation_split: str = "dev") -> dict:
    path = ROOT / "runs" / rid
    path.mkdir(parents=True, exist_ok=True)
    pred = probs.argmax(1) - 1
    save_predictions(path / f"{validation_split}_predictions.csv", examples, pred, probs)
    metrics = evaluate_by_domain(examples, pred)
    write_json(path / f"{validation_split}_metrics.json", metrics)
    write_json(path / f"{validation_split}_transitions.json", transitions(examples, pred))
    result = {"run_id": rid, "config": config, "model_source_hashes": hashes(MODEL_SOURCES),
              "checkpoint": info["checkpoint"], "checkpoint_sha256": sha256(Path(info["checkpoint"])),
              "validation_split": validation_split, "info": info,
              "macro_f1": metrics["all"]["macro_f1"]}
    write_json(path / "run.json", result)
    return result


def saved_run(rid: str, config: dict) -> dict | None:
    path = ROOT / "runs" / rid / "run.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    assert record["config"] == config, "Run ID collision"
    assert record["model_source_hashes"] == hashes(MODEL_SOURCES), "Model source changed; use a new stage directory"
    assert record["checkpoint_sha256"] == sha256(Path(record["checkpoint"]))
    return record


def neural_run(config: dict, train, dev, device: str, prefix: str = "", validation_split="dev") -> dict:
    rid = run_id(config, prefix)
    record = saved_run(rid, config)
    if record:
        return record
    checkpoint = MODELS / f"{rid}.pt"
    probs, info = train_neural(train[1], dev[1], train[0], dev[0], config,
                               ROOT / "runs" / rid, checkpoint, device)
    return persist_result(rid, config, dev[0], probs, info, validation_split)


def linear_run(family: str, c: float, config: dict, train, dev,
               mappings=None, prefix: str = "", validation_split="dev") -> dict:
    cfg = {"family": family, "C": c, "seed": config["seeds"][0]}
    rid = run_id(cfg, prefix)
    record = saved_run(rid, cfg)
    if record:
        return record
    started = time.perf_counter()
    if family in {"L0", "L1"}:
        assert mappings is not None
        features = channel_features(mappings, train[0], family == "L1")
        bundle = {"family": family, "mappings": mappings}
    else:
        scaler = StandardScaler().fit(train[1])
        features = scaler.transform(train[1])
        bundle = {"family": family, "scaler": scaler}
    model = fit_linear(features, np.array([ex["label"] for ex in train[0]]), c, cfg["seed"])
    bundle["model"] = model
    training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probs = linear_predict(bundle, dev[0], dev[1])
    inference_seconds = time.perf_counter() - started
    checkpoint = MODELS / f"{rid}.joblib"
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, checkpoint)
    info = {"checkpoint": str(checkpoint), "training_seconds": training_seconds,
            "dev_classifier_inference_seconds": inference_seconds,
            "trainable_parameters": int(model.coef_.size + model.intercept_.size),
            "input_dimension": features.shape[1], "fit_steps": len(train[0]),
            "iterations": model.n_iter_.tolist(), "device": "cpu",
            "feature_note": "L0/L1 share current fitted mappings; each channel normalized separately"}
    result = persist_result(rid, cfg, dev[0], probs, info, validation_split)
    print(f"{rid} dev={result['macro_f1']:.4f} seconds={training_seconds:.1f}", flush=True)
    return result


def environment(config: dict, device: str) -> None:
    import torch
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers",
                "huggingface-hub", "tokenizers", "safetensors", "datasets", "matplotlib"]
    write_json(ROOT / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
               "packages": {p: importlib.metadata.version(p) for p in packages}, "device": device,
               "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
               "config": config, "data_hashes": hashes([Path("data/processed/train.jsonl"),
                   Path("data/processed/dev.jsonl"), Path("results/data/split_manifest.csv")]),
               "original_test_exposure": "Original M0/M1/M2 test summaries were already reported; this stage is not a fresh confirmatory test."})


def screen(config: dict, device: str) -> None:
    assert not (ROOT / "frozen_manifest.json").exists(), "Search closed after freeze"
    environment(config, device)
    train, dev = load_data("train", config), load_data("dev", config)
    sanity_path = ROOT / "sanity_check.json"
    if not sanity_path.exists():
        write_json(sanity_path, sanity_check(train[1], train[0], config["neural"], device))
    started = time.perf_counter()
    mappings = fit_channels(train[0], config)
    write_json(ROOT / "lexical_feature_cost.json", {"training_vectorizer_fit_seconds": time.perf_counter() - started,
                                                   "dimensions": {k: len(v.vocabulary_) for k, v in mappings.items()}})
    candidates = []
    for family, c in itertools.product(["L0", "L1", "E0"], config["C_grid"]):
        candidates.append(linear_run(family, c, config, train, dev, mappings))
    for family in ["E1", "E2", "E3"]:
        for hidden, lr in itertools.product(config["neural"]["hidden_grid"], config["neural"]["learning_rate_grid"]):
            cfg = neural_config(config, family, hidden, lr, config["seeds"][0],
                                 None if family == "E3" else 3)
            candidates.append(neural_run(cfg, train, dev, device))
    rows = [{"run_id": r["run_id"], **r["config"], "dev_macro_f1": r["macro_f1"],
             "trainable_parameters": r["info"]["trainable_parameters"],
             "selected_epoch": r["info"].get("best_epoch")} for r in candidates]
    pd.DataFrame(rows).to_csv(ROOT / "screening.csv", index=False)
    selected = {}
    for family in ["L0", "L1", "E0", "E1", "E2", "E3"]:
        choices = [r for r in candidates if r["config"]["family"] == family]
        choices.sort(key=lambda r: (-r["macro_f1"], r["info"]["trainable_parameters"], r["run_id"]))
        selected[family] = [choices[0]["run_id"]]
    write_json(ROOT / "selection.json", {"models": selected, "criterion": "development macro-F1; ties smaller capacity then ID",
               "screen_seed": config["seeds"][0], "candidates": [r["run_id"] for r in candidates]})


def record(rid: str) -> dict:
    return json.loads((ROOT / "runs" / rid / "run.json").read_text())


def multiseed(config: dict, device: str) -> None:
    selection = json.loads((ROOT / "selection.json").read_text())
    train, dev = load_data("train", config), load_data("dev", config)
    for family in ["E1", "E2", "E3"]:
        base = record(selection["models"][family][0])["config"]
        selection["models"][family] = [neural_run(dict(base, seed=seed), train, dev, device)["run_id"]
                                        for seed in config["seeds"]]
    # A separate current-only capacity control, no extra hyperparameter search.
    gru_cfg = record(selection["models"]["E3"][0])["config"]
    gru_count = sum(p.numel() for p in build_model(gru_cfg, train[1].shape[1]).parameters())
    width = max(32, round(gru_count / (train[1].shape[1] + 4) / 32) * 32)
    base = dict(record(selection["models"]["E1"][0])["config"], hidden=width)
    selection["models"]["E1wide"] = [neural_run(dict(base, seed=seed), train, dev, device)["run_id"]
                                      for seed in config["seeds"]]
    selection["capacity_control"] = {"hidden": width, "rationale": "nearest multiple-of-32 width matching selected GRU parameter count; current MLP learning rate inherited"}
    write_json(ROOT / "selection.json", selection)


def windows(config: dict, device: str) -> None:
    selection = json.loads((ROOT / "selection.json").read_text())
    train, dev = load_data("train", config), load_data("dev", config)
    strongest = max(["E2", "E3"], key=lambda name: np.mean([record(r)["macro_f1"] for r in selection["models"][name]]))
    base = record(selection["models"][strongest][0])["config"]
    for k in [0, 1, 3, None]:
        name = f"{strongest}_k{'full' if k is None else k}"
        selection["models"][name] = [neural_run(dict(base, seed=seed, window=k), train, dev, device)["run_id"]
                                     for seed in config["seeds"]]
    # Required matched three-step GRU even if pooled history wins development.
    base = record(selection["models"]["E3"][0])["config"]
    selection["models"]["E3_k3"] = [neural_run(dict(base, seed=seed, window=3), train, dev, device)["run_id"]
                                    for seed in config["seeds"]]
    base = record(selection["models"]["E2"][0])["config"]
    selection["models"]["E2_kfull"] = [neural_run(dict(base, seed=seed, window=None), train, dev, device)["run_id"]
                                       for seed in config["seeds"]]
    selection["matched_full_pool_rationale"] = "Development k=3 GRU did not beat pooled k=3; add full-prefix pooled control at unchanged E2 hyperparameters to separate longer information from recurrence. No encoder or parameter search."
    selection["history_sweep_family"] = strongest
    selection["history_sweep_rationale"] = "highest mean development macro-F1 of E2/E3; fixed selected hidden size and learning rate across k"
    write_json(ROOT / "selection.json", selection)


def cross_validate(config: dict, device: str) -> None:
    selection = json.loads((ROOT / "selection.json").read_text())
    train = load_data("train", config)
    # Fixed three-model shortlist: best lexical, nonlinear current, strongest history.
    mean = lambda name: np.mean([record(r)["macro_f1"] for r in selection["models"][name]])
    lexical = max(["L0", "L1"], key=mean)
    current = max(["E1", "E1wide"], key=mean)
    historical = max(["E2", "E3"], key=mean)
    shortlist = [lexical, current, historical]
    if "E2_kfull" in selection["models"]:
        shortlist.append("E2_kfull")
    write_json(ROOT / "validation_selection.json", {"shortlist": shortlist,
               "rationale": "Original fixed shortlist: best development lexical, nonlinear current, and core historical approaches. Full-prefix pooled MLP added as a fixed matched-information control after its development run, without changing original choices or doing a fold hyperparameter search.",
               "seed": config["seeds"][0], "early_stopping": "fold validation; additional selection evidence, not independent test"})
    rows, manifest = [], []
    for fold, (train_indices, valid_indices) in enumerate(grouped_folds(train[0], config["seeds"][0]), 1):
        fit = ([train[0][i] for i in train_indices], train[1][train_indices])
        val = ([train[0][i] for i in valid_indices], train[1][valid_indices])
        for index in valid_indices:
            ex = train[0][index]
            manifest.append({"example_id": ex["example_id"], "leakage_group_id": ex["leakage_group_id"],
                             "task_id": ex["task_id"], "domain": ex["domain"], "fold": fold})
        needs_mapping = any(record(selection["models"][name][0])["config"]["family"] in {"L0", "L1"}
                            and not (ROOT / "runs" / run_id(record(selection["models"][name][0])["config"], f"cv{fold}_") / "run.json").exists()
                            for name in shortlist)
        mappings = fit_channels(fit[0], config) if needs_mapping else None
        for name in shortlist:
            base = record(selection["models"][name][0])["config"]
            prefix = f"cv{fold}_"
            if base["family"] in {"L0", "L1"}:
                result = linear_run(base["family"], base["C"], config, fit, val, mappings,
                                    prefix, validation_split="fold_validation")
            else:
                # One fixed seed; within-fold early stopping, explicitly selection evidence.
                result = neural_run(base, fit, val, device, prefix, validation_split="fold_validation")
            rows.append({"model": name, "fold": fold, "run_id": result["run_id"],
                         "macro_f1": result["macro_f1"], "training_steps": len(fit[0]),
                         "validation_steps": len(val[0]), "training_groups": len({e["leakage_group_id"] for e in fit[0]}),
                         "validation_groups": len({e["leakage_group_id"] for e in val[0]})})
    pd.DataFrame(rows).to_csv(ROOT / "grouped_validation.csv", index=False)
    pd.DataFrame(manifest).to_csv(ROOT / "fold_manifest.csv", index=False)


def freeze(config: dict) -> None:
    assert not (ROOT / "frozen_manifest.json").exists()
    for required in ["grouped_validation.csv", "dev_summary.csv", "manual_review.json", "analysis_plan.json"]:
        assert (ROOT / required).exists(), f"Complete development deliverable first: {required}"
    review = json.loads((ROOT / "manual_review.json").read_text())
    sample = read_jsonl(ROOT / "sampled_dev_disagreements.jsonl")
    assert len(sample) >= 12
    assert {r["example_id"] for r in review["examples"]} == {r["example_id"] for r in sample}
    assert all(r["observation"] and r["limits"] for r in review["examples"])
    selection = json.loads((ROOT / "selection.json").read_text())
    checkpoints = [Path(record(rid)["checkpoint"]) for ids in selection["models"].values() for rid in ids]
    sources = list(Path("src/agent_error").glob("*.py")) + [CONFIG]
    data = [Path(f"data/processed/{split}.jsonl") for split in ["train", "dev", "test"]]
    representation_files = [Path(config["encoder"]["path"]) / filename for filename in
                            ["model.safetensors", "config.json", "tokenizer.json", "sentence_bert_config.json"]]
    representation_files += [Path(json.loads((ROOT / "representations" / f"{split}_embedding_manifest.json").read_text())["artifact"])
                             for split in ["train", "dev"]]
    manifest = {"config": config, "selection": selection,
                "source_hashes": hashes(sources), "data_hashes": hashes(data),
                "checkpoint_hashes": hashes(checkpoints),
                "representation_hashes": hashes(representation_files),
                "analysis_hashes": hashes([ROOT / f for f in ["analysis_plan.json", "manual_review.json", "selection.json", "grouped_validation.csv"]]),
                "split_manifest_hash": sha256(Path("results/data/split_manifest.csv")),
                "frozen_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "test_exposure": "Original baseline test metrics previously reported. This is a single additional predeclared round, not a pristine confirmatory evaluation.",
                "seed_policy": "all three fixed seeds reported individually and as mean/sample SD; no probability ensemble",
                "refit_policy": "No refitting on development; selected training-only checkpoints retained."}
    write_json(ROOT / "frozen_manifest.json", manifest)
    print("Frozen experiment manifest written; search is closed.")


def final_test(config: dict, device: str) -> None:
    manifest_path = ROOT / "frozen_manifest.json"
    frozen = json.loads(manifest_path.read_text())
    for key in ["source_hashes", "data_hashes", "checkpoint_hashes", "analysis_hashes", "representation_hashes"]:
        for path, expected in frozen[key].items():
            assert sha256(Path(path)) == expected, f"Frozen input changed: {path}"
    assert frozen["split_manifest_hash"] == sha256(Path("results/data/split_manifest.csv"))
    assert config == frozen["config"]
    started = ROOT / "test_started.json"
    assert not started.exists(), "Final evaluation already started; no test-driven reruns"
    write_json(started, {"frozen_manifest_sha256": sha256(manifest_path), "started_utc": pd.Timestamp.now(tz="UTC").isoformat()})
    generate("test", config["encoder"], ROOT / "representations", device, permit_test=True)
    examples, u = load_data("test", config, permit_test=True)
    seed_everything(config["seeds"][0])
    ids = sorted({rid for runs in frozen["selection"]["models"].values() for rid in runs})
    for rid in ids:
        item = record(rid)
        checkpoint = Path(item["checkpoint"])
        started_time = time.perf_counter()
        if checkpoint.suffix == ".joblib":
            probs = linear_predict(joblib.load(checkpoint), examples, u)
        else:
            probs = predict_checkpoint(checkpoint, u, examples, device)
        seconds = time.perf_counter() - started_time
        path = ROOT / "runs" / rid
        save_predictions(path / "test_predictions.csv", examples, probs.argmax(1) - 1, probs)
        write_json(path / "test_metrics.json", evaluate_by_domain(examples, probs.argmax(1) - 1))
        write_json(path / "test_transitions.json", transitions(examples, probs.argmax(1) - 1))
        write_json(path / "test_cost.json", {"classifier_load_and_inference_seconds": seconds, "n_steps": len(examples)})
        print(f"Final test completed: {rid}", flush=True)
    write_json(ROOT / "test_completed.json", {"run_ids": ids, "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                                                "frozen_manifest_sha256": sha256(manifest_path)})
    from .history_reporting import analyze
    analyze("test", config, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "screen", "seeds", "windows", "cv", "analyze", "freeze", "test"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--family", choices=["E1", "E2", "E3"], default="E1")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=467)
    parser.add_argument("--window", default="3", help="Number of preceding steps, or full")
    args = parser.parse_args()
    globals().update(ROOT=args.output, MODELS=args.models, CONFIG=args.config)
    ROOT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    if args.command in {"screen", "seeds", "windows", "cv", "train"}:
        assert not (ROOT / "frozen_manifest.json").exists(), "Search is frozen"
    if args.command == "train":
        window = None if args.window == "full" else int(args.window)
        cfg = neural_config(config, args.family, args.hidden, args.lr, args.seed, window)
        neural_run(cfg, load_data("train", config), load_data("dev", config), args.device)
    elif args.command == "analyze":
        from .history_reporting import analyze
        analyze("dev", config, ROOT)
    elif args.command == "freeze":
        freeze(config)
    else:
        {"screen": screen, "seeds": multiseed, "windows": windows, "cv": cross_validate,
         "test": final_test}[args.command](config, args.device)


if __name__ == "__main__":
    main()
