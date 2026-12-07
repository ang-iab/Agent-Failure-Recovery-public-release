"""Train/select on development; finalize choices; evaluate the held-out test once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from .data import model_text
from .evaluation import evaluate, paired_group_bootstrap
from .io import read_jsonl, sha256, write_json, write_jsonl
from .models import classifier, fit_majority, predict, vectorizer
from .outputs import comparison_table, save_evaluation

CORE_FILES = ["data.py", "splitting.py", "prepare.py", "models.py", "evaluation.py", "experiment.py", "io.py"]


def source_hashes() -> dict[str, str]:
    return {name: sha256(Path(__file__).parent / name) for name in CORE_FILES}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_split(path: Path, split: str, manifest: dict) -> list[dict]:
    file = path / f"{split}.jsonl"
    assert sha256(file) == manifest["splits"][split]["sha256"], "Processed data changed"
    rows = read_jsonl(file)
    assert all(r["split"] == split for r in rows)
    return rows


def sanity_check(train: list[dict], config: dict) -> dict:
    """Overfit 30 distinct training texts, balanced across all three classes."""
    rng = np.random.default_rng(config["seed"])
    selected, seen = [], set()
    for label in [-1, 0, 1]:
        candidates = [e for e in train if e["label"] == label]
        count = 0
        for i in rng.permutation(len(candidates)):
            e = candidates[i]
            text = model_text(e, True)
            if text in seen:
                continue
            selected.append(e)
            seen.add(text)
            count += 1
            if count == 10:
                break
        assert count == 10
    vec = vectorizer(config)
    features = vec.fit_transform([model_text(e, True) for e in selected])
    labels = np.array([e["label"] for e in selected])
    model = classifier(config, 10000.0).fit(features, labels)
    accuracy = accuracy_score(labels, model.predict(features))
    assert accuracy >= .95, f"Overfitting sanity check failed: {accuracy}"
    return {"n": len(selected), "training_accuracy": float(accuracy), "C": 10000.0,
            "example_ids": [e["example_id"] for e in selected],
            "purpose": "Training-only pipeline check; never a validation or test result."}


def sample_errors(dev: list[dict], predictions: dict, config: dict, output: Path) -> None:
    rng = np.random.default_rng(config["seed"])
    m2 = predictions["M2"][0]
    selected = []
    for domain in sorted({e["domain"] for e in dev}):
        used = set()
        for label in [-1, 0, 1]:
            candidates = [i for i, e in enumerate(dev) if e["domain"] == domain and e["label"] == label
                          and m2[i] != label and e["trajectory_id"] not in used]
            if not candidates:
                continue
            index = int(rng.choice(candidates))
            example = dict(dev[index])
            used.add(example["trajectory_id"])
            for name in ["M1", "M2"]:
                pred, probs = predictions[name]
                example[name] = {"prediction": int(pred[index]),
                                 "probabilities": {str(y): float(p) for y, p in zip([-1, 0, 1], probs[index])}}
            selected.append(example)
    write_jsonl(output / "sampled_dev_errors.jsonl", selected)
    pd.DataFrame([{k: e[k] for k in ["example_id", "domain", "label", "message_index"]}
                  | {"M1_prediction": e["M1"]["prediction"], "M2_prediction": e["M2"]["prediction"]}
                 for e in selected]).to_csv(output / "sampled_dev_error_index.csv", index=False)


def train(args: argparse.Namespace, config: dict, manifest: dict) -> None:
    if (args.output / "selection.json").exists():
        raise FileExistsError("Completed run exists. Use a new --output and --models for reproduction.")
    train_rows = load_split(args.data, "train", manifest)
    dev = load_split(args.data, "dev", manifest)
    assert not {e["leakage_group_id"] for e in train_rows} & {e["leakage_group_id"] for e in dev}
    write_json(args.output / "sanity_check.json", sanity_check(train_rows, config))
    y_train = np.array([e["label"] for e in train_rows])
    predictions, chosen, candidates = {}, {}, []
    bundle = fit_majority(y_train)
    joblib.dump(bundle, args.models / "M0.joblib")
    predictions["M0"] = predict(bundle, dev)
    chosen["M0"] = {"majority_label": int(bundle["model"].predict([[0]])[0])}
    for name, history in [("M1", False), ("M2", True)]:
        start = time.perf_counter()
        texts = [model_text(e, history) for e in train_rows]
        vec = vectorizer(config)
        x_train = vec.fit_transform(texts)  # ONLY training fits vocabulary and IDF.
        x_dev = vec.transform([model_text(e, history) for e in dev])
        logging.info("%s: train=%s, dev=%s, vocabulary=%d", name, x_train.shape, x_dev.shape, len(vec.vocabulary_))
        best_score, best_bundle = -1.0, None
        for c in sorted(config["C_grid"]):
            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model = classifier(config, c).fit(x_train, y_train)
            convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            if convergence:
                raise RuntimeError(f"Unconverged model {name} C={c}: {convergence}")
            scores = evaluate(dev, model.predict(x_dev))
            candidate = {"model": name, "C": c, "dev_macro_f1": scores["macro_f1"],
                         "dev_accuracy": scores["accuracy"], "iterations": int(model.n_iter_.max()),
                         "fit_seconds": time.perf_counter() - fit_start,
                         **{f"dev_f1_{y}": scores["per_class"][str(y)]["f1"] for y in [-1, 0, 1]}}
            candidates.append(candidate)
            logging.info("%s", candidate)
            if scores["macro_f1"] > best_score:  # ties retain the smaller C
                best_score = scores["macro_f1"]
                best_bundle = {"vectorizer": vec, "model": model, "history": history}
                chosen[name] = {"C": c, "dev_macro_f1": best_score, "vocabulary_size": len(vec.vocabulary_)}
        joblib.dump(best_bundle, args.models / f"{name}.joblib")
        predictions[name] = predict(best_bundle, dev)
        chosen[name]["total_seconds"] = time.perf_counter() - start
    pd.DataFrame(candidates).to_csv(args.output / "hyperparameters.csv", index=False)
    save_evaluation(args.output, "dev", predictions, dev)
    comparison_table(args.output)
    sample_errors(dev, predictions, config, args.output)
    write_json(args.output / "dev_history_difference.json", paired_group_bootstrap(
        dev, predictions["M1"][0], predictions["M2"][0], config["seed"], config["bootstrap_replicates"]))
    selection = {"selected_at_utc": timestamp(), "criterion": "dev macro-F1 across [-1,0,1]; smaller C on ties",
                 "config": config, "chosen": chosen, "processed_manifest": manifest,
                 "source_sha256": source_hashes(), "test_predictions_computed": False,
                 "models": {name: {"path": str(args.models / f"{name}.joblib"),
                                    "sha256": sha256(args.models / f"{name}.joblib")} for name in chosen}}
    write_json(args.output / "selection.json", selection)
    logging.info("Development selection complete. Test data have not been loaded by training.")


def finalize(args: argparse.Namespace) -> None:
    assert args.review and args.review.exists(), "Provide the completed qualitative development review"
    selection = json.loads((args.output / "selection.json").read_text())
    assert selection["source_sha256"] == source_hashes(), "Core source changed since selection"
    review = json.loads(args.review.read_text())
    sampled = {e["example_id"] for e in read_jsonl(args.output / "sampled_dev_errors.jsonl")}
    reviewed = {e["example_id"] for e in review["examples"]}
    assert sampled == reviewed and all(e["observation"] for e in review["examples"])
    assert len(review["proposed_improvements"]) >= 2
    assert not (args.output / "finalized.json").exists(), "Already finalized"
    write_json(args.output / "finalized.json", {"finalized_at_utc": timestamp(),
               "selection_sha256": sha256(args.output / "selection.json"),
               "review_path": str(args.review), "review_sha256": sha256(args.review),
               "statement": "Preprocessing, model choices and development review fixed before test evaluation."})
    logging.info("Choices finalized; held-out test evaluation can now run once.")


def test(args: argparse.Namespace, config: dict, manifest: dict) -> None:
    final = json.loads((args.output / "finalized.json").read_text())
    assert final["selection_sha256"] == sha256(args.output / "selection.json")
    assert final["review_sha256"] == sha256(Path(final["review_path"]))
    selection = json.loads((args.output / "selection.json").read_text())
    assert selection["config"] == config and selection["processed_manifest"] == manifest
    assert selection["source_sha256"] == source_hashes(), "Core source changed after model selection"
    if (args.output / "test_evaluation_started.json").exists():
        raise FileExistsError("Test evaluation already started for this frozen run; do not tune on test.")
    bundles = {}
    for name, info in selection["models"].items():
        assert sha256(Path(info["path"])) == info["sha256"]
        bundles[name] = joblib.load(info["path"])
    write_json(args.output / "test_evaluation_started.json", {"started_at_utc": timestamp(),
                                                            "selection_sha256": final["selection_sha256"]})
    examples = load_split(args.data, "test", manifest)
    predictions = {name: predict(bundle, examples) for name, bundle in bundles.items()}
    save_evaluation(args.output, "test", predictions, examples)
    frame = comparison_table(args.output)
    write_json(args.output / "test_history_difference.json", paired_group_bootstrap(
        examples, predictions["M1"][0], predictions["M2"][0], config["seed"], config["bootstrap_replicates"]))
    write_json(args.output / "test_evaluation_completed.json", {"completed_at_utc": timestamp(),
                 "selection_sha256": final["selection_sha256"], "refit_on_development": False})
    logging.info("\n%s", frame[frame.domain == "all"][["split", "model", "macro_f1", "accuracy"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "finalize", "test"])
    parser.add_argument("--config", type=Path, default=Path("configs/midterm.json"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/midterm"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models/midterm"))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.output / f"{args.stage}.log")])
    config = json.loads(args.config.read_text())
    manifest = json.loads((args.data / "manifest.json").read_text())
    assert manifest["config"] == config, "Config changed: regenerate processed data"
    if args.stage == "train":
        write_json(args.output / "environment.json", {"python": platform.python_version(),
                   "platform": platform.platform(), "blas_threads": 1,
                   "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy",
                   "scikit-learn", "datasets", "huggingface-hub", "matplotlib", "joblib", "pytest"]}})
    with threadpool_limits(limits=1):
        if args.stage == "train":
            train(args, config, manifest)
        elif args.stage == "finalize":
            finalize(args)
        else:
            test(args, config, manifest)


if __name__ == "__main__":
    main()
