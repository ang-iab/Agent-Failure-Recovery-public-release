"""Freeze, execute and evaluate exactly two additional seeds of existing models."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .common import ART, BASE, CONFIG, OUT, bank_id, bind_legacy, check_frozen, matrix, read, sha, verify_bank_sources


def seed_provenance() -> dict:
    paths = set(Path("configs").rglob("*.json"))
    for pattern in ["*/banks/*/started.json", "*/runs/*/config.json", "*/protocol.json", "*/protocol_freeze.json"]:
        paths.update(Path("results").glob(pattern))
    hits = []

    def inspect(value, location=""):
        found = []
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "seed" and item in (470, 471):
                    found.append([location + "." + key, item])
                if key in ("seeds", "training_seeds", "development_seeds") and isinstance(item, list) and any(s in (470, 471) for s in item):
                    found.append([location + "." + key, item])
                found.extend(inspect(item, location + "." + key))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                found.extend(inspect(item, location + f"[{i}]"))
        return found

    # This stage's proposed config/protocol are declarations, not prior results.
    paths = {p for p in paths if p != CONFIG and OUT not in p.parents}
    for path in sorted(paths):
        found = inspect(read(path))
        if found:
            hits.append({"path": str(path), "fields": found})
    directory_hits = [str(p) for base in ("results", "artifacts") for p in Path(base).glob("*/banks/*")
                      if re.search(r"__seed47[01]__", p.name) and OUT not in p.parents and ART not in p.parents]
    doc_hits = []
    for path in Path("docs").glob("*.md"):
        if path.name.startswith("five_seed"):
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"seed[s]?[^\n]{0,35}\b47[01]\b|__seed47[01]__", line):
                doc_hits.append({"path": str(path), "line": number, "text": line})
    return {"metadata_files_checked": len(paths), "metadata_sha256": {str(p): sha(p) for p in sorted(paths)},
            "seed_field_hits": hits, "bank_directory_hits": directory_hits, "documentation_hits": doc_hits,
            "active_conversation_relevant_results_previously_inspected": False,
            "limitation": "Local recorded evidence only; cannot rule out unrecorded or external inspections. Seeds fixed by user, never selected on scores."}


def preflight() -> None:
    bind_legacy()
    from agent_error.final_consistency.common import ScopedData, once, event
    from agent_error.evidence.memory import ROOT as memory_root
    cfg = read(CONFIG)
    matrix(cfg)
    assert not (OUT / "protocol_freeze.json").exists()
    original = read(BASE / "protocol_freeze.json")
    for path, expected in original["source_hashes"].items():
        assert sha(Path(path)) == expected, path
    # Analysis/review files were added while original banks ran. All fitting
    # sources stayed identical; actual selection/evaluation used this later freeze.
    selected_sources = read(BASE / "selection_manifest.json")["analysis_source_hashes"]
    for path, expected in selected_sources.items():
        assert sha(Path(path)) == expected, path
    for key in ("learning_rates", "epochs", "early_stopping", "calibration_targets", "bootstrap_replicates", "bootstrap_seed"):
        assert cfg[key] == original["configuration"][key], key
    assert set(original["data_hashes"]) == {"train", "dev"}
    cache_hashes = {}
    for split, expected in original["data_hashes"].items():
        path = Path("data/processed") / f"{split}.jsonl"
        assert sha(path) == expected, path
        cache_hashes[str(path)] = expected
    history = read(Path("results/history_models/frozen_manifest.json"))
    for path, expected in history["representation_hashes"].items():
        if Path(path).name in ("train.npz", "dev.npz"):
            assert sha(Path(path)) == expected, path
            cache_hashes[path] = expected
    old_memory = read(Path("results/evidence_selection/frozen_shortlist.json"))["preprocessing"]["candidate_config"]
    assert Path(old_memory["artifact"]) == memory_root
    for name in ("candidates.npz", "vectors.npy", "complete.json"):
        path = memory_root / name
        expected = old_memory["artifact_hashes"][name]
        assert sha(path) == expected, path
        cache_hashes[str(path)] = expected
    feature = read(BASE / "feature_manifest.json")
    assert sha(BASE / "feature_manifest.json") == original["feature_manifest_sha256"]
    for name, expected in feature["files"].items():
        path = Path(feature["root"]) / name
        assert sha(path) == expected, path
        cache_hashes[str(path)] = expected
    for name in ("feature_manifest.json", "partitions.json", "partition_manifest.csv"):
        shutil.copy2(BASE / name, OUT / name)
    data = ScopedData()
    data.validate()
    choices = [c for c in read(BASE / "selection_manifest.json")["choices"]
               if c["family"] in cfg["families"] and c["plan"] in cfg["plans"]]
    assert len(choices) == 36 and {c["seed"] for c in choices} == set(cfg["retained_seeds"])
    banks, seconds, sizes = [], [], []
    for plan in cfg["plans"]:
        fit, ef = data.load(plan, "fit")
        sel, es = data.load(plan, "selection")
        for family in cfg["families"]:
            for seed in cfg["retained_seeds"]:
                for rate in cfg["learning_rates"]:
                    bid = bank_id((plan, family, seed, rate))
                    path = BASE / "banks" / bid
                    start, done = read(path / "started.json"), read(path / "complete.json")
                    assert start["fit_ids"] == [e["example_id"] for e in ef]
                    assert start["selection_ids"] == [e["example_id"] for e in es]
                    additional_sources = verify_bank_sources(start["source_hashes"], original["source_hashes"])
                    assert start["feature_manifest_sha256"] == sha(OUT / "feature_manifest.json")
                    assert start["partition_sha256"] == sha(OUT / "partition_manifest.csv")
                    assert done["epochs_run"] == 20 and len(done["candidates"]) == 20
                    expected_config = dict(family=family, seed=seed, learning_rate=rate, hidden=64, dropout=.2,
                                           epochs=20, batch_size=64, weight_decay=1e-4, gradient_clip=1.,
                                           early_stopping=False, device="cpu", threads=2)
                    assert done["config"] == start["config"] == expected_config
                    for candidate in done["candidates"]:
                        for field in ("checkpoint", "selection_probability_path"):
                            hash_field = "checkpoint_sha256" if field == "checkpoint" else "selection_probability_sha256"
                            assert sha(Path(candidate[field])) == candidate[hash_field], candidate[field]
                        sizes.append(Path(candidate["checkpoint"]).stat().st_size)
                    seconds.append(done["training_and_selection_seconds"])
                    banks.append({"bank_id": bid, "path": str(path / "complete.json"), "sha256": sha(path / "complete.json"),
                                  "all_frozen_fitting_sources_identical": True,
                                  "later_non_fitting_sources_recorded_at_bank_start": additional_sources})
    old_complete = read(BASE / "outer_complete.json")
    retained_files = {}
    for c in choices:
        cid = c["candidate_id"]
        # Freeze old authorized outputs by bytes. No new C/E inference or thresholds.
        for path in [Path(old_complete["predictions"][cid]), BASE / "selected" / cid / "metrics.json"]:
            retained_files[str(path)] = sha(path)
    for name in ("selection_manifest.json", "calibration_manifest.json", "outer_complete.json", "pooled_summary.csv", "pooled_seed_metrics.csv", "paired_intervals.json"):
        retained_files[str(BASE / name)] = sha(BASE / name)
    provenance = seed_provenance()
    once(OUT / "seed_provenance.json", provenance)
    free = shutil.disk_usage(Path.cwd()).free
    estimated_bytes = int(48 * 20 * statistics.mean(sizes))
    assert free > 3 * estimated_bytes, "Insufficient disk reserve; no scope expansion"
    resource_info = {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                     "cpu_affinity": len(os.sched_getaffinity(0)), "load_average": os.getloadavg(), "disk_free_bytes": free,
                     "memory": {line.split(":")[0]: line.split(":")[1].strip() for line in Path("/proc/meminfo").read_text().splitlines()
                                if line.startswith(("MemTotal:", "MemAvailable:"))},
                     "matching_original_banks": 72, "mean_original_bank_process_seconds": statistics.mean(seconds),
                     "estimated_training_process_seconds": 48 * statistics.mean(seconds),
                     "ideal_three_worker_training_wall_seconds": 48 * statistics.mean(seconds) / 3,
                     "estimated_checkpoint_bytes": estimated_bytes,
                     "estimate_caveat": "Historical fitting/S/serialization costs; startup, cache reads, calibration, E and analysis are additional; no guaranteed runtime."}
    once(OUT / "preflight.json", {"resources": resource_info, "cache_hashes": cache_hashes,
                                  "cache_rebuild_required": False, "complete_component_partitions_verified": True})
    once(OUT / "reuse_manifest.json", {"banks": banks, "choices": choices, "retained_output_sha256": retained_files,
                                       "original_banks_reused": 72, "selected_models_reused": 36,
                                       "original_selection_and_evaluation_source_hashes": selected_sources,
                                       "source_inventory_note": "All original frozen fitting sources match. Later banks additionally inventoried analysis/evaluation/review/reproduction/verification files, which banks do not import. Current evaluation/analysis match the original all-choice selection freeze exactly.",
                                       "reused_fits_are_not_new_independent_runs": True})
    sources = dict(selected_sources)
    for directory in ("src/agent_error/five_seed_robustness", "src/agent_error/monitoring", "src/agent_error/episodes"):
        sources.update({str(p): sha(p) for p in Path(directory).glob("*.py")})
    for name in (str(CONFIG), "docs/five_seed_robustness_protocol.md", "src/agent_error/final_consistency/banks.py",
                 "src/agent_error/history_neural.py", "src/agent_error/evaluation.py", "src/agent_error/evidence/memory.py"):
        sources[name] = sha(Path(name))
    once(OUT / "protocol_freeze.json", {"configuration": cfg, "source_hashes": sources,
                                        "feature_manifest_sha256": sha(OUT / "feature_manifest.json"),
                                        "partitions_sha256": sha(OUT / "partitions.json"),
                                        "partition_manifest_sha256": sha(OUT / "partition_manifest.csv"),
                                        "reuse_manifest_sha256": sha(OUT / "reuse_manifest.json"),
                                        "seed_provenance_sha256": sha(OUT / "seed_provenance.json"),
                                        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                        "post_hoc_exploratory": True, "new_banks_started": 0})
    event("five_seed_protocol", "frozen", new_banks=48, retained_seeds=cfg["retained_seeds"], added_seeds=cfg["added_seeds"])
    print(json.dumps(resource_info, indent=2), flush=True)


def train() -> None:
    bind_legacy()
    from agent_error.final_consistency.common import once, event
    cfg = check_frozen()["configuration"]
    assert not (OUT / "selection_manifest.json").exists()
    jobs = matrix(cfg)
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    start = time.perf_counter()

    def run(job):
        bid = bank_id(job)
        if (OUT / "banks" / bid / "complete.json").exists():
            return {"bank_id": bid, "status": "retained", "returncode": 0}
        plan, family, seed, rate = job
        command = [sys.executable, "-m", "agent_error.final_consistency.banks", "--plan", plan,
                   "--family", family, "--seed", str(seed), "--rate", str(rate)]
        t = time.perf_counter()
        with (logs / f"{bid}.log").open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        entry = {"bank_id": bid, "status": "complete" if result.returncode == 0 else "failed",
                 "returncode": result.returncode, "command": command, "wall_seconds": time.perf_counter() - t}
        event("five_seed_bank_command", entry["status"], **{k: v for k, v in entry.items() if k != "status"})
        print(bid, entry["status"], round(entry["wall_seconds"], 2), flush=True)
        return entry

    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["max_parallel_workers"]) as pool:
        records = list(pool.map(run, jobs))
    report = {"commands": records, "orchestration_wall_seconds": time.perf_counter() - start,
              "workers": cfg["max_parallel_workers"], "failed": sum(r["returncode"] != 0 for r in records)}
    once(OUT / "training_execution.json", report)
    assert report["failed"] == 0, "Preserve failures and diagnose; do not substitute seeds"
    assert len(list((OUT / "banks").glob("*/complete.json"))) == 48


def select() -> None:
    bind_legacy()
    from agent_error.final_consistency.common import once, event
    cfg = check_frozen()["configuration"]
    choices, banks = [], []
    for plan in cfg["plans"]:
        for family in cfg["families"]:
            for seed in cfg["added_seeds"]:
                candidates = []
                for rate in cfg["learning_rates"]:
                    bid = bank_id((plan, family, seed, rate))
                    path = OUT / "banks" / bid / "complete.json"
                    b = read(path)
                    assert b["epochs_run"] == 20 and len(b["candidates"]) == 20
                    assert [c["epoch"] for c in b["candidates"]] == list(range(1, 21))
                    for c in b["candidates"]:
                        assert sha(Path(c["checkpoint"])) == c["checkpoint_sha256"]
                        assert sha(Path(c["selection_probability_path"])) == c["selection_probability_sha256"]
                    banks.append({"bank_id": bid, "path": str(path), "sha256": sha(path)})
                    candidates.extend(b["candidates"])
                assert len({c["selection_ids_hash"] for c in candidates}) == 1
                chosen = min(candidates, key=lambda c: (-c["macro_f1"], c["learning_rate"], c["epoch"], c["candidate_id"]))
                choices.append({**chosen, "reuse": False, "reused_from_three_seed": False})
    old = read(OUT / "reuse_manifest.json")["choices"]
    choices += [{**c, "reused_from_three_seed": True} for c in old]
    assert len(choices) == 60 and len(banks) == 48
    once(OUT / "candidate_bank_manifest.json", {"new_banks": banks, "reused_banks": read(OUT / "reuse_manifest.json")["banks"],
                                               "new_candidates": 960, "old_candidates": 1440})
    once(OUT / "selection_manifest.json", {"choices": choices, "selector": cfg["selector"],
                                          "all_new_choices_frozen_before_C": True,
                                          "candidate_bank_sha256": sha(OUT / "candidate_bank_manifest.json"),
                                          "protocol_freeze_sha256": sha(OUT / "protocol_freeze.json")})
    event("five_seed_selection", "frozen", new_choices=24, retained_choices=36)


def calibrate() -> None:
    bind_legacy()
    import torch
    from agent_error.evidence.training import MemoryInputs
    from agent_error.final_consistency.common import ScopedData, once, event
    from agent_error.final_consistency.evaluate import predict_selected
    from agent_error.monitoring.selection import threshold
    cfg = check_frozen()["configuration"]
    assert not (OUT / "calibration_manifest.json").exists()
    choices = read(OUT / "selection_manifest.json")["choices"]
    old = read(BASE / "calibration_manifest.json")["items"]
    data = ScopedData()
    torch.set_num_threads(2)
    memory = MemoryInputs(data.u, "cpu")
    items = {}
    for c in choices:
        cid = c["candidate_id"]
        if c["reused_from_three_seed"]:
            items[cid] = old[cid]
            continue
        ex, p, seconds, _ = predict_selected(data, c, "calibration", memory)
        items[cid] = {"checkpoint_sha256": c["checkpoint_sha256"], "calibration_ids": [e["example_id"] for e in ex],
                      "calibration_components": sorted({e["leakage_group_id"] for e in ex}),
                      "thresholds": {str(a): threshold(ex, p[:, 0], a) for a in cfg["calibration_targets"]},
                      "seconds": seconds, "reused_predictions": False}
    once(OUT / "calibration_manifest.json", {"items": items, "selection_sha256": sha(OUT / "selection_manifest.json"),
                                            "targets": cfg["calibration_targets"], "strict_comparison": True,
                                            "all_new_thresholds_frozen_before_E": True, "old_thresholds_unchanged": True})
    event("five_seed_calibration", "frozen", new_models=24, reused_models=36)


def evaluate() -> None:
    bind_legacy()
    import torch
    from agent_error.evidence.training import MemoryInputs
    from agent_error.evaluation import evaluate_by_domain
    from agent_error.history_analysis import transitions
    from agent_error.final_consistency.common import ScopedData, once, event
    from agent_error.final_consistency.evaluate import predict_selected, frame
    from agent_error.monitoring.evaluate import monitored
    cfg = check_frozen()["configuration"]
    assert not (OUT / "outer_complete.json").exists(), "Use saved outputs; outer inference runs once"
    choices = read(OUT / "selection_manifest.json")["choices"]
    cal = read(OUT / "calibration_manifest.json")
    assert cal["selection_sha256"] == sha(OUT / "selection_manifest.json")
    original = read(BASE / "outer_complete.json")
    data = ScopedData()
    torch.set_num_threads(2)
    memory = MemoryInputs(data.u, "cpu")
    paths, metrics = {}, {}
    for c in choices:
        cid = c["candidate_id"]
        if c["reused_from_three_seed"]:
            paths[cid] = original["predictions"][cid]
            metrics[cid] = str(BASE / "selected" / cid / "metrics.json")
            continue
        ex, p, seconds, _ = predict_selected(data, c, "evaluation", memory)
        dest = OUT / "selected" / cid
        dest.mkdir(parents=True, exist_ok=True)
        f = frame(ex, p, c, cal["items"][cid])
        f.to_csv(dest / "evaluation_predictions.csv", index=False)
        once(dest / "metrics.json", {"classification": evaluate_by_domain(ex, p.argmax(1) - 1),
                                     "argmax_transitions": transitions(ex, p.argmax(1) - 1),
                                     "monitoring": {str(a): monitored(ex, p, cal["items"][cid]["thresholds"][str(a)]["threshold"])
                                                    for a in cfg["calibration_targets"]},
                                     "inference_seconds": seconds, "reused_predictions": False, "partition": "evaluation"})
        paths[cid] = str(dest / "evaluation_predictions.csv")
        metrics[cid] = str(dest / "metrics.json")
    once(OUT / "outer_complete.json", {"predictions": paths, "metrics": metrics,
                                      "selection_sha256": sha(OUT / "selection_manifest.json"),
                                      "calibration_sha256": sha(OUT / "calibration_manifest.json"),
                                      "new_outer_inferences": 24, "retained_outer_predictions": 36, "test_access": False})
    event("five_seed_outer", "complete", new_inferences=24, reused=36)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "train", "select", "calibrate", "evaluate"])
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        globals()[args.command]()
    except Exception as exc:
        bind_legacy()
        from agent_error.final_consistency.common import event
        event("five_seed_phase", "failed", phase=args.command, error=repr(exc), seconds=time.perf_counter() - started)
        raise
    from agent_error.final_consistency.common import event
    event("five_seed_phase", "complete", phase=args.command, seconds=time.perf_counter() - started)


if __name__ == "__main__":
    main()
