"""Fixed five-seed pooling and paired component intervals; no model fitting."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import BASE, OUT, bind_legacy, check_frozen, read, sha


def aligned_stats(frames: dict, families: list[str], seeds: list[int], target: float):
    from agent_error.monitoring.analysis import statistics
    arrays, expected_groups, expected_rows = {}, None, None
    for family in families:
        values = []
        for seed in seeds:
            frame = frames[family, seed]
            rows = frame[["example_id", "leakage_group_id", "label", "trajectory_id", "step_index"]]
            if expected_rows is None:
                expected_rows = rows
            else:
                pd.testing.assert_frame_equal(rows, expected_rows)
            groups, stats = statistics(frame, target)
            if expected_groups is None:
                expected_groups = groups
            assert groups == expected_groups
            values.append(stats)
        arrays[family] = np.stack(values, axis=1)
    return expected_groups, arrays


def analyze() -> None:
    bind_legacy()
    from agent_error.final_consistency.common import once, event
    from agent_error.evaluation import evaluate_by_domain
    from agent_error.history_analysis import transitions
    from agent_error.episodes.uncertainty import seed_summary
    from agent_error.monitoring.evaluate import META, monitored
    from agent_error.monitoring.analysis import bootstrap
    cfg = check_frozen()["configuration"]
    assert not (OUT / "analysis_complete.json").exists()
    started = time.perf_counter()
    done = read(OUT / "outer_complete.json")
    selection = read(OUT / "selection_manifest.json")["choices"]
    calibration = read(OUT / "calibration_manifest.json")["items"]
    fold, diagnostics, per_class, domain, rows, transitions_rows = [], [], [], [], [], []
    frames, parts, authorized_hashes = {}, {}, {}
    plans = read(OUT / "partitions.json")
    meta = pd.read_csv(OUT / "partition_manifest.csv").drop_duplicates("index").set_index("index")
    for c in selection:
        cid = c["candidate_id"]
        path = Path(done["predictions"][cid])
        frame = pd.read_csv(path, float_precision="round_trip")
        expected = meta.loc[plans[c["plan"]]["evaluation"]]
        assert frame.example_id.tolist() == expected.example_id.tolist()
        assert frame.leakage_group_id.tolist() == expected.leakage_group_id.tolist()
        assert frame.candidate_id.eq(cid).all() and frame.seed.eq(c["seed"]).all()
        assert frame.plan.eq(c["plan"]).all() and frame.family.eq(c["family"]).all()
        p = frame[["prob_-1", "prob_0", "prob_1"]].to_numpy()
        assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=2e-6)
        assert np.array_equal(p.argmax(1) - 1, frame.prediction)
        assert sha(Path(c["checkpoint"])) == c["checkpoint_sha256"] == calibration[cid]["checkpoint_sha256"]
        for a in cfg["calibration_targets"]:
            assert frame[f"threshold_{a:g}"].eq(calibration[cid]["thresholds"][str(a)]["threshold"]).all()
        assert np.all((p[:, 0] > frame['threshold_0.1']) <= (p[:, 0] > frame['threshold_0.2']))
        parts.setdefault((c["family"], c["seed"]), []).append(frame)
        m = read(Path(done["metrics"][cid]))
        for a in cfg["calibration_targets"]:
            row = {"family": c["family"], "seed": c["seed"], "plan": c["plan"], "target": a,
                   "macro_f1": m["classification"]["all"]["macro_f1"], "accuracy": m["classification"]["all"]["accuracy"],
                   **m["monitoring"][str(a)]["rates"]}
            fold.append(row)
            cm = calibration[cid]["thresholds"][str(a)]
            diagnostics.append({**row, "candidate_id": cid, "epoch": c["epoch"], "learning_rate": c["learning_rate"],
                                "parameters": c["parameters"], "selection_macro_f1": c["macro_f1"],
                                "calibration_threshold": cm["threshold"], "clean_calibration_trajectories": cm["n_clean"],
                                "clean_calibration_components": cm["n_clean_groups"], "reused_three_seed": c["reused_from_three_seed"]})
        authorized_hashes[str(path)] = sha(path)
    pooled_root = OUT / "pooled"
    pooled_root.mkdir(exist_ok=True)
    for (family, seed), fs in sorted(parts.items()):
        f = pd.concat(fs).sort_values(["trajectory_id", "step_index"]).reset_index(drop=True)
        assert len(f) == 5959 and f.trajectory_id.nunique() == 700 and f.leakage_group_id.nunique() == 129
        assert not f.example_id.duplicated().any()
        frames[family, seed] = f
        f.to_csv(pooled_root / f"{family}_seed{seed}_predictions.csv", index=False)
        ex = f[META].to_dict("records")
        p = f[["prob_-1", "prob_0", "prob_1"]].to_numpy()
        cls = evaluate_by_domain(ex, f.prediction.to_numpy())
        trans = transitions(ex, f.prediction.to_numpy())
        transitions_rows.append({"family": family, "seed": seed, **trans})
        ms = {}
        for d, metrics in cls.items():
            domain.append({"family": family, "seed": seed, "domain": d, "macro_f1": metrics["macro_f1"],
                           "accuracy": metrics["accuracy"], "steps": metrics["n_steps"]})
            for label, item in metrics["per_class"].items():
                per_class.append({"family": family, "seed": seed, "domain": d, "label": int(label), **item})
        for a in cfg["calibration_targets"]:
            mon = monitored(ex, p, f[f"threshold_{a:g}"].to_numpy())
            ms[str(a)] = mon
            rows.append({"family": family, "seed": seed, "target": a, "macro_f1": cls["all"]["macro_f1"],
                         "accuracy": cls["all"]["accuracy"], "incorrect_f1": cls["all"]["per_class"]["-1"]["f1"],
                         "neutral_f1": cls["all"]["per_class"]["0"]["f1"],
                         "argmax_first_error": cls["all"]["first_error_accuracy_errors_only"], **mon["rates"],
                         "detected_only_delay": mon["detected_only_delay"]["mean"], "missed_episodes": mon["counts"]["missed_episodes"]})
        once(pooled_root / f"{family}_seed{seed}_metrics.json", {"classification": cls, "monitoring": ms, "argmax_transitions": trans})
    data = pd.DataFrame(rows)
    original_seed = pd.read_csv(BASE / "pooled_seed_metrics.csv", float_precision="round_trip")
    for row in data[data.seed.isin(cfg["retained_seeds"])].to_dict("records"):
        old = original_seed[(original_seed.family == row["family"]) & (original_seed.seed == row["seed"]) & (original_seed.target == row["target"])].iloc[0]
        for k, v in row.items():
            if k not in ("family", "seed", "target"):
                assert np.isclose(v, old[k], rtol=1e-12, atol=1e-15, equal_nan=True), (row["family"], row["seed"], k)
    data.to_csv(OUT / "pooled_seed_metrics.csv", index=False)
    columns = [k for k in data if k not in ("family", "seed", "target")]
    summary = seed_summary(data, ["family", "target"], columns)
    summary.to_csv(OUT / "pooled_summary.csv", index=False)
    old_summary = pd.read_csv(BASE / "pooled_summary.csv", float_precision="round_trip")
    old_summary = old_summary[old_summary.family.isin(cfg["families"])].copy()
    pd.concat([old_summary.assign(seed_set="original_three"), summary.assign(seed_set="extended_five")]).to_csv(OUT / "three_vs_five_summary.csv", index=False)
    for name, records in [("fold_metrics", fold), ("selection_diagnostics", diagnostics), ("per_class", per_class), ("domain_metrics", domain)]:
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    pd.DataFrame(fold).groupby(["family", "seed", "target"]).macro_f1.agg(["mean", "std"]).to_csv(OUT / "fold_mean_f1.csv")
    once(OUT / "argmax_transitions.json", transitions_rows)
    contrasts = []
    for a in cfg["calibration_targets"]:
        groups, stats = aligned_stats(frames, cfg["families"], cfg["all_seeds"], a)
        assert len(groups) == 129
        for left, right in cfg["contrasts"]:
            result = bootstrap(stats[left], stats[right], groups, cfg["bootstrap_replicates"], cfg["bootstrap_seed"])
            contrasts.append({"contrast": right + " minus " + left, "target": a, "post_hoc_exploratory": True, **result})
    once(OUT / "paired_intervals.json", contrasts)
    old_intervals = [x for x in read(BASE / "paired_intervals.json") if x["contrast"] in {x["contrast"] for x in contrasts}]
    once(OUT / "three_vs_five_intervals.json", {"original_three": old_intervals, "extended_five": contrasts,
                                               "original_intervals_recomputed": False})
    draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(129, size=(2000, 129))
    np.save(OUT / "bootstrap_component_draws.npy", draws)
    once(OUT / "bootstrap_manifest.json", {"component_order": groups, "resamples": 2000, "seed": 947,
                                           "draws_sha256": sha(OUT / "bootstrap_component_draws.npy"),
                                           "shared_across_all_seeds_models_and_targets": True,
                                           "seed_axis_separate_from_129_components": True,
                                           "procedure": "Unchanged monitoring.analysis.bootstrap; each call resets the same RNG with identical group ordering"})
    once(OUT / "analysis_complete.json", {"seconds": time.perf_counter() - started, "post_hoc_exploratory": True,
                                         "families": cfg["families"], "seeds": cfg["all_seeds"], "new_banks": 48,
                                         "original_seed_metrics_reproduced_from_retained_predictions": True,
                                         "authorized_prediction_hashes": authorized_hashes, "test_access": False})
    event("five_seed_analysis", "complete", seconds=time.perf_counter() - started, contrasts=3, targets=2, seeds=5)


if __name__ == "__main__":
    analyze()
