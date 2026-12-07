"""Format saved extension summaries; does not fit, infer or resample."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agent_error.five_seed_robustness.common import BASE, CONFIG, OUT, read, sha

NAMES = {"Wh": "Wh", "Wh_both": "Wh + both", "Wh_counts": "Wh + counts", "Wh_capacity": "Wh + current capacity"}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def main():
    cfg = read(CONFIG)
    old = pd.read_csv(BASE / "pooled_summary.csv", float_precision="round_trip")
    new = pd.read_csv(OUT / "pooled_summary.csv", float_precision="round_trip")
    seeds = pd.read_csv(OUT / "pooled_seed_metrics.csv", float_precision="round_trip")
    folds = pd.read_csv(OUT / "fold_metrics.csv", float_precision="round_trip")
    intervals = read(OUT / "three_vs_five_intervals.json")
    files = [BASE / "pooled_summary.csv", OUT / "pooled_summary.csv", OUT / "pooled_seed_metrics.csv",
             OUT / "fold_metrics.csv", OUT / "three_vs_five_intervals.json"]
    paragraphs = ["# Five-seed robustness: saved-result tables", "Post hoc exploratory extension on previously studied folds. The paper is unchanged."]
    metrics = ["macro_f1", "episode_detection_within_1", "episode_detection_rate", "clean_trajectory_far", "exit_false_alarm_rate", "nonincorrect_step_flag_rate"]
    for target in cfg["calibration_targets"]:
        rows = []
        for family in cfg["families"]:
            a = old[(old.family == family) & (old.target == target)].iloc[0]
            b = new[(new.family == family) & (new.target == target)].iloc[0]
            rows.append([NAMES[family], f"{a.macro_f1_mean:.4f} ± {a.macro_f1_sd:.4f}", f"{b.macro_f1_mean:.4f} ± {b.macro_f1_sd:.4f}",
                         f"{100*a.episode_detection_within_1_mean:.2f} → {100*b.episode_detection_within_1_mean:.2f}",
                         f"{100*a.clean_trajectory_far_mean:.2f} → {100*b.clean_trajectory_far_mean:.2f}",
                         f"{100*b.exit_false_alarm_rate_mean:.2f}", f"{100*b.nonincorrect_step_flag_rate_mean:.2f}"])
        paragraphs += [f"## Nominal {100*target:g}% calibration target", table(
            ["Model", "3-seed macro-F1 ± SD", "5-seed macro-F1 ± SD", "Timely %: 3 → 5 seeds", "Actual FAR %: 3 → 5 seeds", "5-seed exit flags %", "5-seed non-incorrect flags %"], rows)]
    paragraphs += ["The SD is the sample SD of separately pooled seed metrics. Timely means onset or the next labeled step, bounded by episode end. Nominal targets are not FAR guarantees. Full monitoring means/SDs and per-class results remain in CSV/JSON."]
    for target in cfg["calibration_targets"]:
        rows = []
        for b in intervals["extended_five"]:
            if b["target"] != target: continue
            a = next(x for x in intervals["original_three"] if x["target"] == target and x["contrast"] == b["contrast"])
            for metric, five in b["metrics"].items():
                three = a["metrics"][metric]
                scale = 1 if metric == "macro_f1" else 100
                fmt = lambda value: f"{scale*value['difference']:+.4f} [{scale*value['ci95'][0]:+.4f}, {scale*value['ci95'][1]:+.4f}]"
                rows.append([b["contrast"], metric + (" (F1 units)" if scale == 1 else " (percentage points)"), fmt(three), fmt(five)])
        paragraphs += [f"## Paired contrasts at nominal {100*target:g}%", table(["Contrast", "Metric", "Original 3-seed difference [95% interval]", "Extended 5-seed difference [95% interval]"], rows)]
    paragraphs += ["Intervals use 2,000 identical whole-component draws across all models and seeds, averaging seed-specific paired differences inside each draw. They are not intervals derived from five independent datasets, and they do not remove post hoc design or reused-fold uncertainty. Original intervals are read verbatim, not recalculated."]
    for label, frame, keys in [("per_seed", seeds, ["seed", "target"]), ("per_fold", folds, ["seed", "plan", "target"])]:
        records = []
        for left, right in cfg["contrasts"]:
            joined = frame[frame.family == left].merge(frame[frame.family == right], on=keys, suffixes=("_left", "_right"), validate="one_to_one")
            for row in joined.to_dict("records"):
                records.append({**{k: row[k] for k in keys}, "contrast": right + " minus " + left,
                                **{k: row[k + "_right"] - row[k + "_left"] for k in metrics}})
        pd.DataFrame(records).to_csv(OUT / f"{label}_contrasts.csv", index=False)
    rows = []
    for seed in cfg["all_seeds"]:
        rows.append([seed] + [f"{seeds[(seeds.family==family)&(seeds.seed==seed)&(seeds.target==.1)].iloc[0].macro_f1:.6f}" for family in cfg["families"]])
    paragraphs += ["## Pooled macro-F1 by seed", table(["Seed"] + [NAMES[f] for f in cfg["families"]], rows),
                   "Per-fold results, fold-mean F1, per-seed/per-fold contrasts and selection choices are saved separately. Fold means are not pooled OOF F1."]
    (OUT / "tables.md").write_text("\n\n".join(paragraphs) + "\n")
    (OUT / "table_provenance.json").write_text(json.dumps({"inputs": {str(p): sha(p) for p in files},
             "script_sha256": sha(Path(__file__)), "new_metric_or_bootstrap_computation": False,
             "operations": "Formatting saved summaries and subtracting saved per-seed/per-fold rates only"}, indent=2) + "\n")
    print(OUT / "tables.md")


if __name__ == "__main__":
    main()
