# Five-seed robustness extension: fixed post hoc protocol

This extension was requested **after inspecting the original three-seed final
consistency results**. It is post hoc and exploratory, not a fresh confirmatory
evaluation. The current polished paper stays unchanged; suggested wording will
be separate. Original-test rows, labels and predictions remain locked.

## Fixed extension

Retain seeds 467/468/469 and add the user-specified seeds 470/471. Do not choose,
replace or stop seeds based on performance. Extend exactly Wh, Wh+both,
Wh+availability/counts and Wh+current capacity on the existing three outer folds,
two rates (.0003/.001), and 20 saved epochs without early stopping. This is
**4 × 2 new seeds × 3 folds × 2 rates = 48 new banks**, 960 candidate checkpoints
and 24 newly selected outer models. Reuse the 72 corresponding original banks
and 36 selected outer models without new fitting, inference or recalibration.
L1, GRU, schema-only and revision-only results remain three-seed/deterministic
historical references and are not relabeled as five-seed experiments.

The new manifest records a provenance search for prior uses of 470/471 in local
configurations, run metadata, bank-directory names and documentation, before
training. This search cannot establish what was inspected outside this repository
or conversation. Seeds remain fixed even if a prior use is found; disclose it.
There is no evidence in the active conversation of inspecting relevant 470/471
results before this request.

The frozen encoder, feature cache, architecture, masks, fitting-only scalers,
balanced classification loss, AdamW, dropout, batch size, clipping and two-thread
CPU execution are unchanged. Invoke the original bank implementation directly.
Copy the exact task/duplicate-component F/S/C/E manifests. Only F fits parameters,
class weights and scalers. S selects macro-F1 with ties by smaller rate, earlier
epoch, then candidate ID. Freeze all 24 new choices before C inference, then all
thresholds before E inference. Do not refit on S or C. New C thresholds use the
unchanged strict probability-greater-than-threshold conservative clean-trajectory
maximum rule at .10 and .20, with the same checkpoint at both targets. Reuse old
thresholds exactly. E is evaluated once for each newly selected model.

## Analysis fixed before training

Pool three folds separately within each seed, retaining all 5,959 original-training
steps, 700 trajectories and 129 task/duplicate components. Summarize metrics using
the mean and **sample** SD across five seeds. Do not average probabilities or
treat the five seeds as independent datasets. Keep fold metrics and fold-mean F1
separate from pooled F1. Preserve original three-seed summaries and compare them
directly with five-seed summaries under the identical protocol.

Report the three contrasts: combined minus Wh, combined minus counts, and combined
minus current capacity, each at both existing calibration targets. Use the exact
existing `monitoring.analysis.statistics/bootstrap` implementation, 2,000 draws,
bootstrap seed 947 and 95% percentile intervals. Each draw resamples the same 129
whole components for all models and seeds, retaining all associated trajectories.
Compute each seed's metric difference within the draw, then average differences.
The seed axis never becomes a task-group axis. Intervals condition on fitted
models/seeds and do not remove adaptive model/data reuse or post hoc selection.

Retain classification/per-class metrics, exact argmax first-error localization,
onset/continuing/exit transitions, corrected episode-valid timely/any detection,
misses, first-episode and erroneous-trajectory detection, premature/exit/stale
flags, non-incorrect burden, clean FAR and denominators. Timely means onset or
the next labeled assistant step bounded by the episode end. Neutral is a supplied
class, not abstention. Nominal calibration targets are not FAR guarantees.

No new method, loss, pairing rule, cutoff, calibration procedure, confidence level,
bootstrap procedure, dataset split, development fit or report rewrite is allowed.
Complete all planned contrasts even if intervals contain zero. Stop at five total
seeds. No additional reproduction fit is needed: reuse the original exact-repeat
verification and add focused orchestration/grouping tests.

## Preflight and artifacts

Before launching, hash-check original source/configuration and matching bank
checkpoints, data/cache identities and complete partition memberships. Preserve
the report/source/ZIP, original results and review exports. Record CPU, memory,
disk availability and a runtime/storage estimate from matching prior banks.
If required caches or resources are missing, stop the affected phase and document
the blocker; do not rebuild expensive dependencies or expand scope silently.

The initial preflight stopped on equality of whole source inventories. Inspection
found no changed or missing frozen fitting sources: later original banks recorded
additional analysis, evaluation, review and verification files created during that
stage. The training code does not import these files. Record those extra hashes
per bank; separately require current selection/evaluation sources to match the
original all-choice selection freeze. This inventory correction precedes all new
training and changes no model, input, schedule or selection/calibration rule.

Results, protocol freeze, reuse manifests, seeds, candidate records, choices,
calibration, per-fold/per-seed outputs, paired intervals, costs and failures go
under `results/five_seed_robustness/`. New checkpoints and selection probabilities
go under ignored `artifacts/five_seed_robustness/`. Report actual summed training
process time and orchestration wall time separately; encoding is cached, so
neither is end-to-end encoder cost. Suggested paper wording is a separate file.
