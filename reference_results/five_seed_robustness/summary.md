# Five-seed robustness extension: completed results

**Post hoc and exploratory.** This extension was decided after inspecting the
original three-seed results. All 48 planned new banks completed, adding seeds
470/471 to 467/468/469 for exactly four models. The polished paper, original
three-seed artifacts, review exports and original-test lock are preserved.
No additional seed, architecture, feature, rate or selection rule was introduced.

## Classification

Each seed pools the same three outer folds (5,959 steps, 700 trajectories, 129
complete task/duplicate components). Values below are means and sample SDs of
seed-specific pooled metrics, not an ensemble or five independent datasets.

| Model | Original three-seed macro-F1 ± SD | Extended five-seed macro-F1 ± SD |
| --- | ---: | ---: |
| Wh | .5105 ± .0090 | .5055 ± .0096 |
| Wh + both | .5302 ± .0107 | .5301 ± .0076 |
| Wh + counts | .5336 ± .0067 | .5269 ± .0173 |
| Wh + current capacity | .5290 ± .0052 | .5212 ± .0154 |

| Fixed contrast | Three-seed difference [95% interval] | Five-seed difference [95% interval] |
| --- | ---: | ---: |
| Both − Wh | +.0198 [−.0076, .0450] | +.0246 [−.0038, .0523] |
| Both − counts | −.0034 [−.0116, .0060] | +.0032 [−.0082, .0123] |
| Both − current capacity | +.0012 [−.0098, .0118] | +.0088 [−.0004, .0157] |

The unchanged paired bootstrap uses 2,000 whole-component resamples, seed 947
and 95% percentile intervals. Within every draw, the same components are used for
all models and seeds, and seed-specific paired differences are averaged. These
intervals concern task sampling conditional on the fitted models; they are
distinct from training-seed SD and do not correct post hoc design or adaptive
reuse of these folds. No probability averaging was performed.

Combined−Wh is positive for all five pooled seeds, but only 10 of 15 fold/seed
cells. Combined−counts is positive for three of five pooled seeds and eight of
15 cells; combined−capacity is positive for four of five seeds and nine of 15
cells. These are descriptive counts, not independent-trial significance tests.
Seed 471 has particularly low control scores (counts .497239, capacity .494782),
compared with combined .530744. All seeds remain included. The point-estimate
ranking changed from counts first to combined first among these four models;
none of the classification intervals excludes zero. This neither establishes
equivalence nor isolates a specific benefit of schema/revision reasoning.

## Monitoring at the unchanged calibration targets

Timely detection means an alarm at onset or the next labeled assistant step,
bounded by that annotation episode's end. Scores use the original strict `>`
comparison. Thresholds are chosen only from C after S checkpoint selection and
are frozen before E. The same checkpoint is used at both targets.

| Nominal target | Model | Timely detection % | Any-episode detection % | Actual clean FAR % | Exit flags % | Non-incorrect flags % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10% | Wh | 12.54 | 16.06 | 7.91 | 3.31 | 3.07 |
| 10% | Wh + both | 15.77 | 20.04 | 9.25 | 3.39 | 3.22 |
| 10% | Wh + counts | 13.82 | 17.98 | 8.66 | 3.39 | 3.15 |
| 10% | Wh + current capacity | 14.81 | 18.69 | 10.30 | 3.47 | 3.18 |
| 20% | Wh | 20.00 | 24.26 | 14.55 | 4.92 | 4.54 |
| 20% | Wh + both | 22.95 | 27.99 | 15.45 | 4.76 | 4.39 |
| 20% | Wh + counts | 23.30 | 28.03 | 16.79 | 5.16 | 4.58 |
| 20% | Wh + current capacity | 23.13 | 27.74 | 18.21 | 5.16 | 4.69 |

At 10%, combined−Wh timely detection is **+3.23 percentage points [1.44, 5.36]**,
accompanied by **+1.34 points [0.09, 2.67] clean FAR**. This is a detection/FAR
trade-off, not an improvement at equal realized FAR. Timely differences across
seeds are −0.71/+4.44/+0.71/+3.55/+8.17 points; FAR differences are
0/+2.61/−1.12/+5.22/0 points. Across-seed variability remains material.

At 20%, combined−Wh timely detection is +2.95 points [1.29, 4.94], with FAR
+0.90 points [−0.89, 2.70]. Against counts, combined's timely advantage is
+1.95 points [0.47, 3.65] at 10% but −0.36 [−2.26, 1.53] at 20%. Against
capacity it is +0.96 [−0.51, 2.53] at 10% and −0.18 [−2.09, 1.71] at 20%.
All corresponding FAR, onset, exit and non-incorrect-burden contrasts are in
[tables.md](tables.md), including unfavorable and zero-spanning intervals.

Evaluation contains 563 annotation episodes, 268 clean trajectories from 95
components, 248 observed exits and 4,082 non-incorrect steps per seed. At 10%,
combined still misses 412–471 episodes per seed; Wh misses 457–500. Detected-only
delays, premature flags, first-episode misses and exact argmax localization are
retained in the pooled JSON/CSV outputs. Classification and alarm decisions remain
distinct; annotation episodes are not verified causal mistakes or recovery.

Clean C counts remain 26 trajectories/11 components, 29/10 and 28/8 across the
three folds. Nominal targets are not FAR guarantees. More seeds add no independent
calibration components. Original-test exposure occurred in earlier stages; this
extension uses studied training folds and supplies no new test evidence.

## What changes scientifically?

The classification conclusion remains suggestive: combined retains a higher mean
than Wh, but the paired interval includes zero. The controls still do not establish
a schema/revision-specific explanation. Their increased seed variability and the
changed mean ranking caution against choosing a mechanism from a few seeds.
Monitoring evidence is more positive for combined versus Wh under the fixed
bootstrap, especially at 10%, but the realized FAR also rises and most episodes
remain missed. The result does not establish uniformly better monitoring or a
causal mechanism. No model or threshold was changed after observing these results.

## Runtime, verification and files

- 48 new banks, 960 checkpoints, 24 new selected models; 36 old selected models
  reused without refitting, recalibrating or rerunning inference.
- Training orchestration: 364.86 seconds (6.08 minutes); summed fitting/S/write
  process time: 701.22 seconds (11.69 minutes). Maximum per-process RSS:
  1,155,912 KiB. Three CPU workers, two Torch threads each.
- New C prediction/loading/input preparation: 4.23 seconds; E: 8.31 seconds.
  Full phase wall times, including metric/manifest work, were 12.13/20.75 seconds.
  Pooling/bootstrap analysis: 40.08 seconds. No encoder calls; historical cache
  construction is excluded, so this is not an end-to-end encoder cost estimate.
- 34 focused tests passed before training. Final verification passed 119,180
  prediction/label/provenance joins, group-disjoint roles, freeze order, exact old
  reuse, strict monotonic targets, five-seed SD and unchanged bootstrap settings.
  All 3,429 protected hashes and 4,981 prior artifact metadata records match.

Open [tables.md](tables.md) for all three-versus-five contrasts and both operating
points; `pooled_seed_metrics.csv`, `fold_metrics.csv`, `per_seed_contrasts.csv`,
`per_fold_contrasts.csv`, `per_class.csv`, `domain_metrics.csv`, and
`selection_diagnostics.csv` retain the detailed results. `pooled/` retains full
confusion matrices, episode denominators, misses and delay distributions.
`protocol_freeze.json`, `reuse_manifest.json`, `candidate_bank_manifest.json`,
`selection_manifest.json` and `calibration_manifest.json` establish provenance.
See [execution record](../../docs/five_seed_robustness_execution_log.md) for commands
and failures, and [suggested wording](suggested_report_wording.md) for a possible
paper addition. The polished paper is unchanged. Other models remain reported
with their original three-seed or deterministic protocols. Work stops at five
seeds; nothing was committed, pushed, published or submitted.
