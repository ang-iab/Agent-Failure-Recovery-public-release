# Monitoring-aligned selection: prospective stage protocol

This is a bounded continuation on previously studied data, not preregistration of
an untouched study or independent confirmation. The original supervised test is
locked, including old prediction analysis. No human judgments are ingested.
The active episode review and author file are concurrently user-owned and never
rewritten. The pre-stage report is archived in report_episode_relations/.

## Immutable inputs and partitions

Use the exact outer1/2/3 and inner manifests copied from episode_relations.
F (fit), S (selection), C (calibration), E (outer evaluation) are disjoint complete
task/duplicate components. Each fold's loader deserializes only F/S during bank
construction; C is enabled only after ALL model choices are frozen; E only after
ALL calibration thresholds are frozen. A record may legitimately be F in one
fold and E in another. No refit on S/C, no new split, no calibration borrowing.
Frozen train/dev representations and candidate memory are reused; learned TF-IDF,
scaling, class weights and model parameters use F only. No label is an input.

## Common candidate banks and selectors

Configuration: configs/monitoring_selection.json. L1 C={0.1,1}, one actual fit
per candidate/fold. GRU LR=.0003, 30 epochs; Wh LR={.0003,.001}, 20 epochs.
Neural seeds 467/468/469. Existing architecture, balanced cross-entropy,
AdamW, dropout .2, weight decay .0001, clipping 1, and batching remain unchanged.
GRU hidden128; Wh projection64 and existing 24 current/7 history/null slots.
Save every epoch, with no metric-based early stopping or optimization schedule.
Both selectors read the same hashed checkpoints and S probability arrays.
Old best-only early-stopped runs are not reusable banks. These are NEW matched
F1 baselines, not replacements for archived results.

F maximizes three-class S macro-F1. Stable tie order is smaller C (L1), smaller
learning rate (neural), earlier epoch, candidate ID. M maximizes fraction of ALL
annotation episodes detected at onset or the immediately following labeled step,
bounded by episode end, at a provisional 10% clean-trajectory FAR threshold on S.
Threshold is the existing conservative clean-trajectory maximum order statistic;
flags are STRICT score > threshold. M ties prefer S macro-F1, then F's stable order.
No clean S trajectories or no S episodes makes M undefined: explicitly fall back
to F. All-zero valid scores retain declared ties and are flagged. S metrics are
selection-biased. No model architecture, objective, input, alarm score or policy
changes between selectors. No probability ensembles.

Freeze ALL F/M choices before any C scores. For each unique selected checkpoint,
calibrate on C at 10% and 20%; M selects at 10% ONLY. Freeze ALL thresholds before
E inference. If choices coincide, reuse exact calibration and predictions. E
runs once per distinct selected checkpoint; no E threshold sweeps or reruns.

## Contrasts and uncertainty

Primary: M minus F within-1-step episode detection at nominal 10%, accompanied
by realized clean-trajectory FAR difference. Secondary: same fixed selections
at 20%, three-class/per-class F1, argmax localization, onset/within0/1/3/any episode,
misses, first episode, strict erroneous-trajectory detection, premature/exit and
between/after flags, non-incorrect step burden, delays and episode lengths.
Episodes are annotation stretches, not verified causal failures or recoveries.
Flags are uninterrupted, with no gold-boundary resets, cooldown or intervention.

Pool E predictions across three folds separately per neural seed; report mean
and sample SD, fold means separately. L1 has no invented seed SD. Paired complete-
component bootstrap (2,000, seed947) uses identical draws for selectors and
averages seed-specific metric differences within each draw, never probabilities.
Intervals are conditional on models and adaptive dataset reuse. Detection gains
with higher realized FAR or classification cost are trade-offs.

## Calibration stability (C only; selected models fixed)

For every component g, calibrate using clean trajectories in C minus g, apply to
all trajectories of g. No remaining clean trajectory => undefined, no borrowing.
Aggregate supported numerators/denominators, not unweighted rates. Bootstrap C
components 500 times, seed947, retaining multiplicities/all trajectories; record
empty-clean draws, clean group counts, ties, threshold quantiles and leave-one-
component influence. Never apply perturbed thresholds to E or alter main outputs.
Resampling cannot create independent calibration groups or provide guarantees.

## Independent extractor engineering and review

Implement event-aware v2 in a separate module/cache. Keep v1 frozen. Explicit
entity/event/source identity and temporal comparability precede value comparisons;
ambiguous event identity is unknown, not conflict. Preserve occurrence provenance,
roles, leading zeros, units, and bounded parsing. Audit allowed train/dev inputs
only. No v2 classifier fitting, promotion, label/inclusion change, or alarm design.
Prepare a separate approximately24-case source-backed extraction review, with
empty human fields and separately revealed proposals/assistant comments. Keep
known debugging cases separate. Coverage is not validated precision/recall.
Personal review, semantic extractor validation and author details remain pending.

## Stop rules and record

No additional family, encoder search, domain transfer, or tuning-grid expansion.
Record failures and exact reuse. Fixed candidate horizons cannot be cut by scores.
Run synthetic boundary/selection/calibration tests before trusting experiments;
run safe real-data tests excluding original-test access. Save environment, data/
source/checkpoint hashes, commands, complete banks/curves, selection/C/E outputs,
thresholds, costs, and append-only events. Preserve old results and report template.
