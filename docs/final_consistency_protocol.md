# Final consistency: prospective bounded stage protocol

This continuation asks whether explicit visible requirement/action/result
comparisons improve Wh. These are reused, studied folds, not an independent new
test. The original test remains locked, including coverage and prediction analysis.
The midterm and all previous judgments/results are preserved. Ang Qi is the author.

## Hypotheses and applicability

H1 is motivated by `bfcl_multi_turn_base:44:1:5` (old example 3): a visible required
argument was omitted despite a successful tool response. H2 is motivated by
`gaia_dev:29:2:12` (old example 8): a malformed search was revised and returned
relevant material, but Wh/Wg predicted neutral. These selected, previously discussed
development examples motivate tests, not rule exceptions, causal explanations or
independent validation. The old review concerned archived seed-467 models, not
the monitoring-selected models.

Schema availability requires an explicit visible instruction/user declaration with
object/dict `required` keys and parsed current dictionary arguments. Unknown is
distinct from satisfying that limited required-key check. Conditional/reference
schemas are unsupported. No hidden top-level schema, assistant-authored fake tool
result, external documentation, label or evaluator information is used.

Revision availability requires single-call current and previous blocks, within
three assistant steps, with unambiguous real call/result associations and the same
latest visible user-message boundary. Native call IDs dominate; a missing-ID
fallback requires one call and one compatible tool result. Multiple-call blocks
are unavailable for this branch, avoiding pooled-as-per-call misrepresentation.
Within read-like tools, typed identical arguments or matching explicit targets
support pairing; changed target identifiers/dates/route fields reject pairing.
An adjacent malformed read call can pair after a structured error only if its
normalized visible argument token sequence matches the current payload. This
does not assign a recovered/helpful flag. Non-read operations require a matching
explicit operation/transaction/event identifier: shared customer/payment identity
alone is insufficient. Missing results remain missing, not errors.

Before fitting, each branch must have at least 50 available **screen-F steps**
across at least five complete components, pass source/provenance fixtures and a
fixed fitting-example assistant inspection. No gold label or model performance
decides feature applicability. Human review can remain pending; no human-validated
accuracy is claimed. A failed branch is disabled with the reason recorded before
outer evaluation. If neither passes, the new-method course requirement remains
unmet. Both usable branches imply the primary contrast **Wh_both minus Wh**;
otherwise revision-minus-Wh or schema-minus-Wh is fixed as specified in the config.

## Fixed model and control matrix

All methods retain frozen MPNet revision
`e8c3b32edf5434bc2275fc9bab85f82640a19130`, existing causal representations and
Wh's 24 current/7 history/null candidate slots. Schema/revision features are
versioned independently from v1 relation/count features and the audit-only v2
event extractor. No v2 features enter these classifiers.

New rows: Wh, Wh+schema, Wh+revision, Wh+both, Wh+availability/counts, and
Wh+current-capacity. Wh is refitted on CPU to match the primary extension's device
and training execution. L1 and GRU are reference reuses only after exact protocol,
source, split, configuration, checkpoint, representation and selection checks.
Their historical GPU/CPU runtime differs and will be disclosed; they are not the
primary incremental-method contrast. If a reference fails verification, stop that
reuse and document the mismatch before any replacement fit.

Schema counts enter a small nonlinear correction. Revision uses cached 1,536-wide
action/result vectors only for uniquely associated single-call blocks, sharing a
64-wide projection across previous/current inputs, then comparing current,
previous, difference and elementwise product plus availability/age/status metadata.
No instruction prefix is duplicated in these paired vectors. Components use the
same tokenizer-aware all-chunk pooling as their cached source. A branch's correction
is exactly zero when unavailable. Every row starts from scratch; no adapted or
held-out-trained checkpoint initializes fitting.

The availability/count control has the same branch shapes but no missing-key
identities/counts, no changed-argument feature and no paired dense content. Counts
can still proxy mismatches; its effective capacity is lower despite equal nominal
parameter count. The current-capacity control supplies the same current vector
on both comparison sides plus the control metadata, never a previous vector.
It controls additional current information as well as capacity; it is not proof of
perfect capacity matching. All controls share availability masks. Exact parameter
counts are recorded by the implemented graph.

Only F fits parameters, class weights and feature scalers. Use balanced three-class
cross-entropy normalized by the sum of valid class weights, AdamW, backbone dropout
.2, weight decay .0001, clipping 1, batch 64, fixed 20 epochs and rates .0003/.001.
No architectural/loss/encoder search. Save every checkpoint; select **S macro-F1**,
breaking exact ties by smaller rate, earlier epoch, candidate ID. No early stopping
or refit on S/C. Initial Wh tensors match within seed; subsequent optimization
remains independent. Three outer seeds: 467/468/469. CPU processes use two Torch
threads, at most three parallel processes.

Budget: 6 families × 3 outer folds × 3 seeds × 2 rates = **108 new outer banks**;
6 × 1 development seed × 2 rates = **12 screen banks**, plus **one** isolated
20-epoch reproducibility bank = **121 maximum new banks**. One separate tiny balanced
F-only overfit check is allowed, not reported as benchmark evidence. L1's six and
GRU's nine previous banks are reuses, not new independent fits. No extra grid is
launched for disappointing results. Disabling a branch reduces, never expands,
this matrix. All failures/stopped attempts stay in the append-only ledger.

## Freezes, calibration and outer evaluation

Copy the exact existing complete-component F/S/C/E manifests. New scoped access
logs reject C until all selections are frozen and E until all thresholds are
frozen. Features can be constructed without labels from inputs authorized as F/S
in some existing plan; audit summaries use screen-F/development only. A record
may serve different roles in different folds, but fitting, scaling and decisions
remain partition-specific. No score is produced for C/E during fitting.

Freeze the protocol, features, source/data hashes and reuse manifest before new
outer results. Freeze **all** chosen checkpoints after S selection. Then calibrate
each chosen model on its disjoint C using the existing lowest-conservative
clean-trajectory maximum order statistic and strict score > threshold. Freeze all
thresholds before E inference. Nominal targets .10 and .20 share the same chosen
checkpoint; .20 is secondary. No smoothing, oracle reset, ensemble, threshold
search on E or new monitoring-selector comparison. Exact saved baseline C/E
outputs may be reused only after the corresponding stage freeze.

Primary: three-class macro-F1. Retain per-class P/R/F1/support, confusion matrices,
incorrect P/R, argmax first-error localization, within-onset-or-next-step episode
detection (bounded by episode end), any-episode detection/misses, realized clean
FAR, exit flags and non-incorrect burden. Report clean calibration trajectories
and independent components. Neutral is not abstention; annotation episodes are
not verified causal failures or recovery; a nominal FAR target is not a guarantee.

Prespecified input-defined subsets: schema available, schema violation,
revision available, revision with a prior structured error, and neither available.
Subset classification scores have step/component denominators. Do not treat a
filtered set of steps as complete trajectories for episode or clean-FAR metrics.
Pool all outer folds separately per seed; summarize metrics, not probabilities,
with sample SD. Keep fold means separate. Use 2,000 paired complete-component
bootstrap draws (seed947), averaging seed-specific differences inside each draw,
for the primary contrast and listed secondary contrasts. These intervals are
conditional on fitted models and do not correct adaptive data reuse.

## Review and stopping point

Prepare a source-backed extraction/pairing package and a separate final-method
development-error package. Human fields stay empty. Fixed sample seed2467;
representative training seed467. Final reviewed method is the prespecified primary
new method, with its rate/epoch chosen on screen-S; Wh uses the same fit/selection
protocol. Report selection exposure. Target 12 random errors, 3 corrected-versus-Wh,
3 newly-wrong-versus-Wh examples without duplicates, preferring distinct components
outside all 15 old reviewed steps. Disclose shortages, do not silently fill them.
Random and targeted strata remain separate. No imported old judgment or blank
field becomes approval. Assistant source inspection is labeled as such.

Stop after the planned matrix, summaries, tests, one reproduction, review artifacts
and the 5–6-page final draft/flat Overleaf export. Human review is an explicit
pending task, not a reason to fabricate results or halt independent work. No new
test access, transfer search, fine-tuning, synthetic training data, rollouts,
automatic repair, publication, commits or pushes.
