# Prospective continuation protocol: annotation episodes and relations

This protocol specifies choices for this continuation of an already explored
dataset, not a preregistration of the full study. Prior test exposure is retained
in the historical record; original-test access remains prohibited. All new work
uses original train/dev data. Existing outer and inner fitting/selection/calibration
components are copied byte-for-byte from the evidence stage, including duplicate
telecom tasks. No fresh domain-transfer fits or encoder adaptation are run.

Order: (A) hand-tested metric-only reanalysis of existing nested/transfer
predictions with original thresholds; (B) matched Wh/Wg/GRU nested runs, seeds
467/468/469; (C) one-seed development screens of compact relation/non-relational
features and two transition objectives on GRU/Wg; (D) at most one relation and
one objective configuration promoted before new outer evaluation; (E) an optional
single combination only under the development criterion in the configuration.

The legacy any-post-onset alarm calculation is preserved under that name. New
episode detection requires a positive per-step flag inside a maximal contiguous
incorrect-label interval. Delays use ordinal labeled assistant steps. All episodes
remain in detection denominators; detected-only delays retain misses separately.
First-episode detection cannot be rescued by later episodes. Clean FAR, premature
flags, non-incorrect between/after segments, and exit flags remain visible. These
are annotations and uninterrupted flag sequences, not causal failures, recoveries,
or an intervention policy. A flag at onset counts even if earlier flags occurred.

Wh and Wg share frozen candidates, current/history channels, balanced loss, seed,
batching, patience, and the two-rate {.0003,.001} grid. Each fold/seed selects its
rate and checkpoint using inner macro-F1 only. Wh has its own trained model; the
only graph difference is the learned sigmoid gate versus the nonempty-history
indicator (193 parameters at hidden width 64). GRU retains its selected .0003
setting, width 128 and full forward prefix. Exact previous fits may be reused
only after configuration, input, source, split and checkpoint verification. A
common-rate .001 development Wh/Wg contrast retains all three seeds. No best-seed
selection or probability ensemble is used.

Relation rules are frozen in a separate manifest after implementation and fixture
validation, before feature-model evaluation. Only allowlisted visible messages
are parsed. Records preserve entity/field/value/type/status and source path/span.
Unknown, absent, conflicting and stale evidence are distinct; requests/claims
are not tool facts. Bounded parsing reports unresolved/truncated cases. There are
no task-ID, product, price, username or known-example rules. Thirty-two compact
relation features and thirty-two non-relational controls enter identical 16-wide
projections and 32-wide residual classification branches. The baseline has no
extra branch; the matched non-relational branch controls for added capacity.
Normalization uses fitting groups only.

T1 adds a four-way onset/continuing/exit/stable-nonincorrect auxiliary head with
lambda {.1,.3}; class weights use fitting counts, with absent categories explicit.
T2 weights primary onset/exit losses by 1+beta, beta {1,2}. Every weighted loss is
normalized by the valid-target weight sum. Previous labels form training targets
only; no label feeds inputs, masks, gates, state resets, or inference scores.
The primary incorrect-class probability remains the alarm score. Screening fixes
the GRU rate .0003 and Wg common rate .001 rather than taking a rate×objective
Cartesian search. Promoted configurations use the same per-backbone inner-rate
opportunities as their nested baselines; hyperparameters other than that rate are
frozen. Promotion remains within each hypothesis family even for negative results.

Thresholds retain strict score > tau, conservative ties and 10/20% calibration
clean-trajectory targets. Outer labels never choose checkpoints, rates, objective
weights, extraction, thresholds, or combinations. Report realized FAR alongside
episode detection. No evaluation-threshold matching is allowed.

Predefined contrasts: Wh−Wg (reported also Wg−Wh for readability), Wh−GRU,
Wg−GRU, each neural method−L1, relations−matched non-relational branch,
relations−base, selected objective−base, and T1/T2 development versus base.
For each seed, pool its three OOF folds before computing metrics; separately
report mean fold F1. Seed mean/sample SD describes training variability. Paired
2,000-draw bootstrap intervals resample whole duplicate components and average
seed-specific metric differences inside each resample. Seeds and episodes are
not independent datasets. Intervals are conditional on fitted models and reuse.

Review exports contain 24 stratified development steps across domains, prediction
outcomes and onset/exit categories, plus a separately labeled small set of prior
disputed examples. Allowed inputs appear before labels/predictions. Personal
judgment fields remain blank; assistant observations are separate. The report
keeps seven required sections and four content pages at most; exhaustive runs,
coverage, failures, calibration counts, and costs stay in the repository.
