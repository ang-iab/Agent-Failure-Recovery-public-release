# Evidence selection: protocol registered before fitting

Question: can selective evidence and selective reliance on history improve
three-class error detection without unnecessary alarms, and transfer across tasks?
The original test has already been evaluated twice. It is locked for this stage.
No new original-test inference, thresholds, redactions or example inspection are
authorized. Old aggregate tables are historical only. New command entry points
install a file-access guard and accept training/development only. Raw release
files happen to be named `test.jsonl`; source audits select authorized train/dev
trajectory IDs before parsing their messages. Prior results and reports are
preserved, including `report_history_models/`.

## Hypotheses and bounded models

1. Hybrid lexical/dense features may preserve exact details absent from pooled
   embeddings. H0/H1 are matched current/three-step-history sparse multinomial
   classifiers: C=.1/1 crossed with dense weight=.5/1 (four settings each).
   Lexical-only and dense-only controls use the same role-separated information.
2. Long observations may lose relationships after pooling even when every token
   was encoded. W0 uses mean candidate evidence without history; Wc selects
   current evidence; Wh adds unconditional selected history; Wg gates a learned
   history logit correction. All share frozen MPNet, 64-dimensional projections,
   one attention head and 32 slots (24 current, seven historical, one null).
   Each screens two head learning rates with seed 467. A history slot never
   replaces reserved current-action/observation evidence. Historical memory has
   only earlier action/result chunks plus causal age/user-change metadata, no
   repeated instruction prefix or ground-truth labels.
3. A joint role-marked packet may capture interactions separate embeddings miss.
   J is a 2x2 current/history by frozen/final-two-blocks trainable comparison using
   the same pinned MPNet and 384-token limit. Shared packet fields have identical
   budgets; history uses its own reserved budget. Two encoder learning rates,
   five epochs maximum, patience two. Earlier blocks and embeddings stay frozen.
   Adapted features are recomputed; every fit starts at the original checkpoint.
4. Argmax classification and operational alarms are separate. Neutral is a real
   class, never abstention. Group-disjoint calibration selects 10%/20% empirical
   clean-trajectory alarm targets using maximum incorrect probability per clean
   trajectory. Evaluation thresholds are fixed before seeing evaluation labels.
   Degenerate no-alarm points, misses and premature alarms are reported.

Instructions-only, action/results-only, structure-only and source-domain-only LR
diagnostics test shortcuts. The domain baseline is not a general detector.
A role-separated pooled MLP tests instruction repetition against the existing
full-prefix pooled control. No learned preprocessing sees selection/calibration/
evaluation data during fitting. No eventual trajectory length becomes a feature.

## Partitions, selection and promotion

The existing original task/duplicate-component split is unchanged. Screening
reserves 15% of original training groups for calibration; the remaining groups
fit models, and original development selects settings/epochs. Thus new screening
scores are compared with controls refit on the same fitting groups, not presented
as directly matched to the earlier full-training fits.

Before fitting, save three outer folds using the existing training-fold component
assignments. Each outer-training portion gets disjoint fitting/selection/
calibration groups (70/15/15 target proportions, domain-aware allocation without
labels); the outer fold never selects checkpoints, settings or thresholds.
Models train on fitting groups only, with early stopping on inner selection;
there is no refit requiring an extra epoch decision. Frozen embeddings are reusable,
but all vocabularies/scalers/weights/adapters refit within fitting groups.

Promote at most one hybrid, one evidence model and one J cell: best development
macro-F1, ties lower clean-trajectory argmax alarms then fewer parameters. Retain
negative winners for a diagnostic family comparison unless training/sanity fails;
failures/stops enter the ledger. Promoted neural models get all three seeds,
never best-seed selection. Fixed legacy controls are L1, E1, full pooling and GRU.
Outer robustness uses these controls and at most three promoted variants, one
fixed seed per fold. It is stronger development validation, not a fresh benchmark.

Transfer uses a fixed shortlist (three promoted variants, L1 and GRU), with four
leave-one-domain-out runs on the original train/dev pool. Any component touching
the target is entirely excluded from source fitting, selection and calibration.
Source partitions choose checkpoints and thresholds; target labels are evaluated
once after all source choices. No target-specific tuning or repeated optimization.

## Outcomes and bounded diagnostics

Primary outcome is fixed-three-class macro-F1; also retain per-class scores,
first-error accuracy, onset/continuing recall, exit and clean-trajectory alarms,
premature alarms, delay and explicit miss counts. Report fold-mean and pooled
out-of-fold metrics separately. Paired complete-group bootstrap intervals describe
task uncertainty conditional on trained models, separately from seed SD and
adaptive selection. They are exploratory, not safety guarantees.

A fixed 160-example development subset gets history-removal, recent/distant
removal, training-only unrelated-history replacement and visible-history shuffle
diagnostics. They are sensitivities, not assumed label-preserving benchmarks.
No claim about learned temporal order is made without a separately trained
matched shuffled control. JSON object-key reordering is tested only for verified
order-insensitive dictionaries; lists/numeric/entity values stay unchanged.

The outlier and contamination audits precede experiments. Any corrected features
receive a new preprocessing version. Original inputs are retained. A limited,
predeclared contamination-screen sensitivity is explicitly exploratory. A single
64-slot comparison is allowed only if the audit shows more than 10% of examples
omit observation chunks; it is diagnostic, not an expanded hyperparameter search.

After core experiments, nested/transfer evaluation and a compilable report,
two models get 25/50/100%-group learning curves using two fixed subsampling seeds.
Procedural toy data and factorized heads are optional and cannot delay mandatory
deliverables. Attention weights and gates are not causal explanations.

## Focused ablation replication addendum (before outer/target evaluation)

The initial W-family screen places gated and unconditional history close together.
After selecting the W winner, repeat each of its three separately trained ablations
(W0, Wc, Wh) at that ablation's development-selected learning rate with seeds
468/469 as well as 467. This is the predeclared focused evidence/history ablation,
not promotion of additional models to nested or transfer evaluation. No additional
architecture or learning-rate search is introduced. These repetitions prevent a
single-seed gate-versus-unconditional comparison from being overstated.

Dense-channel correction before robustness: v1 D1/H1 had a shared current/history
normalization. V2 independently normalizes those blocks, retaining identical
current features and zero absent history. The same grid is rerun; v1 results are
preserved but ineligible for promotion. This correctness correction is documented
in `superseded_runs.json` rather than silently substituting incompatible numbers.
