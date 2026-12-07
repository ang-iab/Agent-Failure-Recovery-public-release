# Reported results and reproduction commands

This is the result-to-command map for **`csci467-final-v1.1`**. Table numbers refer
to `paper/main.tex`. Table 1 defines architectures; it has no experimental run.
All paths below are relative to a fresh checkout of this public repository.

**Two different operations:** [saved-output reconstruction](REPRODUCING.md#level-1-format-saved-aggregates-and-compile)
formats included measurements and builds the paper. The commands in the numbered
sections below **generate new experimental outputs**, including fitting, inference
and statistical analysis. They were inspected, **not executed in the v1.1 revision**.
Do not run them merely to check the PDF. No command below evaluates the locked
original test. In particular, do not invoke the legacy `finalize`, `test`,
all-split preparation, or history-model final-test workflows.

## Index of reported results

`reference_results/` holds immutable archived aggregates. New runs write to
`results/` and `artifacts/` only; never point an output override at the archive.

| Paper location | Experimental stage | Included evidence | Generation section |
|---|---|---|---|
| Section 5, initial M0/M1/M2 development F1 | `midterm`, all original training groups | `reference_results/midterm/main_results.csv`, `hyperparameters.csv` | [1](#1-initial-m0m1m2-development-results) |
| Table 2 and Wh−Wc development interval | `evidence_selection`, calibration-reserved fit, early stopping | `reference_results/evidence_selection/development_summary.csv`, `selection_table.csv`, `focused_development_intervals.json` | [2](#2-table-2-archived-development-comparison) |
| Section 5, earlier Wh/Wg nested and common-rate development comparison | `episode_relations`, three seeds, early stopping | `reference_results/episode_relations/nested_summary.csv`, `common_rate_development_contrast.json`, `paired_component_intervals.json` | [3](#3-earlier-nested-whwg-comparison) |
| Section 5, historical relations versus count control and transition qualification | `episode_relations`, promoted GRU relations/counts and Wg transition head | same nested summaries/intervals plus `reference_results/episode_relations/promotion_manifest.json` | [4](#4-historical-relations-count-control-and-transition-results) |
| Section 5, +5.98-point Wh monitoring-selection gain | `monitoring_selection`, common fixed-horizon F/M candidate bank | `reference_results/monitoring_selection/pooled_summary.csv`, `paired_intervals.json`, `selection_diagnostics.csv` | [5](#5-historical-monitoring-selector-gain) |
| Table 3 | `final_consistency`, seed-467 development banks | `reference_results/final_consistency/development_banks/*/complete.json`, `development_selection.tex` | [6](#6-table-3-final-development-search) |
| Table 4 and three-seed diagnostics | `final_consistency`, matched CPU Wh variants and verified L1/GRU references | `reference_results/final_consistency/pooled_summary.csv`, `paired_intervals.json`, `per_class.csv`, `subset_metrics.csv`, `domain_metrics.csv`, `selection_diagnostics.csv` | [7](#7-table-4-final-three-seed-comparison-and-diagnostics) |
| Table 5, five-seed contrasts and monitoring point estimates | `five_seed_robustness`, separate post hoc extension | `reference_results/five_seed_robustness/pooled_summary.csv`, `paired_intervals.json`, `three_vs_five_summary.csv`, `three_vs_five_intervals.json`, `tables.md`, `summary.md` | [8](#8-table-5-post-hoc-five-seed-extension) |

Every result group also has a machine-readable entry in
[`reproduction_map.json`](reproduction_map.json). Validate this map without data,
models or experimental computation using:

```bash
.venv/bin/python scripts/check_reproduction_map.py
```

## Environment, access and separate run locations

Follow the README's Python 3.10 **CPU** installation. All device flags below are
`--device cpu`. Historical evidence/episode/monitoring neural fits ran on CUDA;
final Wh-branch fits and the five-seed extension ran on CPU (with the archived
PyTorch distribution). A CUDA rerun requires a **separately configured CUDA-enabled
PyTorch environment**. CPU-only PyTorch cannot run `--device cuda`. CPU embedding
generation and historical joint-encoder fits can be substantially slower. Even
with fixed seeds, a CPU rerun must not be promised byte-identical GPU predictions,
selected epochs, or scores. Retain the rerun's own hashes and provenance.

Use **separate fresh clones** for the historical chain (sections 1–4) and the
modern chain (sections 5–8), installing the package separately in each. For example:

```bash
git clone --branch csci467-final-v1.1 https://github.com/ang-iab/Agent-Failure-Recovery-public-release.git afr-reproduce-historical
git clone --branch csci467-final-v1.1 https://github.com/ang-iab/Agent-Failure-Recovery-public-release.git afr-reproduce-final
```

Run the following instructions from the appropriate clone's root. Clear inherited
`PYTHONPATH`, `PYTHONHOME` and any `AFR_*_RESULTS` / `AFR_*_ARTIFACTS` overrides.
Do not reuse an existing completed output directory to start another experiment.
The historical chain needs a real promoted shortlist; the modern cache-only
compatibility shortlist is **not** interchangeable with it.

### Shared data and cache prerequisites

1. Obtain permitted train/dev inputs via the pinned official
   [AgentProcessBench release](https://huggingface.co/datasets/LulaCola/AgentProcessBench)
   and the acquisition / `agent_error.release prepare-data` commands in
   [Level 3](REPRODUCING.md#level-3-regenerate-datacaches-and-retrain-not-run-for-packaging),
   or an author-approved filtered train/dev bundle. The dataset revision is
   `cd81f326aece8b0a3f6359e20df370690d3a98bf`. Never materialize a processed test file.
   The released domain filename `test.jsonl` is not our supervised partition;
   authorization is by the fixed task-component membership before decoding.
2. Materialize **existing** F/S/C/E memberships, without regrouping:

   ```bash
   .venv/bin/python -m agent_error.release init
   .venv/bin/python - <<'PY'
   from pathlib import Path
   from agent_error.release import copy_exact
   for name in ('partitions.json', 'partition_manifest.csv'):
       copy_exact(Path('manifests') / name,
                  Path('results/evidence_selection') / name)
   PY
   ```

   `copy_exact` refuses a conflicting existing destination. This extra copy avoids
   invoking `evidence.partitions.build`, whose historical fallback requires a
   separate `results/history_models/fold_manifest.csv`. The supplied fixed
   `manifests/partitions.json` and `partition_manifest.csv` already contain the
   exact memberships, including duplicate components; do not generate new folds.
3. Except for M0/M1/M2, build or restore the pinned frozen representations:

   ```bash
   .venv/bin/python scripts/download_encoder.py
   .venv/bin/python -m agent_error.representations --splits train dev --device cpu
   .venv/bin/python -m agent_error.evidence.memory --device cpu
   ```

   Encoder: `sentence-transformers/all-mpnet-base-v2`, revision
   `e8c3b32edf5434bc2275fc9bab85f82640a19130`, local path
   `artifacts/encoder/all-mpnet-base-v2`. Required outputs are component
   `train.npz` / `dev.npz` under
   `artifacts/representations/405767af62c5b1de294a6463fc59a4bf0a2dc9599376340130e2653784d7443f/`,
   their `results/history_models/representations/*_embedding_manifest.json`, and
   the message memory under
   `artifacts/evidence_selection/memory/4ec3853aab406028ad39dd7e4cf08f540977fe1b91b9ec7fd3af7bd236f850f7/`.
   Memory includes `candidates.npz`, `vectors.npy`, `tokens.npz`,
   `candidate_provenance.jsonl`, `message_chunks.json`, `complete.json` and
   `results/evidence_selection/memory_manifest.json`. Joint packets use the token
   and provenance files, not just vectors. See `configs/history_models.json` and
   `docs/ARTIFACTS.md` for chunking and checksums.

   **Historical chain:** do not run `release cache-registry` before `runner promote`.
   That helper writes a cache-only `frozen_shortlist.json`, which is deliberately
   insufficient for historical `seeds`, `ablations`, `outer` and `analysis`.
   **Modern chain:** run `release cache-registry` after cache generation as in
   section 5; its compatibility manifests are sufficient for final/five-seed runs.

Exact archived replay instead requires trusted external caches/checkpoints and
permitted prediction files, arranged at their recorded relative paths. The
existing `manifests/external_artifacts.json` profiles cover modern inference,
reference banks, three-seed and five-seed replay; they do **not** inventory the
entire older evidence/episode run trees. No public bundle URL exists. For those
older trees, either regenerate sections 2–4 in order or ask the author for the
specific trusted run directories described there, including their checkpoint
files and sidecars. Do not fake a completed run, shortlist, test log or hash to
satisfy a prerequisite. Source-only full retraining has not been executed in a
fresh environment; the complete command chain below is inspection-validated.

## 1. Initial M0/M1/M2 development results

**Location/protocol:** Section 5's 0.2627 / 0.5513 / 0.5357 development macro-F1,
all 5,959 training steps, original dev for C selection; `configs/midterm.json`.
These are not the later calibration-reserved or OOF fits. Included evidence:
`reference_results/midterm/{main_results.csv,hyperparameters.csv,environment.json}`;
use rows with `split=dev` and `domain=all` in `main_results.csv`. Historical test
aggregate rows are not regeneration instructions.

**Compatibility prerequisite:** the original CLI reads
`data/processed/manifest.json`, while safe release preparation writes
`data/processed/release_manifest.json`. After permitted preprocessing, verify
both train/dev byte hashes and the configuration, then copy the archived metadata
without overwriting a conflict:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import json
from agent_error.io import sha256
from agent_error.release import copy_exact
source = Path('reference_results/data/processed_manifest.json')
archived = json.loads(source.read_text())
assert archived['config'] == json.loads(Path('configs/midterm.json').read_text())
for split in ('train', 'dev'):
    path = Path('data/processed') / f'{split}.jsonl'
    assert sha256(path) == archived['splits'][split]['sha256'], split
release_path = Path('data/processed/release_manifest.json')
if release_path.exists():
    release = json.loads(release_path.read_text())
    assert release['original_test_materialized'] is False
    for split in ('train', 'dev'):
        assert release['splits'][split] == archived['splits'][split]
copy_exact(source, Path('data/processed/manifest.json'))
PY
test ! -e results/reproduced_midterm
test ! -e artifacts/reproduced_midterm
.venv/bin/python -m agent_error.experiment train \
  --config configs/midterm.json --data data/processed \
  --output results/reproduced_midterm --models artifacts/reproduced_midterm
```

The copied JSON contains historical split hashes, not test payloads. `train` opens
only train/dev, performs its training-only sanity check, selects C, and writes
`results/reproduced_midterm/{hyperparameters.csv,main_results.csv,selection.json}`,
dev metrics/predictions and sampled dev errors. Models go to
`artifacts/reproduced_midterm/M{0,1,2}.joblib`. No `finalize` or `test` command is
needed or permitted. This training procedure was executed in the initial stage;
the safe compatibility setup is documented and checked structurally in v1.1,
not run on research data in this revision.

## 2. Table 2: archived development comparison

**Protocol/evidence:** `configs/evidence_selection.json`,
`configs/history_models.json`, `configs/evidence_focused_contrasts.json`, and
`docs/evidence_protocol.md`. Fitting uses 5,238 steps / 110 components, calibration
reserves 721 / 19, and S is 1,227 development steps / 30 components. L0/L1 screen
C=.1/1. Wc/Wh screen rates .001/.0003 at seed 467, then repeat the selected rate
with seeds 467/468/469, max 20 epochs, patience 4. Archived Table 2 selects C=1
and rate .0003. The original `runner.ablation` rule selects each W family's best
seed-467 S score; do not substitute final-stage 20-epoch banks.

**Why the longer prerequisite chain:** the unchanged `promote` entry point picks
one H, W and J family; `seeds` and `ablations` read that frozen shortlist.
Consequently the complete historical CLI requires the hybrid and joint-packet
screens even though Table 2 shows only four rows. Joint J includes the historical
bounded final-two-block adaptation; documenting it here does not run or add a new
fine-tuning experiment. The early-stopped Wh/Wc results cannot be recreated by
running the modern Wh bank script instead.

After shared prerequisites in the **historical clone**, run in order:

```bash
.venv/bin/python -m agent_error.evidence.runner sanity --device cpu
.venv/bin/python -m agent_error.evidence.runner screen --device cpu \
  --families L0 L1 D0 D1 H0 H1 Qonly AOonly Structure DomainDiagnostic
.venv/bin/python -m agent_error.evidence.runner screen --device cpu \
  --families E1 E2 E3 RPool QPool W0 Wc Wh Wg
.venv/bin/python -m agent_error.evidence.joint packets --device cpu
.venv/bin/python -m agent_error.evidence.joint encode --device cpu
.venv/bin/python -m agent_error.evidence.joint sanity --device cpu
.venv/bin/python -m agent_error.evidence.runner screen --families J --device cpu
.venv/bin/python -m agent_error.evidence.runner promote
.venv/bin/python -m agent_error.evidence.runner seeds --device cpu
.venv/bin/python -m agent_error.evidence.runner ablations --device cpu
.venv/bin/python -m agent_error.evidence.analysis
.venv/bin/python - <<'PY'
from pathlib import Path
from agent_error.release import copy_exact
copy_exact(Path('configs/evidence_focused_contrasts.json'),
           Path('results/evidence_selection/focused_contrasts.json'))
PY
# The archived focused contrast requires all three selected-rate seeds.
for family in Wc Wh; do
  for seed in 467 468 469; do
    test -f "results/evidence_selection/runs/screen__${family}_lr0.0003_s${seed}/selection_predictions.csv" || {
      printf '%s\n' 'Selected-rate artifacts differ from the archived contrast; stop and report the rerun selection.'
      exit 1
    }
  done
done
.venv/bin/python scripts/evidence_additional_analyses.py
```

Outputs: `results/evidence_selection/runs/screen__*/` contains configs, learning
curves, selected checkpoint metadata, S/C predictions and metrics;
`artifacts/evidence_selection/models/` holds checkpoints. `development_summary.csv`
provides Table 2; `focused_development_intervals.json` provides
`Wh_lr0.0003_minus_Wc_lr0.0003` (historical +.0896 [.0409,.1433]). That last script
is the original historical driver, now included byte-for-byte; it uses
`history_analysis.group_bootstrap`, 2,000 whole-component draws, default seed 467,
and also reads component-encoding manifests, memory timing and
`joint_encoding_cost.json`. These cost dependencies are generated by the shared
representation and joint-encoding commands above. The optional old
`pipeline_profile.json` is not needed for the Wh−Wc interval.

The saved aggregate counterparts are under `reference_results/evidence_selection/`.
The historical commands ran on the documented original environment (neural CUDA).
The CPU spelling is a documented rerun path, not a claim of exact archived scores.
The guard before the focused analysis refuses a missing three-seed archived-rate
comparison: its fixed contrast names must not silently become a one-seed interval.
If a CPU rerun selects another rate, report that difference instead of forcing the
archived choice or claiming exact reproduction. Promotion outcomes must come from
that rerun's S; never copy an archived shortlist
onto incompatible new caches or replace failed checks with reference scores.

## 3. Earlier nested Wh/Wg comparison

**Location/protocol:** Section 5's .5214 Wh versus .5097 Wg and common-rate dev
qualification belong to `episode_relations`, **not** the later common-bank Wh
baseline. Configurations are `configs/episode_relations.json` plus the preceding
stage's actual `screen__Wh_lr0.001_s467`, `screen__Wg_lr0.001_s467` and
`screen__E3_s467/config.json`. Wh/Wg each search .0003/.001 with 20 epochs/patience
4; GRU retains .0003 with 30 epochs/patience 5. All use three seeds and fixed
F/S/C/E component membership. The common-development contrast fixes Wh/Wg at .001.

**Additional prerequisites:** finish section 2, then the original evidence outer
runs and their aggregate analysis. Episode fitting requires a real
`metric_version_manifest.json` from fixed-prediction reanalysis, not a dummy file.
That reanalysis reads the preceding stage's authorized outer predictions,
`complete.json`, `config.json`, `training.json`, `metrics.json`, `calibration.json`,
checkpoint hashes, and `nested_operating_summary.csv`. Its unchanged later
analysis also requires the reanalyzed seed-467 L1 reference. These are regenerated
below; a trusted older bundle must supply the same relative-path run/checkpoint
closure if using archived replay. No new transfer runs are needed for this paper.

```bash
.venv/bin/python -m agent_error.evidence.runner outer --device cpu
.venv/bin/python -m agent_error.evidence.analysis
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_episodes.py tests/test_episode_uncertainty.py \
  > results/episode_relations/metric_tests_initial.log
.venv/bin/python -m agent_error.episodes.reanalysis
.venv/bin/python -m agent_error.episodes.runs baselines --device cpu
.venv/bin/python -m agent_error.episodes.runs common_dev --device cpu
.venv/bin/python -m agent_error.episodes.analysis
```

`baselines` trains/selects Wh, Wg and E3 across three folds and seeds, reusing an old
run only when its exact configuration, inputs and checkpoint checks pass.
Selections live in `results/episode_relations/choices/`; per-run outputs in
`runs/`; new checkpoints in `artifacts/episode_relations/models/`.
`episodes.analysis` produces `nested_summary.csv`, `nested_seed_results.csv`,
`nested_fold_results.csv`, `nested_selection.csv` and
`paired_component_intervals.json`. Included immutable counterparts are
`reference_results/episode_relations/nested_summary.csv` and
`paired_component_intervals.json` (completed-stage versions also contain section
4's models). To regenerate the common-rate interval, complete section 4 and run
`supplement` there: that unchanged script also requires relation coverage/cost
outputs. Its included result is `common_rate_development_contrast.json`.

These baseline/reanalysis/analysis stages were executed historically. The v1.1
revision reads saved aggregate records only; it neither reruns fixed-prediction
analysis nor accesses the old prediction files.

## 4. Historical relations, count control and transition results

**Location/protocol:** Section 5's +.0021 [−.0070,.0089] is GRU+relations minus
GRU+nonrelational counts from `episode_relations`. It is not Wh's final schema/
revision comparison. `configs/episode_relations.json` defines the 12 seed-467
screens: GRU/Wg × relations/counts, T1 weights .1/.3 and T2 weights 1/2. Promotion
uses S macro-F1 and requires the count control for the chosen relation backbone.
The included `promotion_manifest.json` records GRU relations, GRU counts and Wg
T1=.1; the combined-model criterion failed. Keep negative runs.

After section 3 (all 27 matched baseline choices and common-development fits):

```bash
.venv/bin/python -m agent_error.episodes.relations
.venv/bin/python -m agent_error.episodes.sanity --device cpu
.venv/bin/python -m agent_error.episodes.continuation screen --device cpu
.venv/bin/python -m agent_error.episodes.continuation promote
.venv/bin/python -m agent_error.episodes.continuation nested --device cpu
.venv/bin/python -m agent_error.episodes.analysis
.venv/bin/python -m agent_error.episodes.supplement
```

V1 relation extraction creates `artifacts/episode_relations/relations/features.npz`
and supporting records from allowed train/dev prefixes; no v2 extractor is used.
`relation_rules_manifest.json`, `relation_build.json`, `relation_coverage*.csv`,
`extension_sanity.json` and the full screen precede promotion. The new nested
choices use inner S and separate C; `analysis` pools folds within each seed and
writes the summaries and intervals described in section 3. `supplement` writes
`common_rate_development_contrast.json`, per-class/coverage/cost supplements and
`execution_counts.json`. It expects the preceding relation and fixed-reanalysis
outputs, so it is not an independent saved-aggregate formatter.

Read the archived `E3_nonrel` versus `E3_rel` contrast and the `Wg_T1w0.1` rows in
`reference_results/episode_relations/`; do not confuse these with final-family
`Wh_counts` or final schema/revision features. These procedures were executed
historically; their public CPU sequence is inspection-validated only. Archived
neural checkpoint replay additionally requires the trusted older run/model bundle,
which is not publicly hosted or covered by the modern `reference_banks` profile.

## 5. Historical monitoring-selector gain

**Location/protocol:** the +5.98 percentage points in Section 5 is Wh's monitoring
selector M minus classification selector F at the 10% calibration target in
`monitoring_selection`. It comes from `configs/monitoring_selection.json` and
`docs/monitoring_selection_protocol.md`: same 636 checkpoints from 33 banks,
L1 C=.1/1, GRU .0003/30 epochs, Wh .0003/.001/20 epochs, no early stopping.
M optimizes onset-or-next-step detection on S; final thresholds come from C.
It is separate from all final comparison-branch monitoring differences.

In the **modern clone**, finish shared data, membership and frozen-cache setup,
then run:

```bash
.venv/bin/python -m agent_error.release cache-registry
.venv/bin/python -m agent_error.monitoring.banks --device cpu
.venv/bin/python -m agent_error.monitoring.evaluate calibrate --device cpu
.venv/bin/python -m agent_error.monitoring.evaluate outer --device cpu
.venv/bin/python -m agent_error.monitoring.analysis
```

The **analysis command is necessary**: it writes `pooled_seed_metrics.csv`,
`pooled_summary.csv`, `fold_metrics.csv`, `selection_diagnostics.csv` and
`paired_intervals.json` under `results/monitoring_selection/`. For the quoted gain,
read the saved Wh / target .1 / M-minus-F interval's `timely` metric and convert
its rate units to percentage points. The historical value is +5.98 pp, interval
[3.14,9.06]; do not subtract rounded table cells. Checkpoints/S probabilities are
under `artifacts/monitoring_selection/banks/`, C/E outputs under `selected/`,
with global selection and calibration freezes in the result root.

`release init` supplies the memberships required by these commands. Do not use
`monitoring.initialize` as a fresh-install substitute: its historical isolation
workflow expects `partition_summary.json` and a prior `preservation_manifest.json`.
Those administrative files are not inputs to the direct bank/calibration/outer/
analysis chain above. C-only `evaluate stability` is an additional historical
diagnostic, not required to regenerate the +5.98-point result or change thresholds.

This chain ran historically on CUDA. It also generates the exact 15 L1/GRU banks
(six L1 and nine GRU) needed by the final comparison; other Wh banks here belong
to the selector study. For archived reuse rather than regeneration, restore the
`reference_banks` profile and its runtime metadata from a trusted bundle. That
profile supplies final-stage L1/GRU references, **not the whole Wh F/M experiment**;
full archived selector replay additionally needs the Wh banks, C/E outputs and
`outer_complete.json` referenced by its manifests. Otherwise run this full chain.

## 6. Table 3: final development search

**Protocol/evidence:** `configs/final_consistency/protocol.json` and
`docs/final_consistency_protocol.md`. Six independently trained Wh families,
seed 467, two rates .0003/.001, all 20 epochs saved. Twelve development banks
use the calibration-reserved fitting split and original dev as S. This is a new
fixed-horizon protocol, not the archived Table 2 early-stopped comparison.
Included records: `reference_results/final_consistency/development_banks/*/complete.json`
and `development_selection.tex`; every displayed score/epoch is checked against
the corresponding candidate record by `scripts/check_release.py`.

After section 5, the following explicit sequence generates Table 3 **and** all
Table 4 banks, preserving the global all-choice freeze:

```bash
.venv/bin/python -m agent_error.release init
.venv/bin/python -m agent_error.final_consistency.features
.venv/bin/python -m agent_error.final_consistency.banks --sanity
.venv/bin/python -m agent_error.final_consistency.prepare
.venv/bin/python scripts/run_final_banks.py
```

The equivalent convenience command is
`AFR_PYTHON=.venv/bin/python bash scripts/retrain_final.sh`, which also executes
section 7. Use either the explicit sequence or the wrapper, **not both**.
`features` emits a versioned cache and `feature_manifest.json` / `applicability_audit.csv`.
It uses single-call cached embeddings, no new encoding. `prepare` checks real
L1/GRU reference bank sources, memberships, checkpoints/S probabilities and hashes;
a small saved aggregate manifest is not a substitute for those external files.
The fixed matrix writes `results/final_consistency/banks/screen__*/complete.json`,
per-epoch records/curves and `artifacts/final_consistency/banks/` checkpoints.
Each cell is the highest S macro-F1 within its bank; selection between rates uses
S only, with the recorded tie rule. These CPU fits ran in the final stage;
none ran in this documentation revision.

## 7. Table 4: final three-seed comparison and diagnostics

Continue section 6 in the same modern clone:

```bash
.venv/bin/python -m agent_error.final_consistency.evaluate select
.venv/bin/python -m agent_error.final_consistency.evaluate calibrate
.venv/bin/python -m agent_error.final_consistency.evaluate outer
.venv/bin/python -m agent_error.final_consistency.analysis
```

`select` freezes all S choices before C; `calibrate` freezes the original 10/20%
strict clean-trajectory thresholds before E; `outer` produces one authorized E
prediction per selected model and the separate development predictions. The final
modules use CPU internally; they have no `--device` flag. The 108 new outer banks
plus 12 development banks are distinct from the 15 verified reused L1/GRU banks.
Do not refit a larger baseline, swap selectors, or treat old Wh F/M fits as this
stage's matched Wh baseline.

`analysis` produces `results/final_consistency/{pooled_summary.csv,pooled_seed_metrics.csv,fold_metrics.csv,fold_mean_f1.csv,paired_intervals.json,per_class.csv,domain_metrics.csv,subset_metrics.csv,development_metrics.csv,selection_diagnostics.csv}`.
Confusion matrices, full per-class supports and episode/miss/delay denominators
are in `pooled/*_metrics.json`; authorized row predictions remain local.
Availability subsets use the frozen feature `availability.csv`, before model wins
are observed. The included aggregate counterparts and `applicability_audit.csv`
cover Table 4, its contrasts, per-class/subset findings and both monitoring targets.
All folds pool separately per seed; intervals use the same 2,000 whole-component
draws with seed 947 and average seed-specific differences, not probabilities.

Cost numbers are measurements from those actual runs, not deterministic target
scores. `banks/*/complete.json` records `training_and_selection_seconds` and
`process_max_rss_kib`; their sum and maximum over the 120 new banks yield the
reported process time and peak memory. The archived summary is
`reference_results/final_consistency/cost_summary.json`. New hardware will produce
new timings. The isolated bank repeat is the explicit
`python -m agent_error.final_consistency.reproduce` command (after selection),
not part of fitting the main table; its historical verification is recorded in
`reference_results/final_consistency/verification.json`. Neither it nor the
historical 67-test suite is rerun by a paper build. The 67 automated tests refer
to that earlier experimental snapshot, not the later 109 release tests or 83
report checks; current test-suite size is not expected to reproduce that count.

## 8. Table 5: post hoc five-seed extension

**Protocol/evidence:** `configs/five_seed_robustness.json` and
`docs/five_seed_robustness_protocol.md`. Retain 467/468/469, add fixed 470/471;
four families (Wh, both, counts, current capacity), three folds, two rates,
20 saved epochs = exactly 48 new banks. Stop at five seeds regardless of results.
This remains post hoc and exploratory, not independent confirmation.

Prerequisites are the completed section-7 bank/selection/calibration/outer/analysis
outputs, all 72 retained banks for those four families (including all per-epoch
checkpoints and S probabilities), frozen features, data/cache hashes and the
runtime `results/history_models/frozen_manifest.json` and
`results/evidence_selection/frozen_shortlist.json` made by `cache-registry` in
this modern chain. Do not restore archived hash metadata over regenerated arrays.
`preflight` validates every dependency and retains original predictions; it does
not train replacements for a failed hash check.

```bash
AFR_PYTHON=.venv/bin/python bash scripts/retrain_five_seed.sh
```

That wrapper's exact order is:

```bash
mkdir -p results/five_seed_robustness
.venv/bin/python -m agent_error.five_seed_robustness.runner preflight
.venv/bin/python -m agent_error.five_seed_robustness.runner train
.venv/bin/python -m agent_error.five_seed_robustness.runner select
.venv/bin/python -m agent_error.five_seed_robustness.runner calibrate
.venv/bin/python -m agent_error.five_seed_robustness.runner evaluate
.venv/bin/python -m agent_error.five_seed_robustness.analysis
.venv/bin/python scripts/summarize_five_seed_robustness.py
```

Use the wrapper **or** its expanded sequence once in a fresh extension output root.
Outputs under `results/five_seed_robustness/` include `pooled_summary.csv`,
`pooled_seed_metrics.csv`, `fold_metrics.csv`, `fold_mean_f1.csv`, `per_class.csv`,
`domain_metrics.csv`, `paired_intervals.json`, `three_vs_five_summary.csv`,
`three_vs_five_intervals.json`, `per_seed_contrasts.csv`, `per_fold_contrasts.csv`
and `tables.md`. The final summarizer only formats saved results and differences;
the preceding `analysis` actually computes metrics and paired intervals.
`training_execution.json` records elapsed orchestration time; bank records contain
summed process times. The included `cost_summary.json` preserves the original
measured costs; a rerun need not reproduce runtime. The public saved `summary.md`
is a human-written interpretation of those outputs, not an extra experiment.

The original CPU extension was executed and verified. It is not rerun for v1.1.
The `five_seed` artifact profile supports archived prerequisite restoration when
an approved bundle is available; it is not publicly hosted. Without it, regenerate
sections 5–7 first. All three reported classification intervals include zero;
monitoring values in the paper remain point estimates at differing actual FAR.

## Qualitative review, data statistics and verification claims

Human judgments are **not generated by training**. The old 15-case guided midterm
review motivated H1/H2. The final package selected 18 development-model cases
(12 random errors, three corrections, three regressions) from seed-467 frozen
outputs, and 20 extraction records; the author completed 18 model judgments and
eight extraction judgments. Twelve extraction entries remain pending, blank and
unreviewed. Labels and predictions were discussed in an AI-assisted, unblinded
walkthrough. `docs/review_scope.json` and the paper state the confirmed scope:
only final-model case 2 has a schema check, none has revision inputs. These are
not population accuracy estimates or mechanistic validation.

`agent_error.final_consistency.review` contains the original `extraction` and
`errors` package-generation entry points. They require the local allowed raw
prefixes, feature provenance and selected development predictions, and generate
**blank** human fields. They do not reconstruct the author's completed judgments.
Raw exports and traces are intentionally not public; reproducing the review
requires actual inspection and separately recorded human responses. Do not modify
the included scope record to imply new review completion.

Section 3's original split/class/length counts come from the six
`reference_results/data/` aggregate/provenance files. Their release and extraction
conventions are documented; the original supervised-test counts are historical
metadata, not authorization to open or recompute its payload. Literature numbers
come from the cited primary papers, not this repository's experiments.

## What is verified, and what remains external

- **Executed in v1.1:** safe code/parser/path/configuration inspection; saved-table
  formatting; report and flat-package builds; reporting/map checks; release-file
  hash verification. No training, inference, data processing, selection,
  calibration, metric recomputation or original-test access.
- **Executed in earlier research:** the named historical stages, final 120-bank
  matrix, one isolated repeat and post hoc 48-bank extension. Their recorded
  summaries, configurations and selection metadata are evidence of those runs,
  not evidence that a fresh CPU installation recreates every score byte-for-byte.
- **Previously verified release level:** isolated dependencies/imports, saved
  aggregates and paper, plus a six-step trusted development-checkpoint fixture.
  This pass does not repeat that inference fixture. See `VERIFICATION.md` for its
  historical count and tolerance, not a new experiment claim.
- **External dependencies:** approved train/dev data; pinned encoder and complete
  component/message caches; checkpoint/S/C/E banks for archived replay. Modern
  profiles have exact inventories; older evidence/episode replay additionally
  needs the run closure listed above. No public bundle is hosted. The documented
  source-regeneration chains avoid an unexplained shortlist, missing fold file,
  placeholder metric manifest, or private administrative preservation file, but
  end-to-end retraining in a fresh environment remains **unverified**.
- **Private by design:** completed human exports and raw review snippets; these
  cannot be regenerated as genuine judgments by an automated command. Graders can
  rebuild/check published numeric tables and the paper from included aggregates;
  exact archived model replay requires the separately supplied artifacts.
