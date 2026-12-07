# Reproducing this release

Run from the repository root, with `PYTHONPATH` unset. Use the README installation.
`reference_results/` is immutable evidence; new outputs go to ignored `results/`,
`artifacts/`, and `build/`. Use a separate fresh checkout for a full rerun.
Do not mix regenerated checkpoints with archived hashes. Never execute the legacy
all-split preprocessing or original-test experiment commands.

## Reported results and reproduction commands

The complete [paper-to-workflow map](REPORTED_RESULTS.md) covers every historical
and final numerical comparison quoted in the paper: initial M0/M1/M2, archived
Table 2 and its interval, nested Wh/Wg, relations/counts, monitoring selection,
Table 3, Table 4 and Table 5. It lists exact ordered commands, configuration and
cache prerequisites, output paths, historical execution evidence and remaining
external-artifact limitations. Table 1 is an architecture definition.

Use **csci467-final-v1.1** for these instructions. The original `csci467-final`
tag remains unchanged. Historical and modern chains use separate fresh checkouts;
the cache-only shortlist below cannot replace the earlier promoted shortlist.
Saved-table rebuilding is not experimental regeneration. See the map's safe
manifest-compatibility step before using the original baseline training CLI.

## Level 1: format saved aggregates and compile

```bash
.venv/bin/python -m agent_error.release tables
bash scripts/build_paper.sh
.venv/bin/python scripts/check_release.py
.venv/bin/python scripts/package_paper.py
```

`tables` formats existing CSV/JSON means, SDs, and saved contrasts under
`build/tables/`; it does not recompute F1, intervals, thresholds or selections.
The paper is already flat and contains the authoritative supplied table bodies.
It does not read data during compilation. For Tectonic, set `TECTONIC` to its
executable. TeX packages may be fetched on first compilation. No fonts are bundled.
The check script compares the paper's values with archived aggregates.

## Level 2: load one recorded model on allowed inputs

No checkpoint is embedded in the public source archive. First obtain an
author-approved **train/dev-only** artifact bundle arranged by the relative paths
in `manifests/external_artifacts.json`. There is no invented public download URL.
For the exact archived representative checkpoint:

```bash
.venv/bin/python -m agent_error.release init
.venv/bin/python -m agent_error.release restore-artifacts --profile inference --bundle /path/to/approved-bundle
.venv/bin/python -m agent_error.release predict \
  --candidate screen__Wh_both__seed467__rate0.0003__epoch20 \
  --partition selection --limit 6 --output build/fixture_predictions.csv
```

Omit `--limit` only when explicitly intending the complete permitted partition.
Other exact IDs are recorded in `reference_results/final_consistency/selection_manifest.json`;
provide their declared checkpoints in addition to the common caches. Supported
roles are selection, calibration, and evaluation within original train/dev,
never the original test. Frozen archived selections and thresholds establish
access order. This entry point exports scores/predictions, not newly selected
thresholds or benchmark metrics. PyTorch/joblib archives must come from the trusted
research export and match their SHA-256 values; do not load arbitrary pickles.
The release fixture used CPU PyTorch 2.6.0+cpu against original CPU saved outputs.

## Level 3: regenerate data/caches and retrain (not run for packaging)

### Acquisition and causal preprocessing

The official source is [AgentProcessBench](https://huggingface.co/datasets/LulaCola/AgentProcessBench),
revision `cd81f326aece8b0a3f6359e20df370690d3a98bf`. Obtain the four domain release
files using the Hugging Face API, subject to upstream terms:

```bash
.venv/bin/python - <<'DATA'
from huggingface_hub import snapshot_download
snapshot_download('LulaCola/AgentProcessBench', repo_type='dataset',
    revision='cd81f326aece8b0a3f6359e20df370690d3a98bf',
    allow_patterns=['bfcl/test.jsonl','gaia_dev/test.jsonl','hotpotqa/test.jsonl','tau2/test.jsonl'],
    local_dir='downloads/AgentProcessBench')
DATA
.venv/bin/python -m agent_error.release prepare-data --raw downloads/AgentProcessBench
.venv/bin/python -m agent_error.release init
```

The upstream release calls each file `test.jsonl`; those are not our supervised
test partition. `prepare-data` authorizes trajectory IDs against the existing
manifest **before decoding messages**. It uses the unchanged extractor/grouping,
checks permitted processed hashes, and retains only allowed raw train/dev rows in
`data/raw/`. It never materializes a processed test file. Upstream acquisition and
this full conversion were not executed during packaging; only synthetic
metadata-before-decoding tests were run. An operator who must avoid downloading
any protected bytes should instead use an author-approved filtered train/dev
bundle. No raw release is redistributed in this repository.

### Frozen representations

```bash
.venv/bin/python scripts/download_encoder.py
.venv/bin/python -m agent_error.representations --splits train dev --device cpu
.venv/bin/python -m agent_error.evidence.memory --device cpu
.venv/bin/python -m agent_error.release cache-registry
```

The sole encoder is `sentence-transformers/all-mpnet-base-v2`, revision
`e8c3b32edf5434bc2275fc9bab85f82640a19130`. Its 768-dimensional embeddings use
384-token inputs (382 content plus specials). Long inputs are chunked, not silently
truncated. Content-hash chunk caches and component/message metadata are reused.
The old extreme observation makes cache generation materially more expensive than
classifier fitting; the actual recorded cost is in
`reference_results/evidence_selection/encoding_cost_accounting.json`. CPU embedding
generation can be substantially slower. No encoder search or fine-tuning is required.
`cache-registry` records actual regenerated cache hashes in runtime compatibility
manifests without changing archived results. GPU/CPU and library differences may
prevent byte-identical cache reconstruction; such a rerun is a reproduction,
not an exact replay of archived predictions.

Optional GPU: `--device cuda` requires a separately configured CUDA-enabled
PyTorch environment; the README's CPU-only installation does not support it.

### Reference banks, final comparison, and extension

Exact replay can restore the `reference_banks` profile from the approved bundle.
For regeneration instead, these unchanged commands build the existing common
L1/GRU/Wh reference stage and its frozen F/M selections (33 banks), including the
15 L1/GRU banks needed by the final comparison:

```bash
.venv/bin/python -m agent_error.monitoring.banks --device cpu
.venv/bin/python -m agent_error.monitoring.evaluate calibrate --device cpu
.venv/bin/python -m agent_error.monitoring.evaluate outer --device cpu
.venv/bin/python -m agent_error.monitoring.analysis
AFR_PYTHON=.venv/bin/python bash scripts/retrain_final.sh
AFR_PYTHON=.venv/bin/python bash scripts/retrain_five_seed.sh
```

Before starting from restored banks, also restore runtime manifests declared by
that profile; `restore-artifacts` does this and refuses divergent existing files.
The final comparison trains six independent Wh-family variants at rates .0003 and
.001 for 20 saved epochs: 108 outer banks plus 12 seed-467 development banks, with
one fitting-only sanity run. L1 and GRU reference fits are reused only after
manifest/hash checks. The three outer folds keep F (fit), S (selection), C
(calibration), and E (evaluation) component-disjoint. S chooses macro-F1; C fixes
strict score thresholds at nominal 10% and 20% clean-trajectory FAR before E.

The separate post hoc extension adds **exactly 48 banks**: four families, seeds
470/471, three folds, two rates. It retains seeds467–469 and stops at five. It
reuses original three-seed outputs; restoring the `five_seed` profile is an
alternative to regenerating those prerequisites. Every seed pools folds separately;
paired bootstrap draws resample whole components with 2,000 fixed resamples.
No probabilities are averaged into an ensemble. Reproducing a known extension
is not a new prospective experiment, even though the original frozen protocol
records the historical pre-training seed-provenance check.

These scripts retain fixed relative paths and refuse already completed runs.
The exact archive profile depends on large caches/checkpoints/predictions that
are not publicly hosted yet. Full acquisition, encoding, 33-bank reference fitting,
120-bank final fitting and 48-bank extension were **not rerun** for packaging.
Their entry points/dependencies were traced; only the small loading/prediction
fixture was executed. Bitwise-equivalent retraining is not claimed.

## Historical scope

`reference_results/midterm/main_results.csv` contains separately labeled historical
dev/test aggregates, not protected example-level outputs. The archived development
attention results used their earlier fit/early-stopping protocol; do not rank them
against final OOF results. Final branch ablations, L1 and GRU remain three-seed
(or deterministic L1) rows; only the four specified families have five-seed rows.
Protocols and negative results remain available. Archival analysis/review modules
are retained to trace source hashes; they are not necessary to rebuild the paper
and may require private review artifacts intentionally absent from this release.
