# History-Aware Agent Error Detection

**Ang Qi · USC CSCI 467 · public final release**

Predict an agent step as incorrect/harmful (−1), neutral/exploratory (0), or
correct/helpful (+1), after its action and immediate visible tool results.
Only the available prefix is used. Neutral is a supplied class, not uncertainty.
This is offline detection research, not an agent-repair system.

Read [the final paper](paper/final_report.pdf), [reproduction instructions](docs/REPRODUCING.md),
[all reported results and their commands](docs/REPORTED_RESULTS.md),
[artifact inventory](docs/ARTIFACTS.md), and [publication handoff](docs/PUBLICATION_HANDOFF.md).
Published repository: [Agent-Failure-Recovery-public-release](https://github.com/ang-iab/Agent-Failure-Recovery-public-release).
Use the annotated `csci467-final-v1.1` tag for the revised submission version.
The original `csci467-final` tag remains available unchanged.

## Findings and models

Matched development comparisons favored execution history. Wc attends to current
evidence; Wh adds selected history unconditionally; Wg learns a history gate.
They are independently trained. The final Wh refinement adds small nonlinear
corrections for visible required-argument checks and related-attempt comparisons.
Unavailable checks have zero direct correction; unavailability does not mean valid.
L1 (separated TF-IDF history), a forward GRU, each individual branch, a counts
control, and a current-capacity control are retained.

| Exploratory pooled OOF comparison | Wh | Wh + both | Counts | Current capacity |
|---|---:|---:|---:|---:|
| Original three seeds: macro-F1 mean ± sample SD | .5105 ± .0090 | .5302 ± .0107 | .5336 ± .0067 | .5290 ± .0052 |
| Post hoc five seeds: macro-F1 mean ± sample SD | .5055 ± .0096 | .5301 ± .0076 | .5269 ± .0173 | .5212 ± .0154 |

The five-seed combined-minus-Wh, counts, and capacity differences are respectively
+.0246 [−.0038, .0523], +.0032 [−.0082, .0123], and +.0088 [−.0004, .0157]
(paired 95% component-bootstrap intervals). All include zero. The controls do not
establish a specific benefit from schema/revision reasoning; intervals containing
zero do not establish equivalence. Five-seed timely detection at the nominal 10%
calibration target is 12.54% for Wh and 15.77% for combined, with realized clean
FAR 7.91% and 9.25%. These are point estimates, not equal-FAR improvements.

Seeds are training repetitions, not independent datasets or a probability ensemble.
The five-seed extension was decided after seeing the three-seed results. All OOF
results reuse studied training folds. The original supervised test was examined in
earlier work and remains **locked**. No generic command evaluates it. Historical
aggregate test values are retained only in explicitly archived summaries.

The AI-assisted, unblinded review completed 18 final-model cases and 8 extraction
cases; 12 extraction entries remain pending/blank/unreviewed. Only model-review
case 2 has an available schema check; none has revision inputs. Review changes do
not establish the added branches caused changed predictions. Raw review exports
and source traces are not distributed here.

## Install and quick verification

Use a fresh Python 3.10 environment (the release was checked on Linux, CPU).

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install 'pip==25.3' 'setuptools==80.9.0' 'wheel==0.45.1'
.venv/bin/python -m pip install 'torch==2.6.0+cpu' --no-deps --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-history.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps .
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python -m agent_error.release tables
.venv/bin/python scripts/check_reproduction_map.py
bash scripts/build_paper.sh
.venv/bin/python scripts/package_paper.py
```

The last two commands require a normal TeX Live/Overleaf installation with the
instructor's ICML 2021 dependencies, or `TECTONIC=/path/to/tectonic`.
The verified CPU dependency snapshot is `requirements-release-verified.txt`.
No model or dataset download is needed for tests or saved-table/paper rebuilding.
One explicitly marked integration test skips without external caches.

## Three reproduction levels

1. **Saved outputs → tables and paper:** included aggregate summaries; no prediction
   files, metric computation, inference, or research data needed. Verified locally.
2. **Trusted checkpoint → permitted predictions:** restore the declared train/dev
   artifacts and use `agent_error.release predict`. A six-step development fixture
   was checked against archived probabilities. This is not a full evaluation run.
3. **Retraining:** acquire permitted data, build pinned caches, restore or regenerate
   reference banks, then run the three-seed and fixed five-seed scripts. These are
   explicit expensive operations. Full retraining was not rerun for this release.
   External archived artifacts are not currently hosted as a public download.

Exact commands, prerequisites, supported scope, and remaining delivery decisions
are in [REPRODUCING.md](docs/REPRODUCING.md) and [ARTIFACTS.md](docs/ARTIFACTS.md).

## Layout and provenance

- `src/agent_error/`: original scientific implementation plus portable release entry points.
- `configs/`, `manifests/`: fixed rules, encoder revision, task components, F/S/C/E memberships.
- `reference_results/`: immutable small aggregate results and provenance; never generated outputs.
- `tests/`, `scripts/`: causal/masking/grouping/calibration tests and explicit commands.
- `paper/`: supplied revised writing, original ICML 2021 style, checked PDF and flat Overleaf ZIP.
- `docs/`: protocols, reproduction, release changes, and publication decisions.

Source provenance and per-file hashes are in `RELEASE_MANIFEST.json`. Original
research Git history, datasets, model files, caches, environments, raw traces,
credentials, and personal judgments are excluded. The project's own code is
distributed under the [MIT license](LICENSE), copyright (c) 2026 Ang Qi.
Third-party materials retain their applicable terms and notices; see
[license scope](docs/LICENSE_DECISION.md).
