# Artifact and dependency inventory

The machine-readable inventory is `manifests/external_artifacts.json`: every
existing external asset has a relative path, SHA-256, size, purpose and profile.
`RELEASE_MANIFEST.json` hashes included files and records source provenance.
No artifact URL is invented. Archived trained models/caches are available in the
author's research workspace, not a verified public distribution. Publication must
choose whether to provide an approved train/dev-only artifact bundle or rely on
the documented regeneration route. A source-only clone is enough for level1;
it is not enough for archived model evaluation.

| Material | Included? | Purpose / obtain or regenerate |
|---|---|---|
| Source, configurations, exact component memberships | Yes | `src/`, `configs/`, `manifests/`; no new split generation |
| Small selection/calibration/protocol manifests and aggregate metrics | Yes | Immutable `reference_results/`; includes inconclusive/negative controls |
| Dataset release | No | Pinned official HF revision in `REPRODUCING.md`; upstream terms apply |
| Processed train/dev and filtered visible raw rows | No | Allowed manifest + unchanged extraction, or approved bundle; exact hashes recorded |
| Original supervised test payload | **Excluded and locked** | Not needed by this release; historical aggregates only |
| Frozen MPNet weights/tokenizer | No | `scripts/download_encoder.py`; pinned revision, upstream license; no remote code |
| Component train/dev vectors | No | `agent_error.representations`; key `405767af62c5b1de294a6463fc59a4bf0a2dc9599376340130e2653784d7443f` |
| Message/chunk candidates and vectors | No | `agent_error.evidence.memory`; key `4ec3853aab406028ad39dd7e4cf08f540977fe1b91b9ec7fd3af7bd236f850f7` |
| Schema/revision feature cache | No | `agent_error.final_consistency.features`; frozen source/version signature in included feature manifest |
| 15 L1/GRU reference banks with S/C/E outputs | No | `reference_banks` profile or unchanged monitoring-stage regeneration |
| Final/five-seed banks, checkpoints, authorized row predictions | No | Original hash inventory; approved bundle or explicit retraining scripts |
| Raw personal judgments and review source traces | No | Private author records; only scope/counts and paper discussion are included |
| TeX/fonts/system environments | No | Standard TeX Live/Overleaf or Tectonic; original ICML style files included |

Profiles distinguish a minimal representative inference path from full bank
reuse. `check-artifacts` validates exact archived bytes; newly regenerated
artifacts may legitimately have different hashes and must retain their own new
runtime manifests. Never change the immutable archive inventory to hide a mismatch.
An operator can assemble a permitted bundle from the relative-path allowlist;
`restore-artifacts` copies only declared files, validates hashes, and rejects
protected test paths. The minimal inference profile is approximately 243 MB;
full bank replay is much larger and should remain outside Git.

The final-model code relies on source-hash inventories covering entire original
subpackages, including some historical audit/report helpers. Those modules are
retained for reproducibility; invoking optional archival helpers may require
private review files. The supported public workflows are the explicit commands
in `REPRODUCING.md`, not every historical module's standalone CLI.
