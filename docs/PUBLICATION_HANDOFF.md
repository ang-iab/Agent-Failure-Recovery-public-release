# Public release status and submission handoff

The project is published as **Agent-Failure-Recovery-public-release**:
<https://github.com/ang-iab/Agent-Failure-Recovery-public-release>.
The paper's Code link points to this repository. The project's own code uses the
existing MIT license, Copyright (c) 2026 Ang Qi; third-party terms remain separate.
Use the annotated `csci467-final-v1.1` tag for the revised submission version.
The original `csci467-final` tag and commit are preserved. The bounded v1.1 pass
changes paper typography and reproduction documentation, not scientific results;
see [the complete command map](REPORTED_RESULTS.md).

The publication correction restores six reviewed aggregate/provenance files that
an unanchored ignore rule omitted. They total 8,364 bytes and match the earlier
release manifest exactly. The root runtime `data/` stays ignored. LICENSE and all
intended release files are covered by the refreshed manifest; the manifest excludes
its own bytes. The original research Git history, raw data, models, caches and
personal review exports are not included.

## Reproduction and remaining grader limitations

- Included saved aggregates support table and paper reconstruction without data
  or model access. The original test remains locked.
- Archived checkpoint inference requires the external artifacts listed in
  `manifests/external_artifacts.json`. The checkpoint/cache bundle is **not publicly
  hosted**; a source-only clone does not provide archived model inference.
- Full retraining from a fresh environment has **not been verified**. The documented
  regeneration path and pinned inputs are distinct from the verified saved-output
  and small historical checkpoint-fixture workflows.
- Decide separately whether to provide a permitted train/dev-only artifact bundle;
  publish any eventual URL/checksum only after verifying access and redistribution
  terms. Never include the locked test, raw judgments or unnecessary raw traces.

Before tagging, verification uses a fresh anonymous clone of the exact pushed
commit: metadata tracking, all manifest sizes/hashes, LICENSE coverage, saved-table
formatting, reporting and reproduction-map checks, and access to the PDF/Overleaf
package. Tag conflicts
must be resolved explicitly, not by moving an existing tag silently.

The author still submits the required materials through the course portal; no
course submission is performed by repository publication. The eight completed
extraction judgments remain limited AI-assisted diagnostics, with twelve entries
pending/blank/unreviewed. No additional review or experiments are required for
this fixed release. Historical execution records and protocols retain the names
and publication status that applied when they were written.
