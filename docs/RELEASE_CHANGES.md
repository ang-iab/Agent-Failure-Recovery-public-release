# Changes made for local release preparation

This is the historical preparation record. Current publication and MIT-license
status are documented in [PUBLICATION_HANDOFF.md](PUBLICATION_HANDOFF.md) and
[LICENSE_DECISION.md](LICENSE_DECISION.md); the paper now links to the public repository.

The candidate comes from the **actual working tree**, source commit
`3b551b0c34ab96b3ec04a76ceb1b7759e4a5f8b5`, which was clean at inspection.
Ignored caches and the supplied paper were inspected separately. It is not a
fresh remote clone or an assumption that remote main matches local files.
No existing source, results, reports, personal judgments or Git state were changed.

## Implementation and packaging

Scientific model, feature, loss, grouping, encoder, selection, calibration and
metric modules are byte-identical to the research source. They include the final
method, individual branches, counts/capacity controls, L1/GRU and fixed five-seed
extension. Root historical modules and protocols remain where needed by imports
or frozen source-hash manifests; optional archival reporting modules are not a
promise to distribute their private inputs.

The only existing runtime-file edits are (1) install the already existing
original-test guard when the package is imported, and (2) refuse the legacy
all-split preprocessing CLI. New `agent_error.release` entry points materialize
fixed memberships, authorize raw train/dev records before message decoding,
register regenerated caches, restore hash-checked permitted assets, format saved
summaries, and load a trusted checkpoint. An optional real-cache test now explicitly
skips without those external prerequisites. No model behavior was redesigned.
The original full-release downloader was omitted because it decodes protected
rows. The documented acquisition/conversion path retains the original assignments.

Small numerical records are copied unchanged under `reference_results/`. Large
models, arrays, datasets, raw source traces and human exports are excluded. A
hash-addressed external inventory declares their purpose and regeneration route.
No old Git database, virtual environment, machine configuration or fonts are packed.

## Supplied paper

The supplied ZIP exactly matched requested SHA-256
`a4fe2156e839428040c5dd6501047cb0fb5f2926e879fc80a1da17e06b05e39e`.
It is the writing source; the older server report was not substituted.

The local legacy-font Tectonic build dropped 19 Unicode apostrophes. The candidate
uses normal TeX apostrophes instead. The supplied rewrite also spilled its
conclusion onto a seventh content page in this build. Six paragraphs of repeated
explanation were shortened by 108 whitespace-delimited words to restore six
content pages. No margins, fonts, spacing settings or table sizes were changed.
All five tabular bodies, numerical claims, Ang Qi's author entry, bibliography,
ICML style and bibliography-style bytes are preserved. Exact before/after source
and the layout diff are retained in the private release audit.

Both repository and independently extracted flat builds have six content pages
plus one reference page and identical per-page text. The PDF timestamps/identifiers
can differ, so byte-identical PDFs are not claimed. The original ZIP is unchanged.
The earlier repository URL remains pending replacement after a real public URL
and grader access have been verified.
