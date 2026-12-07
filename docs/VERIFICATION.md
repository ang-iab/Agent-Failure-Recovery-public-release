# Local release verification

## Executed

- Fresh Python 3.10.20 virtual environment with system site-packages disabled;
  separately installed pinned dependencies and the candidate as a non-editable
  package. Imports of agent_error, NumPy and PyTorch resolve inside that environment,
  not the original checkout. The existing Python interpreter's standard library
  is reused; research-environment packages are not inherited. `pip check` passed.
- **109 tests passed, one skipped** in 7.06 s. The skip requires an external real
  cache. Tests cover alignment, causality, grouping, masking, objectives, episode
  metrics, calibration/selection, shared bootstrap groups, and release test lock.
  Synthetic fixtures are correctness tests, not experimental results.
- Saved-table formatting succeeded in an isolated copied candidate with empty
  HF cache and offline HF mode. No metric, interval or threshold was recomputed.
- A trusted archived Wh+both checkpoint predicted **six permitted development
  steps** from explicitly restored, checksummed artifacts. All argmax predictions
  matched the archived S probabilities. Maximum absolute probability difference:
  **2.98023224e-07**; comparison tolerance
  `atol=1e-7, rtol=1e-6`. This is numerical equivalence, not bitwise equality.
  PyTorch2.6.0+cpu differs from the archived CUDA-distribution wheel used on CPU.
- **83 report checks** passed: all numerical table rows, declared development
  checkpoint scores, unrounded saved classification contrasts/intervals,
  five-seed monitoring point estimates, author, sections, citation keys, page
  count and review accounting. No prediction-level test files were used.
- Repository paper and independent five-file flat Overleaf ZIP compiled with
  Tectonic; identical page text and pagination, **6 content + 1 reference page**.
  All seven pages were rendered and visually inspected. No overfull boxes,
  unresolved citations/references or missing glyphs remained. Benign underfull
  boxes and inherited duplicate table destination warnings remain in the TeX log.
- Candidate-only inspection found no credential-pattern matches, machine-specific
  absolute paths or disallowed data/model/review payloads. This is an inspected
  release surface, not an unlimited security guarantee.
- Preservation: 196 initial source/report files,
  198 export source files and
  3727 declared permitted external assets
  matched their recorded hashes. Two raw human exports matched their earlier
  preservation hashes; 4981 existing artifact
  metadata entries and original Git status were unchanged. Protected test payloads
  were not opened, copied, scored or hashed.

## Not executed or established

No full data conversion, embedding generation, training banks, additional seeds,
model selection, calibration, bootstrap analysis or original-test operation was
run. Full retraining has **not** been verified on a fresh machine. The code paths
and prerequisites were traced, while only the small checkpoint fixture was run.
No public artifact hosting, remote publication, grader access or license choice
was established. No commit, push, visibility change or submission occurred.

## Resolved build/install attempts

The old pip23 resolver rejected CPU PyTorch's typing-extensions dependency name;
the fresh environment only was updated to pip25.3, and the CPU wheel plus pinned
requirements then installed successfully. The system MiKTeX build lacked its
format and attempted unwritable user configuration, so it was not used or modified.
Tectonic used an explicitly copied TeX cache; missing standard TeX resources were
fetched into that private cache. No tool binaries, caches or fonts are distributed.

Exact commands, logs, source backups, failed attempts, source hashes and permitted
fixture provenance are retained in the separate private release audit directory.
