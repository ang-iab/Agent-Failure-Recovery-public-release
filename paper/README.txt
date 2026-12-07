CSCI 467 final report — revised writing with separate post hoc five-seed results
Author: Ang Qi. Instructor template: unchanged ICML 2021.

This is the flat Overleaf source. Upload the ZIP, select main.tex, and compile
with pdfLaTeX/BibTeX. A normal TeX Live installation can use latexmk -pdf main.tex.
Tectonic --keep-logs main.tex is also supported and was checked for this release.
Only main.tex, main.bib, icml2021.sty, icml2021.bst and this README are required.
No external figures, fragments, fonts, data or model files are bundled.

The supplied CSCI467_Final_Revised_Overleaf.zip had SHA-256:
a4fe2156e839428040c5dd6501047cb0fb5f2926e879fc80a1da17e06b05e39e
The release copy corrects 19 Unicode apostrophes for the legacy font setup and
shortens repeated prose to fix a seventh-content-page overflow in the isolated
Tectonic build. All five table bodies, numerical claims, bibliography entries,
author and style files are unchanged. The checked result has six content pages
and one reference page. Source differences are documented in the repository's
docs/RELEASE_CHANGES.md. The research workspace and supplied ZIP were not edited.

The original three-seed results and separate post hoc five-seed extension must
remain distinct. All three five-seed classification contrast intervals include
zero. Monitoring values in the paper are point estimates, with different actual
false-alarm rates. The completed AI-assisted reviews are limited diagnostics.

This package builds the paper, not experiments. See the repository README for
permitted train/dev artifacts and reproduction. The original test stays locked.
Published code and paper: https://github.com/ang-iab/Agent-Failure-Recovery-public-release
The Code footnote links to that destination; the dataset link is unchanged.
The project's own code uses the existing MIT license (Copyright 2026 Ang Qi).
Instructor-template and other third-party notices remain unchanged. This package
contains paper sources only; external checkpoint/cache artifacts are not hosted
with it. Publication does not submit materials to the course portal.

Submission source version: csci467-final-v1.1. The original csci467-final tag is
preserved. Complete experiment/result mapping: docs/REPORTED_RESULTS.md in the
public repository. This flat package only rebuilds the paper.
