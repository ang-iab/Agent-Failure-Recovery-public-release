#!/usr/bin/env bash
# Report only: no data, model, prediction or metric generation.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root/paper"
mkdir -p ../build/paper
if [[ -n "${TECTONIC:-}" ]]; then
  "$TECTONIC" --keep-logs --keep-intermediates --outdir ../build/paper main.tex
else
  latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/paper main.tex
fi
cp ../build/paper/main.pdf final_report.pdf
