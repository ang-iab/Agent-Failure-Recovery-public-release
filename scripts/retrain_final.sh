#!/usr/bin/env bash
# Explicit expensive retraining. Never called by installation/tests/paper builds.
set -euo pipefail
cd "$(dirname "$0")/.."
AFR_PYTHON="${AFR_PYTHON:-python}"
[[ ! -e results/final_consistency/selection_manifest.json ]] || { echo 'Existing selections: use a fresh release directory.'; exit 2; }
"$AFR_PYTHON" -m agent_error.release init
"$AFR_PYTHON" -m agent_error.final_consistency.features
"$AFR_PYTHON" -m agent_error.final_consistency.banks --sanity
"$AFR_PYTHON" -m agent_error.final_consistency.prepare
"$AFR_PYTHON" scripts/run_final_banks.py
"$AFR_PYTHON" -m agent_error.final_consistency.evaluate select
"$AFR_PYTHON" -m agent_error.final_consistency.evaluate calibrate
"$AFR_PYTHON" -m agent_error.final_consistency.evaluate outer
"$AFR_PYTHON" -m agent_error.final_consistency.analysis
