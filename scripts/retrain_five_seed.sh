#!/usr/bin/env bash
# Reproduce the fixed post hoc extension only after the three-seed prerequisites.
set -euo pipefail
cd "$(dirname "$0")/.."
AFR_PYTHON="${AFR_PYTHON:-python}"
[[ ! -e results/five_seed_robustness ]] || { echo 'Existing extension: use a fresh release directory.'; exit 2; }
mkdir -p results/five_seed_robustness
"$AFR_PYTHON" -m agent_error.five_seed_robustness.runner preflight
"$AFR_PYTHON" -m agent_error.five_seed_robustness.runner train
"$AFR_PYTHON" -m agent_error.five_seed_robustness.runner select
"$AFR_PYTHON" -m agent_error.five_seed_robustness.runner calibrate
"$AFR_PYTHON" -m agent_error.five_seed_robustness.runner evaluate
"$AFR_PYTHON" -m agent_error.five_seed_robustness.analysis
"$AFR_PYTHON" scripts/summarize_five_seed_robustness.py
