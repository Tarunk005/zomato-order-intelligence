#!/usr/bin/env bash
# Reproduce the whole project from a fresh clone, in order. Run from the repository root:
#   bash scripts/run_all.sh            (full run with the local LLM, about 1 hour on a laptop CPU)
#   ZOMATO_LLM=stub bash scripts/run_all.sh   (deterministic stub for the LLM steps, a few minutes)
# Docker is optional and run separately: bash scripts/partE_docker_check.sh
set -euo pipefail
export PYTHONPATH=.
PY=${PYTHON:-python}

step() { echo; echo "=== $1"; }

step "data";      "$PY" data/generate_data.py
step "Part A";    "$PY" scripts/partA_clean_and_audit.py
step "Part B1";   "$PY" scripts/partB_eta.py
step "Part B2";   "$PY" scripts/partB_cancel.py
step "Part B3";   "$PY" scripts/partB_neural.py
step "Part C";    "$PY" scripts/partC_customer_intelligence.py
step "Part D index";   "$PY" scripts/partD_build_index.py
step "Part D triage";  "$PY" scripts/partD_triage.py
step "Part D assistant (includes the human-vs-judge check)"; "$PY" scripts/partD_support_assistant.py
step "guardrail tests"; "$PY" tests/guardrail_checks.py
step "Part E verification log (API checks, gates, load test, drift, fairness)"; "$PY" scripts/partE_verification_log.py
echo; echo "ALL STEPS FINISHED"
