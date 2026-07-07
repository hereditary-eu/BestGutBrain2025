#!/usr/bin/env bash
# Run paper_23 analysis on existing predictions in output/.
# Must be run from the paper_23/ directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIF="$SCRIPT_DIR/environment.sif"

echo "=== paper_23 analysis ==="
apptainer exec --nv \
  --bind "$REPO_ROOT:$REPO_ROOT" \
  "$SIF" \
  python "$SCRIPT_DIR/analysis/evaluate_results.py"
