#!/usr/bin/env bash
# Run analysis for paper_27 (ICUE) via Apptainer.
# Must be run from paper_27/ directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIF="$SCRIPT_DIR/environment.sif"

if [[ ! -f "$SIF" ]]; then
  echo "Error: $SIF not found. Run: apptainer build $SIF $SCRIPT_DIR/environment.def"
  exit 1
fi

apptainer exec --nv \
  --bind "$REPO_ROOT:$REPO_ROOT" \
  "$SIF" \
  python "$SCRIPT_DIR/analysis/evaluate_results.py"
