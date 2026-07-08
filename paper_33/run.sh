#!/usr/bin/env bash
# Run full paper_33 pipeline: CRF NER + BERT NER + BiomedBERT RE + evaluation.
# The src/ wrappers drive the ORIGINAL ataupd2425-pam implementation
# (git submodule paper_33/ataupd2425-pam) against this repo's data/.
# Must be run from the paper_33/ directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIF="$SCRIPT_DIR/environment.sif"
SRC="$SCRIPT_DIR/src"

# Flags
SKIP_CRF=0
SKIP_BERT_NER=0
SKIP_RE=0
# Final replication parameters (see additional_material/comparison.tex):
#   CRF: c1=c2=1e-06 and 0.1 (two operating points)
#   BERT NER: biosyn-sapbert-bc2gn, 20 epochs, WeightedTokenTrainer
#   RE: BiomedBERT-base, 18-way, negative ratio 10:1, 5 epochs
NOREL_RATIO=10
BERT_MODEL="dmis-lab/biosyn-sapbert-bc2gn"
EPOCHS_NER=20
EPOCHS_RE=5
BUILD_SIF=0

usage() {
  echo "Usage: $0 [--skip-crf] [--skip-bert-ner] [--skip-re] [--norel-ratio N]"
  echo "          [--bert-model MODEL] [--epochs-ner N] [--epochs-re N] [--build]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-crf)       SKIP_CRF=1; shift ;;
    --skip-bert-ner)  SKIP_BERT_NER=1; shift ;;
    --skip-re)        SKIP_RE=1; shift ;;
    --norel-ratio)    NOREL_RATIO="$2"; shift 2 ;;
    --bert-model)     BERT_MODEL="$2"; shift 2 ;;
    --epochs-ner)     EPOCHS_NER="$2"; shift 2 ;;
    --epochs-re)      EPOCHS_RE="$2"; shift 2 ;;
    --build)          BUILD_SIF=1; shift ;;
    *) usage ;;
  esac
done

# Build Apptainer image if requested or missing
if [[ $BUILD_SIF -eq 1 || ! -f "$SIF" ]]; then
  echo "[setup] Building Apptainer image from environment.def..."
  apptainer build "$SIF" "$SCRIPT_DIR/environment.def"
fi

APT="apptainer exec --nv \
  --bind $REPO_ROOT:$REPO_ROOT \
  --bind $SCRIPT_DIR/models:/models \
  $SIF"
RUN_PY="$APT python"

mkdir -p "$SCRIPT_DIR/output" "$SCRIPT_DIR/models"

# Step 1: CRF NER
if [[ $SKIP_CRF -eq 0 ]]; then
  echo ""
  for PAIR in "1e-06 1e-06" "0.1 0.1"; do
    C1="${PAIR%% *}"; C2="${PAIR##* }"
    MODEL_FILE="$SCRIPT_DIR/output/crf_c1${C1}_c2${C2}.pkl"
    PRED_FILE="$SCRIPT_DIR/output/crf_ner_dev_c1${C1}_c2${C2}.json"
    if [[ -f "$MODEL_FILE" && -f "$PRED_FILE" ]]; then
      echo "=== [1/3] CRF NER (c1=$C1, c2=$C2) — already trained, skipping ==="
    else
      echo "=== [1/3] CRF NER (c1=$C1, c2=$C2) ==="
      $RUN_PY "$SRC/crf_ner.py" --c1 "$C1" --c2 "$C2"
    fi
    $RUN_PY "$SRC/evaluate.py" "$PRED_FILE"
  done
fi

# Step 2: BERT NER
if [[ $SKIP_BERT_NER -eq 0 ]]; then
  echo ""
  SAFE_MODEL="${BERT_MODEL//\//_}"
  MODEL_DIR="$SCRIPT_DIR/models/ner_${SAFE_MODEL}"
  PRED_FILE="$SCRIPT_DIR/output/bert_ner_${SAFE_MODEL}_dev.json"
  if [[ -d "$MODEL_DIR" && -f "$PRED_FILE" ]]; then
    echo "=== [2/3] BERT NER ($BERT_MODEL) — already trained, skipping ==="
  else
    echo "=== [2/3] BERT NER (model=$BERT_MODEL, epochs=$EPOCHS_NER) ==="
    $RUN_PY "$SRC/bert_ner.py" \
      --model "$BERT_MODEL" \
      --epochs "$EPOCHS_NER"
  fi
  $RUN_PY "$SRC/evaluate.py" "$PRED_FILE"
fi

# Step 3: BiomedBERT RE
if [[ $SKIP_RE -eq 0 ]]; then
  echo ""
  PRED_FILE="$SCRIPT_DIR/output/biomedbert_re_nr${NOREL_RATIO}_dev.json"
  MODEL_DIR="$SCRIPT_DIR/models/re_biomedbert_nr${NOREL_RATIO}"
  if [[ -d "$MODEL_DIR" && -f "$PRED_FILE" ]]; then
    echo "=== [3/3] BiomedBERT RE (norel_ratio=$NOREL_RATIO) — already trained, skipping ==="
  else
    echo "=== [3/3] BiomedBERT RE (norel_ratio=$NOREL_RATIO, epochs=$EPOCHS_RE) ==="
    $RUN_PY "$SRC/re_bert.py" \
      --norel-ratio "$NOREL_RATIO" \
      --epochs "$EPOCHS_RE"
  fi
  $RUN_PY "$SRC/evaluate.py" "$PRED_FILE"
fi

echo ""
echo "=== [4] Generating analysis ==="
$RUN_PY "$SCRIPT_DIR/analysis/evaluate_results.py"

echo ""
echo "=== paper_33 pipeline complete ==="
echo "    Predictions: $SCRIPT_DIR/output/"
echo "    Models:      $SCRIPT_DIR/models/"
echo "    Figures:     $SCRIPT_DIR/analysis/figures/"
echo "    Tables:      $SCRIPT_DIR/analysis/tables/"
