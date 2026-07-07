#!/usr/bin/env bash
# Run full ICUE (paper_27) pipeline using the original bioasq2025 implementation.
#
# Steps:
#   1. Convert GutBrainIE JSON → pipe-delimited CSV
#   2. NER preprocessing: CSV → BIO2 TXT → JSONL
#   3. RE  preprocessing: CSV → balanced train CSV + dev CSVs
#   4. Train NER (BiomedBERT-base, BiomedBERT-large, BioLinkBERT-large)
#   5. Predict NER on dev for each model
#   6. Postprocess NER → character-offset JSON → submission format
#   7. MINK ensemble (default K=2)
#   8. Train RE (BioLinkBERT-large)
#   9. Predict RE on dev (all-negatives)
#  10. Combine NER+RE → output/predictions.json, evaluate
#  11. Analysis (figures/tables)
#
# Must be run from paper_27/:  bash run.sh [options]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ICUE_ROOT="$SCRIPT_DIR/bioasq2025"
SRC="$SCRIPT_DIR/src"
SIF="$SCRIPT_DIR/environment.sif"
OUTPUT_DIR="$SCRIPT_DIR/output"
DATA_ICUE="$ICUE_ROOT/data"

# ── Defaults ────────────────────────────────────────────────────────────────
SKIP_PREPROCESS=0
SKIP_NER=0
SKIP_RE=0
BUILD_SIF=0
MINK_K=2
NER_EPOCHS=15
RE_EPOCHS=3

NER_MODELS=(
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    "microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract"
    "michiyasunaga/BioLinkBERT-large"
)

usage() {
  echo "Usage: $0 [--skip-preprocess] [--skip-ner] [--skip-re]"
  echo "          [--mink-k K] [--ner-epochs N] [--re-epochs N] [--build]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-preprocess) SKIP_PREPROCESS=1; shift ;;
    --skip-ner)        SKIP_NER=1;        shift ;;
    --skip-re)         SKIP_RE=1;         shift ;;
    --mink-k)          MINK_K="$2";       shift 2 ;;
    --ner-epochs)      NER_EPOCHS="$2";   shift 2 ;;
    --re-epochs)       RE_EPOCHS="$2";    shift 2 ;;
    --build)           BUILD_SIF=1;       shift ;;
    *) usage ;;
  esac
done

# ── SIF setup ───────────────────────────────────────────────────────────────
if [[ $BUILD_SIF -eq 1 ]]; then
  echo "[setup] Building Apptainer image from environment.def..."
  apptainer build "$SIF" "$SCRIPT_DIR/environment.def"
fi

if [[ ! -f "$SIF" ]]; then
  echo "ERROR: $SIF not found — run: bash run.sh --build"
  exit 1
fi

HF_CACHE="$HOME/.cache/huggingface"
mkdir -p "$HF_CACHE"

APT="apptainer exec --nv \
  --bind $REPO_ROOT:$REPO_ROOT \
  --bind $HF_CACHE:$HF_CACHE \
  --env HF_HOME=$HF_CACHE \
  $SIF"

mkdir -p "$OUTPUT_DIR"

# Run python from inside bioasq2025/ directory
icue_py() {
  $APT bash -c "cd '$ICUE_ROOT' && python $*"
}

# ── Steps 1-3: Data preparation ─────────────────────────────────────────────
if [[ $SKIP_PREPROCESS -eq 0 ]]; then
  echo ""
  echo "=== Step 1: Convert JSON → CSV ==="
  $APT python "$SRC/convert_data.py" --output-dir "$DATA_ICUE"

  echo ""
  echo "=== Step 2: NER preprocessing (BIO2 TXT + JSONL) ==="
  icue_py "$SRC/run_ner_preprocessing.py"

  echo ""
  echo "=== Step 3: RE preprocessing (balanced + all-neg CSVs) ==="
  icue_py "$SRC/run_re_preprocessing.py"
fi

# ── Steps 4-7: NER ───────────────────────────────────────────────────────────
if [[ $SKIP_NER -eq 0 ]]; then
  NER_PRED_FILES=()

  for MODEL in "${NER_MODELS[@]}"; do
    SHORT="${MODEL##*/}"
    TRAIN_OUT="output/ner/train/$SHORT"
    PRED_OUT="output/ner/predict/$SHORT"
    TRANSFORMED="$ICUE_ROOT/$PRED_OUT/transformed_predictions.json"

    echo ""
    echo "=== NER train: $MODEL ==="
    icue_py src/ner/train/main.py \
      "+exp=ner/train" \
      "model.model_name_or_path=$MODEL" \
      "training.output_dir=$TRAIN_OUT" \
      "training.num_train_epochs=$NER_EPOCHS" \
      "training.save_total_limit=1"

    echo ""
    echo "=== NER predict (dev): $SHORT ==="
    icue_py src/ner/train/main.py \
      "+exp=ner/predict" \
      "model.model_name_or_path=$ICUE_ROOT/$TRAIN_OUT" \
      "training.output_dir=$PRED_OUT"

    echo ""
    echo "=== NER postprocess: $SHORT ==="
    $APT python "$SRC/postprocess_ner.py" \
      --pred-dir    "$ICUE_ROOT/$PRED_OUT" \
      --article-csv "$DATA_ICUE/raw/gutbrainie2025/Articles/csv_format/articles_dev.csv" \
      --annot-csv   "$DATA_ICUE/raw/gutbrainie2025/Annotations/Dev/csv_format/dev_entities.csv" \
      --output      "$TRANSFORMED"

    NER_PRED_FILES+=("$TRANSFORMED")
  done

  echo ""
  echo "=== NER MINK ensemble (K=$MINK_K) ==="
  $APT python "$SRC/mink_ensemble.py" \
    --inputs "${NER_PRED_FILES[@]}" \
    --k "$MINK_K" \
    --output "$OUTPUT_DIR/ner_mink_k${MINK_K}.json"
fi

# ── Steps 8-9: RE ────────────────────────────────────────────────────────────
if [[ $SKIP_RE -eq 0 ]]; then
  RE_MODEL="michiyasunaga/BioLinkBERT-large"
  RE_SHORT="${RE_MODEL##*/}"
  RE_TRAIN_OUT="output/re/train/$RE_SHORT"
  RE_PRED_OUT="output/re/predict/$RE_SHORT"

  echo ""
  echo "=== RE train: $RE_MODEL ==="
  icue_py src/re/train/main.py \
    "+exp=re/train" \
    "model.model_name_or_path=$RE_MODEL" \
    "data.train_file=data/preprocessed/re/seq_cls_train_balanced_v0.csv" \
    "data.validation_file=data/preprocessed/re/seq_cls_dev_balanced.csv" \
    "training.output_dir=$RE_TRAIN_OUT" \
    "training.num_train_epochs=$RE_EPOCHS" \
    "training.save_total_limit=1"

  echo ""
  echo "=== RE predict (dev all-neg): $RE_SHORT ==="
  icue_py src/re/train/test.py \
    "+exp=re/test" \
    "model.model_name_or_path=$ICUE_ROOT/$RE_TRAIN_OUT" \
    "data.test_file=data/preprocessed/re/seq_cls_dev_all_negs.csv" \
    "data.train_file=data/preprocessed/re/seq_cls_train_balanced_v0.csv" \
    "training.output_dir=$RE_PRED_OUT"
fi

# ── Step 10: Combine + evaluate ──────────────────────────────────────────────
echo ""
echo "=== Step 10: Combine predictions + evaluate ==="

NER_FILE="$OUTPUT_DIR/ner_mink_k${MINK_K}.json"
RE_TERNARY="$ICUE_ROOT/output/re/predict/BioLinkBERT-large/predict_results_ternary_tag.json"

if [[ -f "$NER_FILE" && -f "$RE_TERNARY" ]]; then
  $APT python "$SRC/combine_to_output.py" \
    --ner    "$NER_FILE" \
    --re     "$RE_TERNARY" \
    --output "$OUTPUT_DIR/predictions.json"
else
  echo "  Warning: predictions not found, skipping combine"
  [[ -f "$NER_FILE" ]]   || echo "    missing: $NER_FILE"
  [[ -f "$RE_TERNARY" ]] || echo "    missing: $RE_TERNARY"
fi

# ── Step 11: Analysis ────────────────────────────────────────────────────────
echo ""
echo "=== Step 11: Analysis ==="
$APT bash -c "cd '$SCRIPT_DIR' && python analysis/evaluate_results.py" \
  || echo "    Warning: analysis failed — run after predictions are available"

echo ""
echo "=== paper_27 (ICUE original pipeline) complete ==="
echo "    NER ensemble:  $OUTPUT_DIR/ner_mink_k${MINK_K}.json"
echo "    RE ternary:    $ICUE_ROOT/output/re/predict/BioLinkBERT-large/predict_results_ternary_tag.json"
echo "    Combined:      $OUTPUT_DIR/predictions.json"
echo "    Figures:       $SCRIPT_DIR/analysis/figures/"
