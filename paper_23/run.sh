#!/usr/bin/env bash
# Run full paper_23 (CLEANR) pipeline:
#   1. Start PostgreSQL+pgvector (Docker Compose)
#   2. Start Ollama and pull model
#   3. Encode training data into vector DB
#   4. Run RE inference with RAG + Ollama
#   5. Evaluate against gold annotations
#
# Must be run from the paper_23/ directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CLEANR_DIR="$SCRIPT_DIR/CLEANR"
SIF="$SCRIPT_DIR/environment.sif"

# Defaults
SKIP_TRAINING=0
SKIP_ENCODE=0
OLLAMA_MODEL="gemma4:31b"
TOP_K=5
GEN_TOKENS=2048
CTX=8196
BUILD_SIF=0

usage() {
  echo "Usage: $0 [--skip-training] [--skip-encode] [--model MODEL]"
  echo "          [--top-k K] [--build]"
  echo ""
  echo "  --skip-training   Skip LoRA fine-tuning (use base model with Ollama)"
  echo "  --skip-encode     Skip embedding DB population (re-use existing)"
  echo "  --model MODEL     Ollama model name (default: gemma4:27b)"
  echo "  --build           Rebuild Apptainer .sif image"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-training)  SKIP_TRAINING=1; shift ;;
    --skip-encode)    SKIP_ENCODE=1; shift ;;
    --model)          OLLAMA_MODEL="$2"; shift 2 ;;
    --top-k)          TOP_K="$2"; shift 2 ;;
    --build)          BUILD_SIF=1; shift ;;
    *) usage ;;
  esac
done

# ── Build Apptainer image ──────────────────────────────────────────────────────
if [[ $BUILD_SIF -eq 1 || ! -f "$SIF" ]]; then
  echo "[setup] Building Apptainer image from environment.def..."
  apptainer build "$SIF" "$SCRIPT_DIR/environment.def"
fi

APT="apptainer exec --nv \
  --bind $REPO_ROOT/data:$CLEANR_DIR/data \
  --bind $SCRIPT_DIR/output:/output \
  $SIF"

mkdir -p "$SCRIPT_DIR/output"

# ── Step 1: Start PostgreSQL via Docker Compose ───────────────────────────────
echo ""
echo "=== [1] Starting PostgreSQL+pgvector (Docker Compose) ==="
cd "$CLEANR_DIR"
DOCKER_CMD="docker"
if ! docker compose up -d 2>/dev/null; then
  echo "    docker failed — trying sudo docker..."
  DOCKER_CMD="sudo docker"
  sudo docker compose up -d
fi
echo "    Waiting for DB to be ready..."
for i in $(seq 1 30); do
  $DOCKER_CMD compose exec db pg_isready -U pgvector -q 2>/dev/null && break
  sleep 2
done
echo "    DB ready."
cd "$SCRIPT_DIR"

# ── Step 2: Start Ollama ──────────────────────────────────────────────────────
echo ""
echo "=== [2] Starting Ollama and pulling model ==="
if ! pgrep -x ollama > /dev/null; then
  echo "    Starting ollama serve in background..."
  nohup ollama serve > /tmp/ollama.log 2>&1 &
  sleep 5
fi

echo "    Pulling model: $OLLAMA_MODEL"
ollama pull "$OLLAMA_MODEL"
echo "    Ollama ready at http://localhost:11434"

# ── Step 3: Encode training data into pgvector ────────────────────────────────
if [[ $SKIP_ENCODE -eq 0 ]]; then
  echo ""
  echo "=== [3] Encoding training samples into vector DB ==="
  apptainer exec --nv \
    --bind "$SCRIPT_DIR:$SCRIPT_DIR" \
    "$SIF" \
    python "$SCRIPT_DIR/encode.py" \
    && echo "    Encoding complete." \
    || echo "    Warning: encode step failed — is PostgreSQL running? (sudo docker compose up -d in CLEANR/)"
fi

# ── Step 4: Run inference (RE 6.2.1 / 6.2.2) ─────────────────────────────────
echo ""
echo "=== [4] Running CLEANR inference with Ollama ($OLLAMA_MODEL) ==="

export OPENAI_API_BASE="http://localhost:11434/v1"
export OPENAI_API_KEY="ollama"
export CLEANR_MODEL="$OLLAMA_MODEL"

DATA_PATHS=(
  "$CLEANR_DIR/data/articles/articles_dev.json"
)
for DATA_PATH in "${DATA_PATHS[@]}"; do
  BASENAME=$(basename "$DATA_PATH" .json)
  OUT_FILE="cleanr_${OLLAMA_MODEL//:/_}_${BASENAME}.json"
  OUT_PATH="$SCRIPT_DIR/output/$OUT_FILE"

  if [[ -f "$OUT_PATH" ]]; then
    echo "    $BASENAME — already inferred ($OUT_FILE), skipping"
  else
    echo "    $BASENAME → $OUT_PATH"
    apptainer exec --nv \
      --bind "$SCRIPT_DIR:$SCRIPT_DIR" \
      --env "OPENAI_API_BASE=$OPENAI_API_BASE" \
      --env "OPENAI_API_KEY=$OPENAI_API_KEY" \
      --env "CLEANR_MODEL=$OLLAMA_MODEL" \
      "$SIF" \
      python "$SCRIPT_DIR/inference_ollama.py" \
        --model "$OLLAMA_MODEL" \
        --ollama-url "$OPENAI_API_BASE" \
        --data-path "$DATA_PATH" \
        --top-k "$TOP_K" \
        --gen-tokens "$GEN_TOKENS" \
        --add-rag \
        --out-path "$SCRIPT_DIR/output" \
        --out-file "$OUT_FILE" \
      || echo "    Warning: inference failed for $BASENAME — check logs"
  fi
done

# ── Step 5: Evaluate ──────────────────────────────────────────────────────────
echo ""
echo "=== [5] Evaluating predictions ==="
BASELINE_EVAL="$CLEANR_DIR/GutBrainIE_2025_Baseline"

for f in "$SCRIPT_DIR/output"/cleanr_*.json; do
  echo "    Evaluating: $f"
  apptainer exec --nv \
    --bind "$REPO_ROOT/data:$CLEANR_DIR/data" \
    "$SIF" \
    python "$BASELINE_EVAL/evaluate.py" \
      --gold "$REPO_ROOT/data/Annotations/Dev/json_format/dev.json" \
      --pred "$f" \
    2>/dev/null || echo "    (Evaluation script not found — run notebooks/notebooks2 manually)"
done

echo ""
echo "=== [6] Generating analysis ==="
apptainer exec --nv \
  --bind "$REPO_ROOT:$REPO_ROOT" \
  "$SIF" \
  python "$SCRIPT_DIR/analysis/evaluate_results.py" \
  || echo "    Warning: analysis failed (no predictions yet?)"

echo ""
echo "=== paper_23 (CLEANR) pipeline complete ==="
echo "    Predictions: $SCRIPT_DIR/output/"
echo ""
echo "To stop the database: cd $CLEANR_DIR && (docker compose down || sudo docker compose down)"
echo "To stop Ollama:       kill \$(pgrep ollama)"
