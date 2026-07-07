#!/usr/bin/env bash
# Smoke-test paper_23 (CLEANR) components.
# Run from the paper_23/ directory: bash test_components.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANR_DIR="$SCRIPT_DIR/CLEANR"
SIF="$SCRIPT_DIR/environment.sif"

if [[ ! -f "$SIF" ]]; then
  echo "ERROR: environment.sif not found. Run: apptainer build environment.sif environment.def"
  exit 1
fi

APT="apptainer exec --nv --bind $SCRIPT_DIR:$SCRIPT_DIR $SIF"

echo "=== Test 1: CLEANR Python imports ==="
$APT python3 - <<PYEOF
import sys
sys.path.insert(0, '$CLEANR_DIR')
from constrerl.annotator import Annotator, load_train, load_test
from constrerl.erl_schema import convert_to_output
print("✓ CLEANR annotator and schema imports OK")
PYEOF

echo ""
echo "=== Test 2: sentence-transformers import ==="
$APT python3 - <<'PYEOF'
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(["test sentence"])
assert emb.shape == (1, 384), f"Unexpected embedding shape: {emb.shape}"
print(f"✓ sentence-transformers: embedding shape={list(emb.shape)}")
PYEOF

echo ""
echo "=== Test 3: PostgreSQL connection (requires: sudo docker compose up -d in CLEANR/) ==="
$APT python3 - <<'PYEOF'
import os
try:
    import psycopg
    conn = psycopg.connect(
        host="localhost", port=5450,
        dbname="pgvector", user="pgvector", password="pgvector",
        connect_timeout=3
    )
    conn.close()
    print("✓ PostgreSQL+pgvector connection OK (port 5450)")
except Exception as e:
    print(f"⚠  PostgreSQL not reachable: {e}")
    print("   Start with: cd CLEANR && docker compose up -d")
PYEOF

echo ""
echo "=== Test 4: Ollama API (requires ollama serve) ==="
$APT python3 - <<'PYEOF'
import urllib.request, json
try:
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
        data = json.load(r)
        models = [m['name'] for m in data.get('models', [])]
        print(f"✓ Ollama API reachable. Models: {models}")
except Exception as e:
    print(f"⚠  Ollama not reachable: {e}")
    print("   Start with: ollama serve &")
    print("   Pull model:  ollama pull gemma4:27b")
PYEOF

echo ""
echo "=== Test 5: CLEANR data files present ==="
$APT python3 - <<PYEOF
from pathlib import Path
cleanr = Path('$CLEANR_DIR')
required = [
    cleanr / 'data/articles/articles_dev.json',
    cleanr / 'data/annotations/dev/dev.json',
    cleanr / 'data/articles/articles_train_gold.json',
    cleanr / 'encode_datasets.ipynb',
    cleanr / 'inference_ollama.py' if False else cleanr / 'constrerl/annotator.py',
]
for p in required:
    exists = "✓" if p.exists() else "✗ MISSING"
    print(f"  {exists}  {p.relative_to(cleanr.parent)}")
PYEOF

echo ""
echo "=== Component tests done ==="
echo "    For full pipeline: bash run.sh --model gemma4:27b"
