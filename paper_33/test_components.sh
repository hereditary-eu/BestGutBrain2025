#!/usr/bin/env bash
# Smoke-test paper_33 components inside Apptainer.
# Run from the paper_33/ directory: bash test_components.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIF="$SCRIPT_DIR/environment.sif"

if [[ ! -f "$SIF" ]]; then
  echo "ERROR: environment.sif not found. Run: apptainer build environment.sif environment.def"
  exit 1
fi

mkdir -p "$SCRIPT_DIR/models"
APT="apptainer exec --nv --bind $REPO_ROOT:$REPO_ROOT --bind $SCRIPT_DIR/models:/models $SIF"

echo "=== Test 1: data_utils — load and parse GutBrainIE JSON ==="
$APT python3 - <<'PYEOF'
import sys
sys.path.insert(0, 'src')
from data_utils import load_split, build_ner_dataset, build_re_dataset, bio_to_entities

dev = load_split('dev')
assert len(dev) == 40, f"Expected 40 dev docs, got {len(dev)}"

seqs = build_ner_dataset(dev)
assert len(seqs) == 80, f"Expected 80 sequences (40 docs × 2 locations), got {len(seqs)}"

re_samples = build_re_dataset(dev, norel_ratio=1.0)
pos = sum(1 for s in re_samples if s['label'] == 1)
neg = sum(1 for s in re_samples if s['label'] == 0)
assert pos > 0 and neg > 0, "Expected both positive and negative RE samples"

# Test bio_to_entities
tokens  = ["The", "bacteria", "E.", "coli", "was", "found"]
positions = [0, 4, 12, 15, 20, 24]
labels  = ["O", "B-bacteria", "B-bacteria", "I-bacteria", "O", "O"]
ents = bio_to_entities(tokens, positions, labels, "abstract")
assert len(ents) == 2, f"Expected 2 entities, got {ents}"

print(f"✓ dev docs: {len(dev)}, ner seqs: {len(seqs)}, re samples: {len(re_samples)} ({pos}+/{neg}-)")
PYEOF

echo ""
echo "=== Test 2: evaluate.py — self-evaluation gives perfect score ==="
$APT python3 - <<'PYEOF'
import sys
sys.path.insert(0, 'src')
from evaluate import load_gold, evaluate_ner, evaluate_re_622

gold = load_gold()
ner = evaluate_ner(gold, gold)
assert abs(ner['micro']['F1'] - 1.0) < 1e-9, f"NER self-eval F1 != 1.0: {ner}"

re = evaluate_re_622(gold, gold)
assert abs(re['micro']['F1'] - 1.0) < 1e-9, f"RE self-eval F1 != 1.0: {re}"

print(f"✓ NER self-eval F1={ner['micro']['F1']:.4f}, RE self-eval F1={re['micro']['F1']:.4f}")
PYEOF

echo ""
echo "=== Test 3: crf_ner — feature extraction on 1 sequence ==="
$APT python3 - <<'PYEOF'
import sys
sys.path.insert(0, 'src')
import nltk
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('punkt_tab', quiet=True)

from data_utils import load_split, build_ner_dataset
from crf_ner import seq_to_features

dev = load_split('dev')
seqs = build_ner_dataset(dev)
feats = seq_to_features(seqs[0])
expected_keys = {'bias', 'word.lower()', 'word[-3:]', 'word[-2:]', 'postag', 'word.isdigit()'}
assert expected_keys <= set(feats[0].keys()), f"Missing features: {expected_keys - set(feats[0].keys())}"
print(f"✓ feature dict has {len(feats[0])} keys for token 0: {seqs[0]['tokens'][0]!r}")
PYEOF

echo ""
echo "=== Test 4: sklearn-crfsuite import and mini-train ==="
$APT python3 - <<'PYEOF'
import sys
sys.path.insert(0, 'src')
import nltk
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

from data_utils import load_split, build_ner_dataset
from crf_ner import seq_to_features, train_crf, predict_crf

dev = load_split('dev')
seqs = build_ner_dataset(dev)[:10]   # tiny subset for smoke test
crf = train_crf(seqs, c1=0.1, c2=0.1)
preds = predict_crf(crf, seqs[:2])
assert len(preds) == 2
print(f"✓ CRF trained and predicted on 2 sequences: {preds[0][:5]}")
PYEOF

echo ""
echo "=== Test 5: transformers import ==="
$APT python3 - <<'PYEOF'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("dmis-lab/biosyn-sapbert-bc2gn", use_fast=True)
enc = tok("test sentence", return_tensors="pt")
print(f"✓ biosyn-sapbert tokenizer: vocab={tok.vocab_size}, input_ids shape={list(enc.input_ids.shape)}")
PYEOF

echo ""
echo "=== All tests passed ==="
