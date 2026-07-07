"""CRF NER model (sklearn-crfsuite) replicating paper_33 Section 3.3.

Feature set and hyperparameters from Table 1 of the paper.
"""
import argparse
import json
import pickle
from pathlib import Path

import nltk
import sklearn_crfsuite
from sklearn_crfsuite import metrics

from data_utils import (
    bio_to_entities,
    build_ner_dataset,
    load_split,
    load_train,
    predictions_to_output_json,
    save_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "paper_33" / "output"


def word_features(sent: list[tuple], i: int) -> dict:
    """12-feature set described in paper Section 3.3."""
    word, postag = sent[i]
    features = {
        "bias": 1.0,
        "word.lower()": word.lower(),
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.hasCapital()": any(c.isupper() for c in word),
        "word.isdigit()": word.isdigit(),
        "word.isGene()": _is_gene_like(word),
        "postag": postag,
        "postag[:2]": postag[:2],
        "word.length()": len(word),
        "word.pos()": i,
    }
    if i > 0:
        w1, p1 = sent[i - 1]
        features.update({
            "-1:word.lower()": w1.lower(),
            "-1:word.isupper()": w1.isupper(),
            "-1:word.istitle()": w1.istitle(),
            "-1:postag": p1,
            "-1:postag[:2]": p1[:2],
        })
    else:
        features["BOS"] = True

    if i < len(sent) - 1:
        w1, p1 = sent[i + 1]
        features.update({
            "+1:word.lower()": w1.lower(),
            "+1:word.isupper()": w1.isupper(),
            "+1:word.istitle()": w1.istitle(),
            "+1:postag": p1,
            "+1:postag[:2]": p1[:2],
        })
    else:
        features["EOS"] = True

    return features


def _is_gene_like(word: str) -> bool:
    """Heuristic: gene names often contain digits or specific patterns."""
    return bool(any(c.isdigit() for c in word) and any(c.isalpha() for c in word))


def seq_to_features(seq: dict) -> list[dict]:
    tokens = seq["tokens"]
    tagged = nltk.pos_tag(tokens)
    return [word_features(tagged, i) for i in range(len(tokens))]


def train_crf(
    train_seqs: list[dict],
    c1: float = 1e-6,
    c2: float = 1e-6,
    all_possible_transitions: bool = True,
    min_freq: int = 0,
) -> sklearn_crfsuite.CRF:
    X = [seq_to_features(s) for s in train_seqs]
    y = [s["labels"] for s in train_seqs]

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=200,
        all_possible_transitions=all_possible_transitions,
        min_freq=min_freq,
    )
    crf.fit(X, y)
    return crf


def predict_crf(crf: sklearn_crfsuite.CRF, seqs: list[dict]) -> list[list[str]]:
    X = [seq_to_features(s) for s in seqs]
    return crf.predict(X)


def run_pipeline(args) -> None:
    print("[CRF] Loading training data...")
    tiers = ("platinum", "gold", "silver", "bronze") if not args.no_dev_bronze else ("platinum", "gold", "silver")
    train_docs = load_train(tiers)
    train_seqs = build_ner_dataset(train_docs)
    print(f"  {len(train_docs)} docs, {len(train_seqs)} sequences")

    c1, c2 = float(args.c1), float(args.c2)
    print(f"[CRF] Training (c1={args.c1}, c2={args.c2})...")
    crf = train_crf(train_seqs, c1=c1, c2=c2)

    model_path = OUTPUT_DIR / f"crf_c1{args.c1}_c2{args.c2}.pkl"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(crf, f)
    print(f"  Saved model → {model_path}")

    print("[CRF] Evaluating on dev set...")
    dev_docs = load_split("dev")
    dev_seqs = build_ner_dataset(dev_docs)
    preds = predict_crf(crf, dev_seqs)

    # Report token-level F1
    y_true = [s["labels"] for s in dev_seqs]
    labels = list(crf.classes_)
    labels = [l for l in labels if l != "O"]
    print(metrics.flat_classification_report(y_true, preds, labels=labels, digits=3))

    # Convert to entity-level predictions grouped by doc
    ner_preds: dict[str, list] = {}
    for seq, pred_labels in zip(dev_seqs, preds):
        doc_id = seq["doc_id"]
        ents = bio_to_entities(seq["tokens"], seq["positions"], pred_labels, seq["location"])
        ner_preds.setdefault(doc_id, []).extend(ents)

    out = predictions_to_output_json(ner_preds, {})
    out_path = OUTPUT_DIR / f"crf_ner_dev_c1{args.c1}_c2{args.c2}.json"
    save_predictions(out, out_path)
    print(f"  Predictions → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate CRF NER model")
    parser.add_argument("--c1", type=str, default="1e-6")
    parser.add_argument("--c2", type=str, default="1e-6")
    parser.add_argument("--no-dev-bronze", action="store_true", help="Exclude dev and bronze from training")
    args = parser.parse_args()
    run_pipeline(args)
