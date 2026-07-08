"""Evaluation script: compute P/R/F1 macro/micro for NER and RE predictions.

Matching rules follow GutBrainIE official evaluation:
- NER (6.1): exact match on (start_idx, end_idx, location, label)
- RE 6.2.2:  exact match on (head_label, predicate, tail_label) per document
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "Annotations" / "Dev" / "json_format" / "dev.json"
OUTPUT_DIR = REPO_ROOT / "paper_33" / "output"

ENTITY_LABELS = [
    "anatomical location", "animal", "bacteria", "biomedical technique", "chemical",
    "DDF", "dietary supplement", "drug", "food", "gene", "human", "microbiome",
    "statistical technique",
]
RELATION_LABELS = [
    "administered", "affect", "change abundance", "change effect", "change expression",
    "compared to", "impact", "influence", "interact", "is a", "is linked to",
    "located in", "part of", "produced by", "strike", "target", "used by",
]


def load_gold(path=DATA_ROOT) -> dict:
    with open(path) as f:
        return json.load(f)


def load_preds(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def evaluate_ner(gold_docs: dict, pred_docs: dict) -> dict:
    tp_total = fp_total = fn_total = 0
    per_label: dict[str, dict] = {l: {"tp": 0, "fp": 0, "fn": 0} for l in ENTITY_LABELS}

    for doc_id, gold in gold_docs.items():
        gold_ents = {
            (e["start_idx"], e["end_idx"], e["location"], e["label"])
            for e in gold.get("entities", [])
        }
        pred_doc = pred_docs.get(doc_id, {})
        pred_ents = {
            (e["start_idx"], e["end_idx"], e["location"], e["label"])
            for e in pred_doc.get("entities", [])
        }
        tp = gold_ents & pred_ents
        fp = pred_ents - gold_ents
        fn = gold_ents - pred_ents

        tp_total += len(tp)
        fp_total += len(fp)
        fn_total += len(fn)

        for e in tp:
            per_label[e[3]]["tp"] += 1
        for e in fp:
            if e[3] in per_label:
                per_label[e[3]]["fp"] += 1
        for e in fn:
            per_label[e[3]]["fn"] += 1

    micro_p, micro_r, micro_f = prf(tp_total, fp_total, fn_total)

    per_label_f1 = []
    for label in ENTITY_LABELS:
        c = per_label[label]
        lp, lr, lf = prf(c["tp"], c["fp"], c["fn"])
        per_label_f1.append(lf)

    macro_f = sum(per_label_f1) / len(per_label_f1)

    return {
        "micro": {"P": micro_p, "R": micro_r, "F1": micro_f},
        "macro": {"F1": macro_f},
        "per_label": {
            l: prf(per_label[l]["tp"], per_label[l]["fp"], per_label[l]["fn"])
            for l in ENTITY_LABELS
        },
    }


def evaluate_re_622(gold_docs: dict, pred_docs: dict) -> dict:
    tp_total = fp_total = fn_total = 0

    for doc_id, gold in gold_docs.items():
        gold_triples = {
            (t["subject_label"], t["predicate"], t["object_label"])
            for t in gold.get("ternary_tag_based_relations", [])
        }
        pred_doc = pred_docs.get(doc_id, {})
        pred_triples = {
            (t["subject_label"], t["predicate"], t["object_label"])
            for t in pred_doc.get("ternary_tag_based_relations", [])
        }
        tp = gold_triples & pred_triples
        fp = pred_triples - gold_triples
        fn = gold_triples - pred_triples

        tp_total += len(tp)
        fp_total += len(fp)
        fn_total += len(fn)

    micro_p, micro_r, micro_f = prf(tp_total, fp_total, fn_total)
    return {"micro": {"P": micro_p, "R": micro_r, "F1": micro_f}}


def print_results(name: str, results: dict) -> None:
    print(f"\n=== {name} ===")
    m = results["micro"]
    print(f"  Micro  P={m['P']:.4f}  R={m['R']:.4f}  F1={m['F1']:.4f}")
    if "macro" in results:
        print(f"  Macro  F1={results['macro']['F1']:.4f}")
    if "per_label" in results:
        print("  Per-label F1:")
        for label, (p, r, f) in results["per_label"].items():
            print(f"    {label:<30s}  F1={f:.4f}")


def run_evaluation(pred_path: str) -> None:
    gold = load_gold()
    preds = load_preds(pred_path)

    # Check what's in preds
    sample = next(iter(preds.values()), {})

    if "entities" in sample:
        ner_res = evaluate_ner(gold, preds)
        print_results(f"NER (6.1) — {pred_path}", ner_res)

    if "ternary_tag_based_relations" in sample:
        re_res = evaluate_re_622(gold, preds)
        print_results(f"RE 6.2.2 — {pred_path}", re_res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GutBrainIE predictions")
    parser.add_argument("pred_path", help="Path to prediction JSON file")
    parser.add_argument("--gold", default=str(DATA_ROOT), help="Path to gold JSON")
    args = parser.parse_args()
    run_evaluation(args.pred_path)
