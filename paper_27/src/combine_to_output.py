#!/usr/bin/env python3
"""
Combine MINK NER ensemble predictions with RE ternary-tag predictions
into a single JSON file matching the GutBrainIE submission format, then
evaluate against gold annotations on the dev set.

Usage (from any directory):
  python paper_27/src/combine_to_output.py \
      --ner paper_27/output/ner_mink_k2.json \
      --re  paper_27/bioasq2025/output/re/predict/BioLinkBERT-large/predict_results_ternary_tag.json \
      --output paper_27/output/predictions.json
"""
import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_JSON  = REPO_ROOT / "data" / "Annotations" / "Dev" / "json_format" / "dev.json"


def load(path):
    with open(path) as f:
        return json.load(f)


def evaluate_ner(pred, gold):
    tp = fp = fn = 0
    for pmid, gdoc in gold.items():
        gold_ents = set(
            (e["start_idx"], e["end_idx"], e["location"], e["label"])
            for e in gdoc.get("entities", [])
        )
        pred_ents = set(
            (e["start_idx"], e["end_idx"], e["location"], e["label"])
            for e in pred.get(pmid, {}).get("entities", [])
        )
        tp += len(gold_ents & pred_ents)
        fp += len(pred_ents - gold_ents)
        fn += len(gold_ents - pred_ents)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": p, "R": r, "F1": f1, "TP": tp, "FP": fp, "FN": fn}


def evaluate_re_622(pred, gold):
    """Ternary tag-based RE: (pmid, subj_label, predicate, obj_label) tuples."""
    tp = fp = fn = 0
    for pmid, gdoc in gold.items():
        gold_triples = set(
            (t["subject_label"], t["predicate"], t["object_label"])
            for t in gdoc.get("ternary_tag_based_relations", [])
        )
        pred_triples = set(
            (t["subject_label"], t["predicate"], t["object_label"])
            for t in pred.get(pmid, {}).get("ternary_tag_based_relations", [])
        )
        tp += len(gold_triples & pred_triples)
        fp += len(pred_triples - gold_triples)
        fn += len(gold_triples - pred_triples)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": p, "R": r, "F1": f1, "TP": tp, "FP": fp, "FN": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ner",    required=True, help="MINK NER JSON")
    ap.add_argument("--re",     required=True, help="RE ternary-tag JSON from test.py")
    ap.add_argument("--output", required=True, help="Combined output JSON")
    args = ap.parse_args()

    ner_pred = load(args.ner)
    re_pred  = load(args.re)
    gold     = load(DEV_JSON)

    # Build combined prediction in GutBrainIE format
    combined = {}
    all_pmids = set(gold.keys()) | set(ner_pred.keys()) | set(re_pred.keys())
    for pmid in all_pmids:
        combined[pmid] = {
            "entities": ner_pred.get(pmid, {}).get("entities", []),
            "ternary_tag_based_relations": re_pred.get(pmid, {}).get("ternary_tag_based_relations", []),
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    print(f"Saved combined predictions → {out}")

    # Evaluate
    if DEV_JSON.exists():
        print("\nEvaluation on dev set:")
        ner_r = evaluate_ner(combined, gold)
        re_r  = evaluate_re_622(combined, gold)
        print(f"  NER  6.1    P={ner_r['P']:.4f}  R={ner_r['R']:.4f}  F1={ner_r['F1']:.4f}"
              f"  (TP={ner_r['TP']} FP={ner_r['FP']} FN={ner_r['FN']})")
        print(f"  RE   6.2.2  P={re_r['P']:.4f}  R={re_r['R']:.4f}  F1={re_r['F1']:.4f}"
              f"  (TP={re_r['TP']} FP={re_r['FP']} FN={re_r['FN']})")


if __name__ == "__main__":
    main()
