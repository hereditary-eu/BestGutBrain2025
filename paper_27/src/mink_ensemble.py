#!/usr/bin/env python3
"""
MINK span-level NER ensemble.

Retains an entity span (start_idx, end_idx, location, label) for a given pmid
if at least K of the input models predicted the exact same tuple.

Usage:
  python src/mink_ensemble.py \
      --inputs model1/transformed_predictions.json model2/... model3/... \
      --k 2 \
      --output paper_27/output/ner_mink_k2.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def load_predictions(path):
    with open(path) as f:
        return json.load(f)


def mink_ensemble(pred_dicts, k):
    """
    pred_dicts: list of {pmid: {entities: [{start_idx, end_idx, location, label, text_span}]}}
    Returns same format with spans appearing in >= k models.
    """
    # Collect all pmids
    all_pmids = set()
    for d in pred_dicts:
        all_pmids.update(d.keys())

    result = {}
    for pmid in all_pmids:
        span_counter = Counter()
        span_text = {}

        for d in pred_dicts:
            if pmid not in d:
                continue
            for e in d[pmid].get("entities", []):
                key = (e["start_idx"], e["end_idx"], e["location"], e["label"])
                span_counter[key] += 1
                span_text[key] = e.get("text_span", "")

        kept = [
            {
                "start_idx": start,
                "end_idx": end,
                "location": loc,
                "label": lbl,
                "text_span": span_text[(start, end, loc, lbl)],
            }
            for (start, end, loc, lbl), cnt in span_counter.items()
            if cnt >= k
        ]
        kept.sort(key=lambda e: (e["location"], e["start_idx"]))
        if kept:
            result[pmid] = {"entities": kept}

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="transformed_predictions.json files from each model")
    ap.add_argument("--k", type=int, default=2,
                    help="Minimum agreement count (default 2)")
    ap.add_argument("--output", required=True, help="Output JSON path")
    args = ap.parse_args()

    print(f"[mink] loading {len(args.inputs)} model predictions (K={args.k})")
    preds = [load_predictions(p) for p in args.inputs]

    ensemble = mink_ensemble(preds, args.k)
    total_ents = sum(len(v["entities"]) for v in ensemble.values())
    print(f"  → {len(ensemble)} documents, {total_ents} entity spans (K≥{args.k})")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ensemble, f, ensure_ascii=False, indent=2)
    print(f"  saved → {out}")


if __name__ == "__main__":
    main()
