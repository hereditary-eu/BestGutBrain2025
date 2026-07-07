#!/usr/bin/env python3
"""
Postprocess NER BIO2 TXT predictions → character-offset JSON, then transform
into the submission format {pmid: {entities: [...]}}.

Usage (from paper_27/bioasq2025/):
  python ../src/postprocess_ner.py \
      --pred-dir output/ner/predict/BioLinkBERT-large \
      --article-csv data/raw/gutbrainie2025/Articles/csv_format/articles_dev.csv \
      --annot-csv data/raw/gutbrainie2025/Annotations/Dev/csv_format/dev_entities.csv \
      --output output/ner/predict/BioLinkBERT-large/transformed_predictions.json
"""
import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import pdb as _pdb
_pdb.set_trace = lambda: None  # prevent interactive debugger in batch runs

SCRIPT_DIR = Path(__file__).resolve().parent
ICUE_ROOT  = SCRIPT_DIR.parent / "bioasq2025"
sys.path.insert(0, str(ICUE_ROOT / "src" / "ner" / "utils"))

import pandas as pd
from postprocess import bio2_to_offsets


def transform_annotations(input_list, test_art_df):
    """Convert flat list of offset records → {pmid: {entities: [...]}}."""
    lookup = {}
    for _, row in test_art_df.iterrows():
        pmid_str = str(row["pmid"])
        for loc in ("title", "abstract"):
            if loc in test_art_df.columns and pd.notna(row[loc]):
                lookup[(pmid_str, loc)] = str(row[loc])

    output = defaultdict(lambda: {"entities": []})
    skipped = 0
    for item in input_list:
        filename = item["filename"]
        text_span = item["text"]
        start_idx = item["start_idx"]
        end_idx = item["end_idx"]
        label = item["entity_type"]

        try:
            file_id, location = filename.rsplit("_", 1)
        except ValueError:
            skipped += 1
            continue

        key = (str(file_id), location)
        if key not in lookup:
            warnings.warn(f"No text for pmid={file_id} loc={location}, skipping")
            skipped += 1
            continue

        full_text = lookup[key]
        extracted = full_text[start_idx:end_idx + 1]
        if extracted != text_span:
            warnings.warn(
                f"Span mismatch for {file_id}/{location} idx [{start_idx}:{end_idx}]: "
                f"'{text_span}' vs '{extracted}'"
            )

        output[file_id]["entities"].append({
            "start_idx": start_idx,
            "end_idx": end_idx,
            "location": location,
            "text_span": text_span,
            "label": label,
        })

    if skipped:
        print(f"  [transform] skipped {skipped} records")
    return dict(output)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir",    required=True, help="Dir with BIO2 TXT prediction files")
    ap.add_argument("--article-csv", required=True, help="articles_dev.csv (pipe-delimited)")
    ap.add_argument("--annot-csv",   required=True, help="dev_entities.csv (pipe-delimited)")
    ap.add_argument("--output",      required=True, help="Output JSON path")
    ap.add_argument("--model-name",  default="bert-base-uncased", help="Tokenizer name")
    args = ap.parse_args()

    print(f"[postprocess] pred_dir={args.pred_dir}")
    results = bio2_to_offsets(
        pred_dir=args.pred_dir,
        article_path=args.article_csv,
        model_name=args.model_name,
        annot_path=args.annot_csv,
        is_testset=False,
    )
    print(f"  → {len(results)} entity predictions")

    art_df = pd.read_csv(args.article_csv, sep="|")
    transformed = transform_annotations(results, art_df)
    print(f"  → {len(transformed)} documents")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)
    print(f"  saved → {out_path}")


if __name__ == "__main__":
    main()
