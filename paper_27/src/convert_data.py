#!/usr/bin/env python3
"""
Convert GutBrainIE JSON annotations to the pipe-delimited CSV format
expected by the ICUE pipeline (bioasq2025/src/).

Output layout (relative to --output-dir, which should be bioasq2025/data/):
  raw/gutbrainie2025/
    Articles/csv_format/articles_dev.csv
                        articles_train_{tier}.csv
    Annotations/Dev/csv_format/dev_entities.csv
                               dev_relations.csv
    Annotations/Train/{tier}_quality/csv_format/train_{tier}_entities.csv
                                                train_{tier}_relations.csv

Run from repo root or paper_27/:
  python paper_27/src/convert_data.py --output-dir paper_27/bioasq2025/data
"""
import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

ENTITY_FIELDS = ["pmid", "start_idx", "end_idx", "location", "text_span", "label"]
ARTICLE_FIELDS = ["pmid", "title", "abstract"]
RELATION_FIELDS = [
    "pmid", "annotator", "predicate",
    "subject_start_idx", "subject_end_idx", "subject_location",
    "subject_text_span", "subject_label",
    "object_start_idx", "object_end_idx", "object_location",
    "object_text_span", "object_label",
]


def write_csv(rows, path, fieldnames):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="|",
                           extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)
    try:
        label = path.relative_to(REPO_ROOT)
    except ValueError:
        label = path
    print(f"  wrote {len(rows):>6} rows → {label}")


def convert_split(docs, articles_path, entities_path, relations_path):
    articles, entities, relations = [], [], []
    for pmid, doc in docs.items():
        meta = doc.get("metadata", {})
        articles.append({
            "pmid": pmid,
            "title": (meta.get("title") or ""),
            "abstract": (meta.get("abstract") or ""),
        })
        for e in doc.get("entities", []):
            entities.append({
                "pmid": pmid,
                "start_idx": e["start_idx"],
                "end_idx": e["end_idx"],
                "location": e["location"],
                "text_span": e["text_span"],
                "label": e["label"],
            })
        for r in doc.get("relations", []):
            relations.append({
                "pmid": pmid,
                "annotator": meta.get("annotator", ""),
                "predicate": r["predicate"],
                "subject_start_idx": r["subject_start_idx"],
                "subject_end_idx": r["subject_end_idx"],
                "subject_location": r["subject_location"],
                "subject_text_span": r["subject_text_span"],
                "subject_label": r["subject_label"],
                "object_start_idx": r["object_start_idx"],
                "object_end_idx": r["object_end_idx"],
                "object_location": r["object_location"],
                "object_text_span": r["object_text_span"],
                "object_label": r["object_label"],
            })
    write_csv(articles, articles_path, ARTICLE_FIELDS)
    write_csv(entities, entities_path, ENTITY_FIELDS)
    write_csv(relations, relations_path, RELATION_FIELDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True,
                    help="Target directory (bioasq2025/data/)")
    args = ap.parse_args()

    out = Path(args.output_dir) / "raw" / "gutbrainie2025"

    # Dev
    dev_json = DATA_ROOT / "Annotations" / "Dev" / "json_format" / "dev.json"
    print(f"Dev: {dev_json}")
    with open(dev_json) as f:
        docs = json.load(f)
    convert_split(
        docs,
        articles_path=out / "Articles" / "csv_format" / "articles_dev.csv",
        entities_path=out / "Annotations" / "Dev" / "csv_format" / "dev_entities.csv",
        relations_path=out / "Annotations" / "Dev" / "csv_format" / "dev_relations.csv",
    )

    # Train tiers
    for tier in ("platinum", "gold", "silver", "bronze"):
        tier_dir = DATA_ROOT / "Annotations" / "Train" / f"{tier}_quality" / "json_format"
        tier_files = sorted(tier_dir.glob("*.json"))
        if not tier_files:
            print(f"  no JSON files for tier {tier}, skipping")
            continue
        print(f"Train/{tier}: {len(tier_files)} files")
        docs = {}
        for f in tier_files:
            with open(f) as fh:
                docs.update(json.load(fh))
        convert_split(
            docs,
            articles_path=out / "Articles" / "csv_format" / f"articles_train_{tier}.csv",
            entities_path=out / "Annotations" / "Train" / f"{tier}_quality" / "csv_format" / f"train_{tier}_entities.csv",
            relations_path=out / "Annotations" / "Train" / f"{tier}_quality" / "csv_format" / f"train_{tier}_relations.csv",
        )

    print("Done.")


if __name__ == "__main__":
    main()
