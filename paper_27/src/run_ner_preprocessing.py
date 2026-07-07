#!/usr/bin/env python3
"""
Drive the ICUE NER preprocessing pipeline using the original get_bio2.py and
preprocess.py functions (not their Hydra main() which is hardcoded to 'test'
split and a 9-label subset).

Steps:
  1. get_bio2(): JSON/CSV annotations → per-(pmid, location) BIO2 TXT files
  2. preprocess_for_forward(): BIO2 TXT dirs → JSONL datasets
  3. Merge all train-tier JSONL files into merged_uncased.json

Must be run from paper_27/bioasq2025/ so that relative paths match those
expected by the training configs (data/preprocessed/...).
"""
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ICUE_ROOT = SCRIPT_DIR.parent / "bioasq2025"
sys.path.insert(0, str(ICUE_ROOT / "src" / "ner" / "utils"))

from get_bio2 import get_bio2
from preprocess import preprocess_for_forward

# These are relative to CWD (bioasq2025/) — matches what training configs expect
DATA_BASE = "data"
LABELS = ["all"]
TIERS = ["platinum", "gold", "silver", "bronze"]


def bio2_dir(split, tier_or_none, case):
    if split == "train":
        return f"{DATA_BASE}/preprocessed/ner/class_subsets/keep_negative_docs/all/train/{tier_or_none}/txt/{case}"
    return f"{DATA_BASE}/preprocessed/ner/class_subsets/keep_negative_docs/all/{split}/txt/{case}"


def bio2_json(split, tier_or_none, case):
    if split == "train":
        return f"{DATA_BASE}/preprocessed/ner/class_subsets/keep_negative_docs/all/train/{tier_or_none}/json/{case}.json"
    return f"{DATA_BASE}/preprocessed/ner/class_subsets/keep_negative_docs/all/{split}/json/{case}.json"


def merged_json(case):
    return f"{DATA_BASE}/preprocessed/ner/class_subsets/keep_negative_docs/all/train/merged_{case}.json"


def annot_path_train(tier):
    return f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Train/{tier}_quality/csv_format/train_{tier}_entities.csv"


def article_path_train(tier):
    return f"{DATA_BASE}/raw/gutbrainie2025/Articles/csv_format/articles_train_{tier}.csv"


ANNOT_PATH_DEV = f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Dev/csv_format/dev_entities.csv"
ARTICLE_PATH_DEV = f"{DATA_BASE}/raw/gutbrainie2025/Articles/csv_format/articles_dev.csv"


def step1_get_bio2():
    """Convert raw CSVs → BIO2 TXT files."""
    for case in ["uncased"]:
        print(f"\n[get_bio2] case={case}")
        for tier in TIERS:
            annot = annot_path_train(tier)
            art   = article_path_train(tier)
            if not Path(annot).exists():
                print(f"  skip train/{tier} — {annot} missing")
                continue
            out = bio2_dir("train", tier, case)
            print(f"  train/{tier} → {out}")
            get_bio2(annot_path=annot, article_path=art, case=case,
                     output_dir=out, multilabel=True, labels_to_annot=LABELS,
                     keep_negative_docs=True)

        out = bio2_dir("dev", None, case)
        print(f"  dev → {out}")
        get_bio2(annot_path=ANNOT_PATH_DEV, article_path=ARTICLE_PATH_DEV,
                 case=case, output_dir=out, multilabel=True,
                 labels_to_annot=LABELS, keep_negative_docs=True)


def step2_preprocess():
    """Convert BIO2 TXT files → JSONL and merge train tiers."""
    for case in ["uncased"]:
        print(f"\n[preprocess] case={case}")
        merged_data = []

        for tier in TIERS:
            txt_dir = bio2_dir("train", tier, case)
            if not Path(txt_dir).exists():
                print(f"  skip train/{tier} — {txt_dir} missing")
                continue
            json_fn = bio2_json("train", tier, case)
            os.makedirs(os.path.dirname(json_fn), exist_ok=True)
            print(f"  train/{tier}: {txt_dir} → {json_fn}")
            preprocess_for_forward(input_dir_path=txt_dir, output_path=json_fn, predict=False)
            with open(json_fn, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        merged_data.append(json.loads(line))

        out = merged_json(case)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for entry in merged_data:
                f.write(json.dumps(entry) + "\n")
        print(f"  merged train → {out} ({len(merged_data)} examples)")

        dev_txt = bio2_dir("dev", None, case)
        dev_json_fn = bio2_json("dev", None, case)
        if Path(dev_txt).exists():
            os.makedirs(os.path.dirname(dev_json_fn), exist_ok=True)
            print(f"  dev: {dev_txt} → {dev_json_fn}")
            preprocess_for_forward(input_dir_path=dev_txt, output_path=dev_json_fn,
                                   predict=True)
        else:
            print(f"  skip dev — {dev_txt} missing")


if __name__ == "__main__":
    print("Step 1: get_bio2 (CSV → BIO2 TXT)")
    step1_get_bio2()
    print("\nStep 2: preprocess (BIO2 TXT → JSONL)")
    step2_preprocess()
    print("\nNER preprocessing complete.")
