#!/usr/bin/env python3
"""
Drive the ICUE RE preprocessing pipeline.

Produces:
  data/preprocessed/re/seq_cls_train_balanced_v0.csv  (train, 1.2:1 neg ratio)
  data/preprocessed/re/seq_cls_dev_balanced.csv       (dev balanced, for validation)
  data/preprocessed/re/seq_cls_dev_all_negs.csv       (dev all negatives, for inference)

Must be run from paper_27/bioasq2025/.
"""
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ICUE_ROOT  = SCRIPT_DIR.parent / "bioasq2025"
sys.path.insert(0, str(ICUE_ROOT / "src" / "re" / "utils"))

import pandas as pd
from preprocess_w_negatives import preprocess_relations

DATA_BASE = "data"
TIERS_TRAIN = ["gold", "silver", "platinum"]


def load_train_dfs():
    ner_dfs, rel_dfs, art_dfs = [], [], []
    for tier in TIERS_TRAIN:
        ent_csv = f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Train/{tier}_quality/csv_format/train_{tier}_entities.csv"
        rel_csv = f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Train/{tier}_quality/csv_format/train_{tier}_relations.csv"
        art_csv = f"{DATA_BASE}/raw/gutbrainie2025/Articles/csv_format/articles_train_{tier}.csv"
        if not Path(ent_csv).exists():
            print(f"  skip train/{tier} — {ent_csv} missing")
            continue
        print(f"  loading train/{tier}")
        ner_dfs.append(pd.read_csv(ent_csv, sep="|", dtype=str))
        rel_dfs.append(pd.read_csv(rel_csv, sep="|", dtype=str))
        art_dfs.append(pd.read_csv(art_csv, sep="|", dtype=str))
    df_ner = pd.concat(ner_dfs, ignore_index=True).drop_duplicates()
    df_rel = pd.concat(rel_dfs, ignore_index=True).drop_duplicates()
    df_art = pd.concat(art_dfs, ignore_index=True).drop_duplicates()
    return df_ner, df_rel, df_art


def load_dev_dfs():
    ent_csv = f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Dev/csv_format/dev_entities.csv"
    rel_csv = f"{DATA_BASE}/raw/gutbrainie2025/Annotations/Dev/csv_format/dev_relations.csv"
    art_csv = f"{DATA_BASE}/raw/gutbrainie2025/Articles/csv_format/articles_dev.csv"
    df_ner = pd.read_csv(ent_csv, sep="|", dtype=str)
    df_rel = pd.read_csv(rel_csv, sep="|", dtype=str)
    df_art = pd.read_csv(art_csv, sep="|", dtype=str)
    return df_ner, df_rel, df_art


if __name__ == "__main__":
    os.makedirs(f"{DATA_BASE}/preprocessed/re", exist_ok=True)

    print("Loading train tiers...")
    df_ner_tr, df_rel_tr, df_art_tr = load_train_dfs()

    out_train = f"{DATA_BASE}/preprocessed/re/seq_cls_train_balanced_v0.csv"
    print(f"\nBuilding train balanced CSV → {out_train}")
    preprocess_relations(df_ner_tr, df_rel_tr, df_art_tr,
                         output_csv=out_train,
                         negative_ratio=1.2,
                         neg_split_idx=0,
                         get_all_negatives=False)

    print("\nLoading dev split...")
    df_ner_dev, df_rel_dev, df_art_dev = load_dev_dfs()

    out_dev_bal = f"{DATA_BASE}/preprocessed/re/seq_cls_dev_balanced.csv"
    print(f"Building dev balanced CSV → {out_dev_bal}")
    preprocess_relations(df_ner_dev, df_rel_dev, df_art_dev,
                         output_csv=out_dev_bal,
                         negative_ratio=1.2,
                         neg_split_idx=0,
                         get_all_negatives=False)

    out_dev_all = f"{DATA_BASE}/preprocessed/re/seq_cls_dev_all_negs.csv"
    print(f"Building dev all-negatives CSV → {out_dev_all}")
    preprocess_relations(df_ner_dev, df_rel_dev, df_art_dev,
                         output_csv=out_dev_all,
                         negative_ratio=1.0,
                         neg_split_idx=0,
                         get_all_negatives=True)

    print("\nRE preprocessing complete.")
