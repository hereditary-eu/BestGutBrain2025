"""Encode CLEANR training documents into pgvector database.

Replaces the encode_datasets.ipynb notebook with a standalone script
that can be run from the paper_23/ directory.

Usage:
    python encode.py [--db-url postgresql+psycopg://pgvector:pgvector@localhost:5450/pgvector]
                     [--drop]   # drop and recreate table (full re-encode)
"""
import argparse
import sys
from pathlib import Path

CLEANR_DIR = Path(__file__).parent / "CLEANR"
sys.path.insert(0, str(CLEANR_DIR))

from constrerl.annotator import Annotator, load_train


def main():
    parser = argparse.ArgumentParser(description="Encode training docs into pgvector")
    parser.add_argument(
        "--db-url",
        default="postgresql+psycopg://pgvector:pgvector@localhost:5450/pgvector",
    )
    parser.add_argument(
        "--drop", action="store_true",
        help="Drop and recreate the rel_document table (re-encode from scratch)"
    )
    args = parser.parse_args()

    annotator = Annotator(conn_str=args.db_url)

    train_dir = CLEANR_DIR / "data" / "annotations" / "train"
    train_files = sorted(train_dir.glob("*.json"))
    if not train_files:
        print(f"ERROR: No JSON files found in {train_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(train_files)} training file(s): {[f.name for f in train_files]}")

    # Check if DB already has data (skip encode if already done and --drop not set)
    if not args.drop:
        try:
            from sqlalchemy.orm import Session
            from constrerl.db_schema import RelDocument
            with Session(annotator.engine) as session:
                count = session.query(RelDocument).count()
            if count > 0:
                print(f"Database already has {count} documents — skipping encode.")
                print("Use --drop to force re-encode.")
                return
        except Exception:
            pass  # Table doesn't exist yet — proceed with encoding

    first = True
    for train_file in train_files:
        collection = train_file.stem.replace("train_", "")
        print(f"Embedding collection '{collection}' from {train_file.name}...")
        docs = load_train(str(train_file))
        annotator.embed_articles(
            list(docs.values()),
            setup_db=first,   # only create/drop table on first call
            collection=collection,
        )
        first = False
        print(f"  Done: {len(docs)} documents embedded.")

    print("Encoding complete.")


if __name__ == "__main__":
    main()
