"""Wrapper around CLEANR inference.py that redirects LLM calls to a local Ollama instance.

Usage:
    python inference_ollama.py [--model gemma4:27b] [--top-k 5] \
        [--data-path data/articles/articles_dev.json] \
        [--out-path /output] [--out-file result.json]

The script:
  1. Imports CLEANR's Annotator directly
  2. Instantiates a ChatOpenAI client pointed at Ollama (http://localhost:11434/v1)
  3. Processes documents one-by-one with checkpoint saving so restarts resume cleanly
"""
import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

# Make CLEANR importable
CLEANR_DIR = Path(__file__).parent / "CLEANR"
sys.path.insert(0, str(CLEANR_DIR))

from langchain_openai import ChatOpenAI
from constrerl.annotator import Annotator, load_train, load_test
from constrerl.erl_schema import convert_to_output


def parse_args():
    parser = argparse.ArgumentParser(description="CLEANR inference via local Ollama")
    parser.add_argument("--model", type=str, default=os.environ.get("CLEANR_MODEL", "gemma4:27b"),
                        help="Ollama model name (default: gemma4:27b)")
    parser.add_argument("--ollama-url", type=str,
                        default=os.environ.get("OPENAI_API_BASE", "http://localhost:11434/v1"),
                        help="Ollama OpenAI-compatible base URL")
    parser.add_argument("--data-path", type=str,
                        default=str(CLEANR_DIR / "data" / "articles" / "articles_dev.json"))
    parser.add_argument("--out-path", type=str, default="output")
    parser.add_argument("--out-file", type=str, default="cleanr_ollama_dev.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--gen-tokens", type=int, default=2048)
    parser.add_argument("--add-rag", action="store_true", default=True)
    parser.add_argument("--reorder", action="store_true", default=False)
    parser.add_argument("--entity-labels", action="store_true", default=False)
    parser.add_argument("--temperature", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"[CLEANR/Ollama] Model: {args.model}  URL: {args.ollama_url}")

    llm = ChatOpenAI(
        model=args.model,
        base_url=args.ollama_url,
        api_key="ollama",
        temperature=args.temperature,
        max_tokens=args.gen_tokens,
    )

    annotator = Annotator(
        langchain=llm,
        model=None,
        gen_tokens=args.gen_tokens,
        add_rag=args.add_rag,
        reorder=args.reorder,
        top_k=args.top_k,
        add_entity_labels=args.entity_labels,
    )

    data_path = args.data_path
    if "articles" in data_path:
        eval_set = load_test(data_path)
    else:
        eval_set = load_train(data_path)
        eval_set = {doc_id: article.metadata for doc_id, article in eval_set.items()}

    out_path = Path(args.out_path) / args.out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_path.with_suffix(".checkpoint.json")

    # Load existing checkpoint to resume interrupted runs
    results = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            results = json.load(f)
        print(f"[CLEANR/Ollama] Resuming from checkpoint: {len(results)}/{len(eval_set)} docs already done")

    remaining = {doc_id: article for doc_id, article in eval_set.items() if doc_id not in results}
    print(f"[CLEANR/Ollama] Annotating {len(remaining)} remaining documents...")

    for doc_id, article in tqdm(remaining.items(), desc="Annotating articles", initial=len(results), total=len(eval_set)):
        try:
            annotation = annotator.annotate({doc_id: article})
            output = convert_to_output(annotation[doc_id])
            doc_dict = output.model_dump()

            # Populate entities from mention-based relations (convert_to_output leaves entities=[])
            title = article.title if hasattr(article, "title") else ""
            abstract = article.abstract if hasattr(article, "abstract") else ""
            seen = set()
            entities = []
            for rel in doc_dict.get("ternary_mention_based_relations", []):
                for span_key, label_key, loc_candidates in [
                    ("subject_text_span", "subject_label", [("title", title), ("abstract", abstract)]),
                    ("object_text_span",  "object_label",  [("title", title), ("abstract", abstract)]),
                ]:
                    span = rel.get(span_key, "") or ""
                    label = rel.get(label_key, "") or ""
                    if not span or not label:
                        continue
                    for loc, text in loc_candidates:
                        idx = text.find(span)
                        if idx == -1:
                            continue
                        key = (span, label, loc, idx)
                        if key not in seen:
                            seen.add(key)
                            entities.append({
                                "start_idx": idx,
                                "end_idx": idx + len(span) - 1,
                                "location": loc,
                                "text_span": span,
                                "label": label,
                            })
                        break  # use first location found
            doc_dict["entities"] = entities
            results[doc_id] = doc_dict
        except Exception as e:
            print(f"\n[CLEANR/Ollama] Warning: doc {doc_id} failed ({e}), skipping")
            results[doc_id] = {"entities": [], "ternary_tag_based_relations": []}

        # Save checkpoint after every document
        with open(checkpoint_path, "w") as f:
            json.dump(results, f, indent=2)

    # Write final output
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Clean up checkpoint
    checkpoint_path.unlink(missing_ok=True)
    print(f"[CLEANR/Ollama] Done → {out_path}  ({len(results)} documents)")


if __name__ == "__main__":
    main()
