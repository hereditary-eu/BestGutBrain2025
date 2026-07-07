"""GutBrainIE JSON data loading utilities for NER and RE."""
import json
import os
import random
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "Annotations"

ENTITY_LABELS = [
    "anatomical location", "animal", "bacteria", "biomedical technique",
    "chemical", "DDF", "dietary supplement", "drug", "food", "gene",
    "human", "microbiome", "statistical technique",
]
RELATION_LABELS = [
    "administered", "affect", "change abundance", "change effect",
    "change expression", "compared to", "impact", "influence", "interact",
    "is a", "is linked to", "located in", "part of", "produced by",
    "strike", "target", "used by",
]
LABEL2ID = {l: i + 1 for i, l in enumerate(ENTITY_LABELS)}  # 0 reserved for O
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
REL2ID = {l: i for i, l in enumerate(RELATION_LABELS)}
ID2REL = {v: k for k, v in REL2ID.items()}

TIER_PATHS = {
    "platinum": DATA_ROOT / "Train" / "platinum_quality" / "json_format" / "train_platinum.json",
    "gold":     DATA_ROOT / "Train" / "gold_quality"     / "json_format" / "train_gold.json",
    "silver":   DATA_ROOT / "Train" / "silver_quality"   / "json_format" / "train_silver.json",
    "bronze":   DATA_ROOT / "Train" / "bronze_quality"   / "json_format" / "train_bronze.json",
    "dev":      DATA_ROOT / "Dev"   / "json_format"      / "dev.json",
}


def load_split(split: str) -> dict:
    path = TIER_PATHS[split]
    with open(path) as f:
        return json.load(f)


def load_train(tiers=("platinum", "gold", "silver", "bronze")) -> dict:
    combined = {}
    for tier in tiers:
        combined.update(load_split(tier))
    return combined


_STRIP_RIGHT = frozenset('.,;:)!?')
_STRIP_LEFT = frozenset('(')


def text_to_tokens(text: str) -> tuple[list[str], list[int]]:
    """Whitespace tokenisation with trailing/leading punctuation split."""
    tokens, positions = [], []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < len(text) and not text[j].isspace():
            j += 1
        chunk = text[i:j]
        chunk_start = i

        # Strip leading punctuation as separate tokens
        left_toks: list[tuple[str, int]] = []
        while chunk and chunk[0] in _STRIP_LEFT:
            left_toks.append((chunk[0], chunk_start))
            chunk_start += 1
            chunk = chunk[1:]

        # Strip trailing punctuation as separate tokens
        right_toks: list[tuple[str, int]] = []
        while chunk and chunk[-1] in _STRIP_RIGHT:
            right_toks.append((chunk[-1], chunk_start + len(chunk) - 1))
            chunk = chunk[:-1]

        for t, p in left_toks:
            tokens.append(t)
            positions.append(p)
        if chunk:
            tokens.append(chunk)
            positions.append(chunk_start)
        for t, p in reversed(right_toks):
            tokens.append(t)
            positions.append(p)

        i = j
    return tokens, positions


def doc_to_bio_sequences(doc_id: str, doc: dict) -> list[dict]:
    """Return one BIO sequence per location (title / abstract)."""
    text_fields = {
        "title":    doc["metadata"].get("title", ""),
        "abstract": doc["metadata"].get("abstract", ""),
    }
    entities_by_loc: dict[str, list] = {"title": [], "abstract": []}
    for ent in doc.get("entities", []):
        loc = ent.get("location", "abstract")
        if loc in entities_by_loc:
            entities_by_loc[loc].append(ent)

    sequences = []
    for loc, text in text_fields.items():
        if not text:
            continue
        tokens, positions = text_to_tokens(text)
        labels = ["O"] * len(tokens)

        for ent in entities_by_loc.get(loc, []):
            s, e = ent["start_idx"], ent["end_idx"]  # e is inclusive
            bio_label = ent["label"]
            for ti, pos in enumerate(positions):
                tok_end = pos + len(tokens[ti])  # exclusive
                if pos >= s and tok_end <= e + 1:  # e+1 converts inclusive→exclusive
                    labels[ti] = ("B-" if pos == s else "I-") + bio_label

        sequences.append({
            "doc_id": doc_id,
            "location": loc,
            "tokens": tokens,
            "positions": positions,
            "labels": labels,
        })
    return sequences


def build_ner_dataset(docs: dict) -> list[dict]:
    seqs = []
    for doc_id, doc in docs.items():
        seqs.extend(doc_to_bio_sequences(doc_id, doc))
    return seqs


def build_re_dataset(
    docs: dict,
    norel_ratio: float = 2.0,
    rng: random.Random | None = None,
) -> list[dict]:
    """Build (entity_label_a, entity_label_b, predicate, doc_id) tuples for RE."""
    if rng is None:
        rng = random.Random(42)
    samples = []
    for doc_id, doc in docs.items():
        entities = doc.get("entities", [])
        if not entities:
            continue
        gold_triples = {
            (t["subject_label"], t["predicate"], t["object_label"])
            for t in doc.get("ternary_tag_based_relations", [])
        }
        # Positive samples
        for triple in gold_triples:
            samples.append({
                "doc_id": doc_id,
                "head": triple[0],
                "predicate": triple[1],
                "tail": triple[2],
                "label": 1,
            })
        # Negative samples (random entity label pairs that have no gold relation)
        labels_in_doc = list({e["label"] for e in entities})
        n_neg = int(len(gold_triples) * norel_ratio)
        negs_added = 0
        attempts = 0
        while negs_added < n_neg and attempts < n_neg * 10:
            attempts += 1
            h = rng.choice(labels_in_doc)
            t = rng.choice(labels_in_doc)
            found = any((h, p, t) in gold_triples for p in RELATION_LABELS)
            if not found:
                samples.append({
                    "doc_id": doc_id,
                    "head": h,
                    "predicate": "no_relation",
                    "tail": t,
                    "label": 0,
                })
                negs_added += 1
    return samples


def predictions_to_output_json(
    ner_preds: dict[str, list[dict]],
    re_preds: dict[str, list[tuple]],
) -> dict:
    """Convert model predictions to GutBrainIE submission format."""
    out = {}
    all_doc_ids = set(ner_preds) | set(re_preds)
    for doc_id in all_doc_ids:
        entities = ner_preds.get(doc_id, [])
        triples = re_preds.get(doc_id, [])
        tag_triples = [
            {"subject_label": h, "predicate": p, "object_label": t}
            for h, p, t in triples
        ]
        out[doc_id] = {
            "entities": entities,
            "ternary_tag_based_relations": tag_triples,
        }
    return out


def bio_to_entities(tokens: list[str], positions: list[int], labels: list[str], location: str) -> list[dict]:
    """Convert BIO label sequence to entity dicts in GutBrainIE format."""
    entities = []
    i = 0
    while i < len(labels):
        if labels[i].startswith("B-"):
            ent_label = labels[i][2:]
            start = positions[i]
            j = i + 1
            while j < len(labels) and labels[j] == f"I-{ent_label}":
                j += 1
            end = positions[j - 1] + len(tokens[j - 1]) - 1  # inclusive, matching gold format
            text_span = " ".join(tokens[i:j])
            entities.append({
                "start_idx": start,
                "end_idx": end,
                "location": location,
                "text_span": text_span,
                "label": ent_label,
            })
            i = j
        else:
            i += 1
    return entities


def save_predictions(preds: dict, path: str | Path) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(preds, f, indent=2)
