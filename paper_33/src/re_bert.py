"""BiomedBERT RE — drives the upstream ataupd2425-pam relation extraction.

Faithful to upstream ``relation_extraction_train.py`` + ``use_relation_extraction.py``:
  * model        = microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract
  * input        = real text with [E1]..[/E1] / [E2]..[/E2] markers at the entity
                   char offsets (subject=E1, object=E2, ordered by position)
  * classes      = 18 (index 0 = "no relation", + the 17 predicates)
  * negatives    = all same-location entity pairs w/o a gold relation, sampled at
                   norel_ratio * #positives (upstream propNumber)
  * inference    = use_relation_extraction.predict_relations (imported verbatim),
                   over the dev gold entities, title+abstract merged per doc

Training uses gold + platinum + silver (dev held out).  Upstream additionally
folded dev+bronze into training; we drop dev (it is the eval split) and bronze
(kept consistent with the CRF/BERT training set).

Output: output/biomedbert_re_nr<N>_dev.json (ternary_tag_based_relations).
"""
import argparse
import copy
import json
import random

import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
)

from _repo import OUTPUT_DIR, MODELS_DIR, DEV_PATH, TRAIN_DOCS, SUBMODULE_DIR, load_logic

load_logic()  # puts submodule on sys.path + repoints Logic

MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
LABELS = ["no relation", "influence", "is linked to", "target", "located in",
          "impact", "change abundance", "change effect", "used by", "affect",
          "part of", "interact", "produced by", "strike", "change expression",
          "administered", "is a", "compared to"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}


def build_marked_examples():
    """relation_extraction_train.py logic: positive + candidate-negative examples."""
    dataset, norel = [], []
    for path in TRAIN_DOCS:
        with open(path) as f:
            raw = json.load(f)
        for key in raw:
            item = raw[key]
            metadata = item["metadata"]
            relations = []
            for rel in item["relations"]:
                loc = rel["subject_location"]
                text = metadata[loc]
                s_start, s_end = rel["subject_start_idx"], rel["subject_end_idx"] + 1
                o_start, o_end = rel["object_start_idx"], rel["object_end_idx"] + 1
                label = rel["predicate"] if rel["predicate"] in LABELS else "ERROR"
                if label == "ERROR":
                    continue
                relations.append({"loc": loc, "s_start": s_start, "s_end": s_end,
                                  "o_start": o_start, "o_end": o_end})
                if s_start < o_start:
                    mt = (text[:s_start] + "[E1]" + text[s_start:s_end] + "[/E1]" +
                          text[s_end:o_start] + "[E2]" + text[o_start:o_end] + "[/E2]" +
                          text[o_end:])
                else:
                    mt = (text[:o_start] + "[E2]" + text[o_start:o_end] + "[/E2]" +
                          text[o_end:s_start] + "[E1]" + text[s_start:s_end] + "[/E1]" +
                          text[s_end:])
                dataset.append({"text": mt, "label": label2id[label]})

            entities = item["entities"]
            for i, subj in enumerate(entities):
                for j, obj in enumerate(entities):
                    if i == j:
                        continue
                    if subj["location"] != obj["location"]:
                        continue
                    loc = subj["location"]
                    text = metadata[loc]
                    s_start, s_end = subj["start_idx"], subj["end_idx"] + 1
                    o_start, o_end = obj["start_idx"], obj["end_idx"] + 1
                    check = {"loc": loc, "s_start": s_start, "s_end": s_end,
                             "o_start": o_start, "o_end": o_end}
                    if check in relations:
                        continue
                    if s_start < o_start:
                        mt = f"{text[:s_start]}[E1]{text[s_start:s_end]}[/E1]{text[s_end:o_start]}[E2]{text[o_start:o_end]}[/E2]{text[o_end:]}"
                    else:
                        mt = f"{text[:o_start]}[E2]{text[o_start:o_end]}[/E2]{text[o_end:s_start]}[E1]{text[s_start:s_end]}[/E1]{text[s_end:]}"
                    norel.append({"text": mt, "label": label2id["no relation"]})
    return dataset, norel


def train(norel_ratio: int, epochs: int, out_dir):
    positives, norel = build_marked_examples()
    dataset = copy.deepcopy(positives)
    dataset.extend(random.sample(norel, min(norel_ratio * len(positives), len(norel))))
    print(f"[re] {len(positives)} positives + {len(dataset) - len(positives)} negatives "
          f"(ratio {norel_ratio}); norel pool={len(norel)}")

    train_data, val_data = train_test_split(dataset, test_size=0.1, random_state=42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[E1]", "[/E1]", "[E2]", "[/E2]"]})

    def tok(e):
        return tokenizer(e["text"], truncation=True, padding="max_length", max_length=256)

    train_ds = Dataset.from_list(train_data).map(tok)
    val_ds = Dataset.from_list(val_data).map(tok)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=id2label, label2id=label2id)
    model.resize_token_embeddings(len(tokenizer))

    args = TrainingArguments(
        output_dir="/tmp/re_output",
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=25,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        learning_rate=5e-5,
        weight_decay=0.01,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    def compute_metrics(p):
        preds = p.predictions.argmax(-1)
        return {"accuracy": (preds == p.label_ids).mean()}

    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, processing_class=tokenizer,
                      compute_metrics=compute_metrics)
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def predict_dev(model_dir) -> dict:
    """Reuse upstream use_relation_extraction.predict_relations verbatim."""
    import use_relation_extraction as ure
    ure.loadModel(str(model_dir))

    with open(DEV_PATH) as f:
        data = json.load(f)

    out = {}
    for pmid, doc in data.items():
        metadata = doc["metadata"]
        triples = []
        for loc in ("title", "abstract"):
            text = metadata[loc]
            entities = [e for e in doc["entities"] if e["location"] == loc]
            preds = ure.predict_relations(text, entities)
            triples.extend(preds["ternary_tag_based_relations"])
        out[str(pmid)] = {"ternary_tag_based_relations": triples}
    return out


def main():
    ap = argparse.ArgumentParser(description="Upstream ataupd2425-pam BiomedBERT RE")
    ap.add_argument("--norel-ratio", type=int, default=2, dest="norel_ratio")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--load", default=None, help="Skip training, use this model dir")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = MODELS_DIR / f"re_biomedbert_nr{args.norel_ratio}"

    if args.load:
        out_dir = args.load
    else:
        print(f"[re] training (norel_ratio={args.norel_ratio}, epochs={args.epochs})")
        train(args.norel_ratio, args.epochs, out_dir)

    preds = predict_dev(out_dir)
    pred_path = OUTPUT_DIR / f"biomedbert_re_nr{args.norel_ratio}_dev.json"
    with open(pred_path, "w") as f:
        json.dump(preds, f)
    n_tri = sum(len(v["ternary_tag_based_relations"]) for v in preds.values())
    print(f"[re] wrote {pred_path}  ({len(preds)} docs, {n_tri} triples)")


if __name__ == "__main__":
    main()
