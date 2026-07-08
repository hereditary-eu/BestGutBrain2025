"""BERT NER — drives the upstream ataupd2425-pam fine-tuning + inference.

Faithful to upstream ``trainModel.py`` + ``usemodel.py``:
  * dataset      = Logic ground-truth BIO tokens/labels (jsonToDataset.py) built
                   from gold + platinum + silver (dev held out)
  * label scheme = "O" + B-/I- in the upstream label order (27 labels)
  * class weights= inverse token frequency (total / count) per label
  * trainer      = WeightedTokenTrainer (weighted CrossEntropy) — upstream verbatim
  * sub-token    = upstream assigns the word label to every sub-token (no -100)
  * inference    = HF token-classification pipeline, aggregation_strategy="first",
                   with the upstream punctuation-trimming rules

Output: output/bert_ner_<model>_dev.json in GutBrainIE format.
"""
import argparse
import json
import itertools
from collections import Counter

import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments,
    DataCollatorForTokenClassification, pipeline,
)

from _repo import OUTPUT_DIR, MODELS_DIR, DEV_PATH, TRAIN_DOCS, load_logic

Logic = load_logic()

# Upstream label order (trainModel.py / usemodel.py)
ENTITY_ORDER = ["anatomical location", "animal", "biomedical technique", "bacteria",
                "chemical", "dietary supplement", "DDF", "drug", "food", "gene",
                "human", "microbiome", "statistical technique"]
LABELS_LIST = ["O"] + [f"{p}-{e}" for e in ENTITY_ORDER for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
CHAR_TO_REMOVE = [",", ".", ";", ":", "!", "?", " ", "(", ")"]


class WeightedTokenTrainer(Trainer):
    """Upstream verbatim: weighted CrossEntropy over flattened logits/labels."""
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = (torch.tensor(class_weights, dtype=torch.float)
                              if class_weights is not None else None)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits").view(-1, len(LABELS_LIST))
        labels = labels.view(-1)
        if self.class_weights is not None:
            loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def build_dataset() -> list[dict]:
    """jsonToDataset.py logic: one {tokens, labels} record per training doc."""
    p = Logic.Parser()
    p.docs = []
    for path in TRAIN_DOCS:
        p.decode_doc(path)
    records = []
    for doc in p.docs:
        tokens, labels = [], []
        for word, _pos, lbl in doc.ner:
            tokens.append(word)
            labels.append(lbl)
        records.append({"tokens": tokens, "labels": labels})
    return records


def preprocess(example, tokenizer):
    tok = tokenizer(example["tokens"], truncation=True, is_split_into_words=True,
                    max_length=512)
    word_ids = tok.word_ids()
    aligned = []
    for word_idx in word_ids:
        if word_idx is None:
            aligned.append(-100)
        else:
            aligned.append(LABEL2ID[example["labels"][word_idx]])
    tok["labels"] = aligned
    return tok


def train(model_name: str, epochs: int, out_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    records = build_dataset()
    ds = Dataset.from_list(records)

    all_labels = list(itertools.chain.from_iterable(ds["labels"]))
    counts = Counter(all_labels)
    total = sum(counts.values())
    class_weights = [total / counts[l] if counts.get(l) else 0.0 for l in LABELS_LIST]

    split = ds.train_test_split(test_size=0.01, seed=42)
    train_ds = split["train"].map(lambda e: preprocess(e, tokenizer))
    val_ds = split["test"].map(lambda e: preprocess(e, tokenizer))

    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(LABELS_LIST), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    args = TrainingArguments(
        output_dir="/tmp/re_ner_results",
        num_train_epochs=epochs,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=25,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )
    trainer = WeightedTokenTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer, class_weights=class_weights,
    )
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def predict_dev(model_dir) -> dict:
    """usemodel.predictDocs: pipeline inference + upstream punct trimming."""
    nlp = pipeline("token-classification", model=str(model_dir),
                   tokenizer=str(model_dir), aggregation_strategy="first",
                   device=0 if torch.cuda.is_available() else -1)

    p = Logic.Parser()
    p.docs = []
    p.decode_doc(DEV_PATH)
    out = {}
    for doc in p.docs:
        pd = Logic.PredictedDocument(document=doc)
        for loc in ("title", "abstract"):
            text = getattr(doc, loc)
            for res in nlp(text):
                start, end = res["start"], res["end"]
                label = res["entity_group"]
                span = text[start:end]
                if span in CHAR_TO_REMOVE:
                    continue
                try:
                    while span and span[0] in CHAR_TO_REMOVE:
                        start += 1; span = span[1:]
                    while span and span[-1] in CHAR_TO_REMOVE:
                        end -= 1; span = span[:-1]
                    if start >= end or len(span) <= 1:
                        continue
                    pd.pred_entities.append(
                        Logic.Entity(start, end, loc, text[start:end], label))
                except Exception:
                    continue
        try:
            entities = pd.out_entities()
        except Exception:
            entities = []
        out[str(doc._id)] = {"entities": entities}
    return out


def main():
    ap = argparse.ArgumentParser(description="Upstream ataupd2425-pam BERT NER")
    ap.add_argument("--model", default="dmis-lab/biosyn-sapbert-bc2gn")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--load", default=None, help="Skip training, use this model dir")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = args.model.replace("/", "_")
    out_dir = MODELS_DIR / f"ner_{safe}"

    if args.load:
        out_dir = args.load
    else:
        print(f"[bert-ner] training {args.model} for {args.epochs} epochs")
        train(args.model, args.epochs, out_dir)

    preds = predict_dev(out_dir)
    pred_path = OUTPUT_DIR / f"bert_ner_{safe}_dev.json"
    with open(pred_path, "w") as f:
        json.dump(preds, f)
    n_ent = sum(len(v["entities"]) for v in preds.values())
    print(f"[bert-ner] wrote {pred_path}  ({len(preds)} docs, {n_ent} entities)")


if __name__ == "__main__":
    main()
