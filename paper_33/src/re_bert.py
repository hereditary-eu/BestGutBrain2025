"""BiomedBERT RE fine-tuning replicating paper_33 Section 3.4 / 4.3.

Model: BiomedNLP-BiomedBERT-base-uncased-abstract
Input: entity-pair context sentence with [E1] ... [/E1] and [E2] ... [/E2] markers.
Trains for binary (relation/no-relation) + multiclass (predicate) classification.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from torch import nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from data_utils import (
    RELATION_LABELS,
    REL2ID,
    build_re_dataset,
    load_split,
    load_train,
    predictions_to_output_json,
    save_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "paper_33" / "output"
MODEL_DIR = REPO_ROOT / "paper_33" / "models"

RE_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
NUM_CLASSES = len(RELATION_LABELS) + 1  # +1 for no_relation


class BiomedBERTForRE(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids)
        pooled = out.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits}


def entity_pair_to_text(head: str, tail: str, doc_text: str = "") -> str:
    """Format entity pair as a simple text prompt."""
    if doc_text:
        return f"[E1] {head} [/E1] and [E2] {tail} [/E2] in context: {doc_text[:200]}"
    return f"[E1] {head} [/E1] [E2] {tail} [/E2]"


def build_hf_re_dataset(
    samples: list[dict],
    docs: dict,
    tokenizer,
    max_length: int = 256,
) -> Dataset:
    texts, labels = [], []
    for s in samples:
        doc = docs.get(s["doc_id"], {})
        abstract = doc.get("metadata", {}).get("abstract", "")
        text = entity_pair_to_text(s["head"], s["tail"], abstract)
        texts.append(text)
        if s["label"] == 0:
            labels.append(NUM_CLASSES - 1)  # no_relation class = last index
        else:
            labels.append(REL2ID.get(s["predicate"], NUM_CLASSES - 1))

    enc = tokenizer(texts, truncation=True, max_length=max_length, padding="max_length")
    enc["labels"] = labels
    return Dataset.from_dict(enc)


def compute_metrics_re(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    tp = np.sum((preds == labels) & (labels < NUM_CLASSES - 1))
    fp = np.sum((preds != labels) & (preds < NUM_CLASSES - 1))
    fn = np.sum((preds != labels) & (labels < NUM_CLASSES - 1))
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return {"precision": p, "recall": r, "f1": f1}


def train_re_model(
    train_samples: list[dict],
    train_docs: dict,
    dev_samples: list[dict],
    dev_docs: dict,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 1e-5,
):
    tokenizer = AutoTokenizer.from_pretrained(RE_MODEL)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[E1]", "[/E1]", "[E2]", "[/E2]"]})
    model = BiomedBERTForRE(RE_MODEL, NUM_CLASSES)
    model.encoder.resize_token_embeddings(len(tokenizer))
    for param in model.parameters():
        param.data = param.data.contiguous()

    train_ds = build_hf_re_dataset(train_samples, train_docs, tokenizer)
    dev_ds = build_hf_re_dataset(dev_samples, dev_docs, tokenizer)

    out_dir = MODEL_DIR / "re_biomedbert"
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.05,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics_re,
    )
    trainer.train()
    return model, tokenizer


def predict_relations(model, tokenizer, dev_docs: dict, ner_preds: dict) -> dict[str, list[tuple]]:
    """For each document, generate predicted ternary tag-based relations."""
    model.eval()
    device = next(model.parameters()).device
    re_preds: dict[str, list[tuple]] = {}

    for doc_id, doc in dev_docs.items():
        entities = ner_preds.get(doc_id, doc.get("entities", []))
        labels_in_doc = list({e["label"] for e in entities})
        if len(labels_in_doc) < 2:
            re_preds[doc_id] = []
            continue

        triples = []
        abstract = doc.get("metadata", {}).get("abstract", "")
        for i, h in enumerate(labels_in_doc):
            for t in labels_in_doc:
                if h == t:
                    continue
                text = entity_pair_to_text(h, t, abstract)
                enc = tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=256, padding="max_length").to(device)
                with torch.no_grad():
                    logits = model(**enc)["logits"]
                pred = logits.argmax(-1).item()
                if pred < NUM_CLASSES - 1:
                    rel = RELATION_LABELS[pred]
                    triples.append((h, rel, t))
        re_preds[doc_id] = triples

    return re_preds


def run_pipeline(args) -> None:
    print(f"[BiomedBERT RE] norel_ratio={args.norel_ratio}")
    train_docs = load_train()
    dev_docs = load_split("dev")

    train_samples = build_re_dataset(train_docs, norel_ratio=args.norel_ratio)
    dev_samples = build_re_dataset(dev_docs, norel_ratio=1.0)
    print(f"  train={len(train_samples)} pairs, dev={len(dev_samples)} pairs")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = train_re_model(
        train_samples, train_docs,
        dev_samples, dev_docs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # Load gold NER for RE input (oracle NER)
    ner_preds = {doc_id: doc.get("entities", []) for doc_id, doc in dev_docs.items()}
    re_preds = predict_relations(model, tokenizer, dev_docs, ner_preds)

    out = predictions_to_output_json(ner_preds, re_preds)
    out_path = OUTPUT_DIR / f"biomedbert_re_nr{args.norel_ratio:g}_dev.json"
    save_predictions(out, out_path)
    print(f"  Predictions → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BiomedBERT for RE")
    parser.add_argument("--norel-ratio", type=float, default=2.0, dest="norel_ratio")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    run_pipeline(args)
