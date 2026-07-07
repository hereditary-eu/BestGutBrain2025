"""BERT-based NER fine-tuning replicating paper_33 Section 3.4 / 4.2.

Models tested in paper: biosyn-sapbert-bc2gn, scibert-scivocab-uncased,
BiomedNLP-BiomedBERT-base-uncased-abstract, NuNER-v2.0.
Best: biosyn-sapbert-bc2gn (micro-F1 0.7247 on dev).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from torch import nn
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from data_utils import (
    ENTITY_LABELS,
    bio_to_entities,
    build_ner_dataset,
    load_split,
    load_train,
    predictions_to_output_json,
    save_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "paper_33" / "output"
MODEL_DIR = REPO_ROOT / "paper_33" / "models"

BIO_LABELS = ["O"] + [f"{p}-{l}" for l in ENTITY_LABELS for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# Paper Table 2 hyperparameters per model
MODEL_CONFIGS = {
    "dmis-lab/biosyn-sapbert-bc2gn": {"warmup_ratio": 0.1, "weight_decay": 0.01, "lr": 1e-5},
    "allenai/scibert_scivocab_uncased": {"warmup_ratio": 0.06, "weight_decay": 0.01, "lr": 5e-5},
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract": {"warmup_ratio": 0.1, "weight_decay": 0.05, "lr": 1e-5},
    "numind/NuNER-v2.0": {"warmup_ratio": 0.1, "weight_decay": 0.05, "lr": 5e-5},
}


def tokenize_and_align(examples: dict, tokenizer, max_length: int = 512) -> dict:
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=max_length,
        is_split_into_words=True,
    )
    all_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != prev_word:
                label_ids.append(LABEL2ID.get(labels[word_id], 0))
            else:
                # For I- continuation on sub-tokens use I- label, not B-
                lbl = labels[word_id]
                if lbl.startswith("B-"):
                    lbl = "I-" + lbl[2:]
                label_ids.append(LABEL2ID.get(lbl, -100))
            prev_word = word_id
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


def compute_metrics_seqeval(eval_pred):
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    true_labels, pred_labels = [], []
    for pred_row, label_row in zip(preds, labels):
        tl, pl = [], []
        for p, l in zip(pred_row, label_row):
            if l != -100:
                tl.append(ID2LABEL[l])
                pl.append(ID2LABEL[p])
        true_labels.append(tl)
        pred_labels.append(pl)

    return {
        "precision": precision_score(true_labels, pred_labels),
        "recall":    recall_score(true_labels, pred_labels),
        "f1":        f1_score(true_labels, pred_labels),
    }


def build_hf_dataset(seqs: list[dict]) -> Dataset:
    return Dataset.from_dict({
        "tokens": [s["tokens"] for s in seqs],
        "labels": [s["labels"] for s in seqs],
        "doc_id": [s["doc_id"] for s in seqs],
        "location": [s["location"] for s in seqs],
    })


def train_bert_ner(
    model_name: str,
    train_seqs: list[dict],
    dev_seqs: list[dict],
    epochs: int = 12,
    batch_size: int = 16,
    custom_weight: bool = False,
) -> tuple:
    cfg = MODEL_CONFIGS.get(model_name, {"warmup_ratio": 0.1, "weight_decay": 0.05, "lr": 1e-5})

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    train_ds = build_hf_dataset(train_seqs).map(
        lambda x: tokenize_and_align(x, tokenizer), batched=True, remove_columns=["tokens", "labels", "doc_id", "location"]
    )
    dev_ds = build_hf_dataset(dev_seqs).map(
        lambda x: tokenize_and_align(x, tokenizer), batched=True, remove_columns=["tokens", "labels", "doc_id", "location"]
    )

    safe_name = model_name.replace("/", "_")
    out_dir = MODEL_DIR / f"ner_{safe_name}"

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        learning_rate=cfg["lr"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics_seqeval,
    )
    trainer.train()
    return model, tokenizer


def predict_ner(model, tokenizer, dev_seqs: list[dict], batch_size: int = 32) -> dict[str, list]:
    model.eval()
    device = next(model.parameters()).device
    ner_preds: dict[str, list] = {}

    for i in range(0, len(dev_seqs), batch_size):
        batch = dev_seqs[i:i + batch_size]
        enc = tokenizer(
            [s["tokens"] for s in batch],
            truncation=True,
            max_length=512,
            padding=True,
            is_split_into_words=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        preds = logits.argmax(-1).cpu().numpy()

        for j, seq in enumerate(batch):
            word_ids = enc.word_ids(batch_index=j)
            tokens = seq["tokens"]
            positions = seq["positions"]
            pred_labels = ["O"] * len(tokens)
            for ti, wid in enumerate(word_ids):
                if wid is not None and wid < len(pred_labels):
                    current = pred_labels[wid]
                    new = ID2LABEL.get(preds[j][ti], "O")
                    if current == "O" and new != "O":
                        pred_labels[wid] = new
            ents = bio_to_entities(tokens, positions, pred_labels, seq["location"])
            ner_preds.setdefault(seq["doc_id"], []).extend(ents)

    return ner_preds


def run_pipeline(args) -> None:
    print(f"[BERT NER] Model: {args.model}")
    train_docs = load_train()
    dev_docs = load_split("dev")
    train_seqs = build_ner_dataset(train_docs)
    dev_seqs = build_ner_dataset(dev_docs)
    print(f"  train={len(train_seqs)} seqs, dev={len(dev_seqs)} seqs")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = train_bert_ner(
        args.model, train_seqs, dev_seqs,
        epochs=args.epochs, batch_size=args.batch_size,
    )

    ner_preds = predict_ner(model, tokenizer, dev_seqs)
    out = predictions_to_output_json(ner_preds, {})
    safe_name = args.model.replace("/", "_")
    out_path = OUTPUT_DIR / f"bert_ner_{safe_name}_dev.json"
    save_predictions(out, out_path)
    print(f"  Predictions → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BERT for NER")
    parser.add_argument("--model", default="dmis-lab/biosyn-sapbert-bc2gn",
                        choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_pipeline(args)
