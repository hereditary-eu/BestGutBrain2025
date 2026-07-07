# %% [markdown]
# # paper_33 Results Analysis — CRF + BiomedBERT
#
# Full replication of notebooks2/ner_evaluation.py and notebooks2/re_evaluation.py
# analyses, adapted for paper_33 prediction files.
#
# Run from /home/knife/git/OtherMethods/paper_33/ directory.

# %%
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import jensenshannon

sns.set_theme(style="whitegrid", font_scale=1.15)

PAPER33_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT    = PAPER33_ROOT.parent
sys.path.insert(0, str(PAPER33_ROOT / "src"))

OUT_DIR    = PAPER33_ROOT / "analysis" / "figures"
TABLES_DIR = PAPER33_ROOT / "analysis" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

DEV_GOLD_PATH = REPO_ROOT / "data" / "Annotations" / "Dev" / "json_format" / "dev.json"
PRED_DIR      = PAPER33_ROOT / "output"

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


def save_tex(df, fname, **kwargs):
    kwargs.setdefault("float_format", "%.3f")
    kwargs.setdefault("na_rep", "—")
    df.to_latex(TABLES_DIR / fname, **kwargs)


def _model_short_name(stem: str) -> str:
    if stem.startswith("crf_ner_dev_"):
        rest = stem[len("crf_ner_dev_"):]
        parts = {}
        for tok in rest.split("_"):
            if tok.startswith("c1"):
                parts["c1"] = tok[2:]
            elif tok.startswith("c2"):
                parts["c2"] = tok[2:]
        return f"CRF c1={parts.get('c1','?')} c2={parts.get('c2','?')}"
    if stem.startswith("bert_ner_"):
        rest = stem[len("bert_ner_"):]
        rest = rest.replace("_dev", "").replace("dmis-lab_", "").replace("microsoft_", "")
        rest = rest.replace("BiomedNLP-", "").replace("-uncased-abstract", "").replace("-uncased", "")
        return f"BERT {rest}"
    return stem


# %% [markdown]
# ## 1. Load data

# %%
with open(DEV_GOLD_PATH) as f:
    dev_gold = json.load(f)

ner_preds = {}
for p in sorted(PRED_DIR.glob("crf_ner_dev_*.json")) + sorted(PRED_DIR.glob("bert_ner_*.json")):
    with open(p) as f:
        ner_preds[p.stem] = json.load(f)

re_preds = {}
for p in sorted(PRED_DIR.glob("biomedbert_re_*.json")):
    with open(p) as f:
        re_preds[p.stem] = json.load(f)

print(f"Dev gold documents : {len(dev_gold)}")
print(f"NER prediction files ({len(ner_preds)}): {list(ner_preds)}")
print(f"RE  prediction files ({len(re_preds)}): {list(re_preds)}")

if not ner_preds:
    print("No NER prediction files found in output/. Run run.sh first.")
    sys.exit(0)


# %% [markdown]
# ## 2. Evaluation functions

# %%
def entity_metrics(gold_data: dict, pred_data: dict):
    tp_total = fp_total = fn_total = 0
    label_tp = Counter(); label_fp = Counter(); label_fn = Counter()
    label_confusion = Counter()
    per_doc_rows = []

    for pmid, gold_doc in gold_data.items():
        gold_entities = gold_doc["entities"]
        pred_entities = pred_data.get(pmid, {}).get("entities", [])

        gold_set   = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in gold_entities}
        pred_set   = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in pred_entities}
        gold_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"] for e in gold_entities}
        pred_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"] for e in pred_entities}

        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        tp_total += tp; fp_total += fp; fn_total += fn

        for (s, e, loc, lbl) in gold_set & pred_set:  label_tp[lbl] += 1
        for (s, e, loc, lbl) in pred_set - gold_set:  label_fp[lbl] += 1
        for (s, e, loc, lbl) in gold_set - pred_set:  label_fn[lbl] += 1

        for span_key in set(gold_spans) & set(pred_spans):
            g_lbl = gold_spans[span_key]; p_lbl = pred_spans[span_key]
            if g_lbl != p_lbl:
                label_confusion[(g_lbl, p_lbl)] += 1

        prec = tp / (tp + fp + 1e-10); rec = tp / (tp + fn + 1e-10)
        f1   = 2 * prec * rec / (prec + rec + 1e-10)
        per_doc_rows.append({"pmid": pmid, "gold": len(gold_set), "pred": len(pred_set),
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": prec, "recall": rec, "f1": f1})

    micro_p  = tp_total / (tp_total + fp_total + 1e-10)
    micro_r  = tp_total / (tp_total + fn_total + 1e-10)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-10)

    per_label = pd.DataFrame([
        {"label": lbl,
         "tp": label_tp.get(lbl, 0), "fp": label_fp.get(lbl, 0), "fn": label_fn.get(lbl, 0),
         "gold": label_tp.get(lbl, 0) + label_fn.get(lbl, 0),
         "pred": label_tp.get(lbl, 0) + label_fp.get(lbl, 0),
         "precision": label_tp.get(lbl, 0) / (label_tp.get(lbl, 0) + label_fp.get(lbl, 0) + 1e-10),
         "recall":    label_tp.get(lbl, 0) / (label_tp.get(lbl, 0) + label_fn.get(lbl, 0) + 1e-10),
         "f1": (2 * label_tp.get(lbl, 0)) / (2 * label_tp.get(lbl, 0) + label_fp.get(lbl, 0) + label_fn.get(lbl, 0) + 1e-10)}
        for lbl in ENTITY_LABELS
    ])
    return {
        "overall": {"precision": micro_p, "recall": micro_r, "f1": micro_f1,
                    "tp": tp_total, "fp": fp_total, "fn": fn_total},
        "per_label": per_label,
        "per_doc": pd.DataFrame(per_doc_rows),
        "label_confusion": label_confusion,
    }


def compute_622_metrics(gold_data: dict, pred_data: dict):
    gold_sets = {
        pmid: set((r["subject_label"], r["predicate"], r["object_label"])
                  for r in doc["ternary_tag_based_relations"])
        for pmid, doc in gold_data.items()
    }
    pred_sets = {
        pmid: set((r["subject_label"], r["predicate"], r["object_label"])
                  for r in doc.get("ternary_tag_based_relations", []))
        for pmid, doc in pred_data.items()
    }

    tp_triples = Counter(); fp_triples = Counter(); fn_triples = Counter()
    per_doc_rows = []

    for pmid in gold_data:
        g = gold_sets.get(pmid, set()); p = pred_sets.get(pmid, set())
        for t in g & p: tp_triples[t] += 1
        for t in p - g: fp_triples[t] += 1
        for t in g - p: fn_triples[t] += 1
        tp = len(g & p); fp = len(p - g); fn = len(g - p)
        prec = tp / (tp + fp + 1e-10); rec = tp / (tp + fn + 1e-10)
        f1   = 2 * prec * rec / (prec + rec + 1e-10)
        per_doc_rows.append({"pmid": pmid, "gold": len(g), "pred": len(p),
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": prec, "recall": rec, "f1": f1,
                              "fp_list": sorted(p - g), "fn_list": sorted(g - p)})

    total_tp = sum(tp_triples.values()); total_fp = sum(fp_triples.values()); total_fn = sum(fn_triples.values())
    micro_p  = total_tp / (total_tp + total_fp + 1e-10)
    micro_r  = total_tp / (total_tp + total_fn + 1e-10)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-10)

    pred_tp = Counter(); pred_fp = Counter(); pred_fn = Counter()
    for (s, r, o), c in tp_triples.items(): pred_tp[r] += c
    for (s, r, o), c in fp_triples.items(): pred_fp[r] += c
    for (s, r, o), c in fn_triples.items(): pred_fn[r] += c
    pred_agg_rows = []
    for r in sorted(set(pred_tp) | set(pred_fp) | set(pred_fn)):
        tp_ = pred_tp[r]; fp_ = pred_fp[r]; fn_ = pred_fn[r]
        p_ = tp_ / (tp_ + fp_ + 1e-10); r_ = tp_ / (tp_ + fn_ + 1e-10)
        f1_ = 2 * p_ * r_ / (p_ + r_ + 1e-10)
        pred_agg_rows.append({"predicate": r, "tp": tp_, "fp": fp_, "fn": fn_,
                               "gold": tp_ + fn_, "precision": p_, "recall": r_, "f1": f1_})
    per_predicate = pd.DataFrame(pred_agg_rows).sort_values("f1", ascending=False) if pred_agg_rows else pd.DataFrame(columns=["predicate","tp","fp","fn","gold","precision","recall","f1"])

    all_gold = set().union(*gold_sets.values())
    per_triple_rows = []
    for triple in sorted(all_gold):
        tp_ = tp_triples[triple]; fp_ = fp_triples[triple]; fn_ = fn_triples[triple]
        p_ = tp_ / (tp_ + fp_ + 1e-10); r_ = tp_ / (tp_ + fn_ + 1e-10)
        f1_ = 2 * p_ * r_ / (p_ + r_ + 1e-10)
        per_triple_rows.append({"triple": triple, "subj": triple[0], "pred": triple[1], "obj": triple[2],
                                 "tp": tp_, "fp": fp_, "fn": fn_, "gold": tp_ + fn_,
                                 "precision": p_, "recall": r_, "f1": f1_})
    per_triple = pd.DataFrame(per_triple_rows)

    return {
        "overall": {"precision": micro_p, "recall": micro_r, "f1": micro_f1,
                    "tp": total_tp, "fp": total_fp, "fn": total_fn},
        "per_predicate": per_predicate,
        "per_triple": per_triple,
        "per_doc": pd.DataFrame(per_doc_rows),
        "tp_triples": tp_triples, "fp_triples": fp_triples, "fn_triples": fn_triples,
    }


def decompose_errors(gold_data, pred_data):
    gold_sets = {
        pmid: set((r["subject_label"], r["predicate"], r["object_label"])
                  for r in doc["ternary_tag_based_relations"])
        for pmid, doc in gold_data.items()
    }
    pred_sets = {
        pmid: set((r["subject_label"], r["predicate"], r["object_label"])
                  for r in doc.get("ternary_tag_based_relations", []))
        for pmid, doc in pred_data.items()
    }
    fn_rows = []; fp_rows = []
    for pmid in gold_data:
        g = gold_sets.get(pmid, set()); p = pred_sets.get(pmid, set())
        pred_subjs = {t[0] for t in p}; pred_objs = {t[2] for t in p}
        gold_subjs = {t[0] for t in g}; gold_objs  = {t[2] for t in g}
        for (A, r, B) in g - p:
            fn_rows.append({
                "pmid": pmid, "subj": A, "pred": r, "obj": B,
                "wrong_predicate":  any(t[0] == A and t[2] == B for t in p),
                "wrong_subject":    any(t[1] == r and t[2] == B for t in p),
                "wrong_object":     any(t[0] == A and t[1] == r for t in p),
                "subject_not_seen": A not in pred_subjs,
                "object_not_seen":  B not in pred_objs,
            })
            fn_rows[-1]["missed_relation"] = not any(fn_rows[-1][k] for k in
                ["wrong_predicate", "wrong_subject", "wrong_object", "subject_not_seen", "object_not_seen"])
        for (A, r, B) in p - g:
            fp_rows.append({
                "pmid": pmid, "subj": A, "pred": r, "obj": B,
                "wrong_predicate":     any(t[0] == A and t[2] == B for t in g),
                "wrong_subject":       any(t[1] == r and t[2] == B for t in g),
                "wrong_object":        any(t[0] == A and t[1] == r for t in g),
                "subject_not_in_gold": A not in gold_subjs,
                "object_not_in_gold":  B not in gold_objs,
            })
            fp_rows[-1]["hallucinated"] = not any(fp_rows[-1][k] for k in
                ["wrong_predicate", "wrong_subject", "wrong_object", "subject_not_in_gold", "object_not_in_gold"])
    return pd.DataFrame(fn_rows) if fn_rows else pd.DataFrame(), pd.DataFrame(fp_rows) if fp_rows else pd.DataFrame()


def build_predicate_confusion(gold_data, pred_data):
    conf = defaultdict(lambda: defaultdict(int))
    for pmid, gold_doc in gold_data.items():
        pred_rels = pred_data.get(pmid, {}).get("ternary_tag_based_relations", [])
        pred_set  = {(r["subject_label"], r["predicate"], r["object_label"]) for r in pred_rels}
        for gold_rel in gold_doc["ternary_tag_based_relations"]:
            A, r_g, B = gold_rel["subject_label"], gold_rel["predicate"], gold_rel["object_label"]
            if (A, r_g, B) in pred_set:
                conf[r_g][r_g] += 1
            else:
                alternatives = [r["predicate"] for r in pred_rels
                                if r["subject_label"] == A and r["object_label"] == B]
                conf[r_g][alternatives[0] if alternatives else "no link"] += 1
    return conf


# %% [markdown]
# ## 3. NER — Compute metrics for all models

# %%
ner_results = {}
for name, preds in ner_preds.items():
    ner_results[name] = entity_metrics(dev_gold, preds)

ner_rows = []
for name, res in ner_results.items():
    ov = res["overall"]
    ner_rows.append({"model": name, "label": _model_short_name(name),
                     "precision": ov["precision"], "recall": ov["recall"], "f1": ov["f1"],
                     "tp": ov["tp"], "fp": ov["fp"], "fn": ov["fn"]})

ner_summary = pd.DataFrame(ner_rows).sort_values("f1", ascending=False).reset_index(drop=True)
print("NER — Overall P / R / F1:")
print(ner_summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4).to_string(index=False))
save_tex(ner_summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4), "ner_model_summary.tex", index=False)

best_ner_name  = ner_summary.iloc[0]["model"]
best_ner_label = ner_summary.iloc[0]["label"]
print(f"\nBest NER model: {best_ner_label}")


# %% [markdown]
# ## 4. NER — Model comparison bar chart (P / R / F1)

# %%
fig, ax = plt.subplots(figsize=(max(10, len(ner_summary) * 2.5), 6))
x = np.arange(len(ner_summary)); w = 0.25
labels_short = ner_summary["label"].tolist()
ax.bar(x - w, ner_summary["precision"], w, label="Precision", color="#4575b4")
ax.bar(x,     ner_summary["recall"],    w, label="Recall",    color="#74add1")
bars_f = ax.bar(x + w, ner_summary["f1"], w, label="F1", color="#fdae61", edgecolor="black", linewidth=0.7)
for bar in bars_f:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(labels_short, rotation=30, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title("NER — Per-model Precision / Recall / F1")
ax.legend(); plt.tight_layout()
fig.savefig(OUT_DIR / "ner_model_comparison.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_model_comparison.pdf")


# %% [markdown]
# ## 5. NER — Per-label F1: best model vs others

# %%
best_pl = ner_results[best_ner_name]["per_label"].set_index("label")

if len(ner_results) > 1:
    second_name  = ner_summary.iloc[1]["model"]
    second_label = ner_summary.iloc[1]["label"]
    second_pl    = ner_results[second_name]["per_label"].set_index("label")
    label_compare = pd.DataFrame({
        "gold":        best_pl["gold"],
        "best_f1":     best_pl["f1"],
        "second_f1":   second_pl["f1"],
    }).reset_index()
    label_compare["delta"] = label_compare["best_f1"] - label_compare["second_f1"]
    label_compare = label_compare.set_index("label").reindex(ENTITY_LABELS).reset_index()

    print(f"\nPer-label F1 — {best_ner_label} vs {second_label}:")
    print(label_compare[["label", "gold", "best_f1", "second_f1", "delta"]].round(3).to_string(index=False))
    save_tex(label_compare[["label", "gold", "best_f1", "second_f1", "delta"]].round(3), "ner_per_label_f1.tex", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(len(label_compare)); w = 0.38
    axes[0].bar(x - w/2, label_compare["best_f1"],   w, label=best_ner_label,  color="#4575b4")
    axes[0].bar(x + w/2, label_compare["second_f1"], w, label=second_label,    color="#fdae61")
    axes[0].set_xticks(x); axes[0].set_xticklabels(ENTITY_LABELS, rotation=45, ha="right", fontsize=9)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("F1")
    axes[0].set_title("Per-label F1: best vs second model"); axes[0].legend()

    colors = ["#d73027" if d < 0 else "#4575b4" for d in label_compare["delta"]]
    axes[1].barh(label_compare["label"], label_compare["delta"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Best F1 − Second F1"); axes[1].set_title("Per-label gain: best vs second")
    plt.suptitle("NER — Per-label F1 comparison", y=1.01); plt.tight_layout()
    fig.savefig(OUT_DIR / "ner_per_label_f1.pdf", bbox_inches="tight"); plt.close()
    print("Saved: ner_per_label_f1.pdf")


# %% [markdown]
# ## 6. NER — Per-label heatmap (all models)

# %%
label_f1_matrix = pd.DataFrame(
    {_model_short_name(name): res["per_label"].set_index("label")["f1"]
     for name, res in ner_results.items()}
).reindex(ENTITY_LABELS)

fig, ax = plt.subplots(figsize=(max(10, len(label_f1_matrix.columns) * 1.8), 8))
sns.heatmap(label_f1_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.3, ax=ax, vmin=0, vmax=1, cbar_kws={"label": "F1"})
ax.set_xlabel("Model"); ax.set_ylabel("Entity label")
ax.set_title("NER — F1 per label × model"); ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
fig.savefig(OUT_DIR / "ner_label_model_heatmap.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_label_model_heatmap.pdf")


# %% [markdown]
# ## 6b. NER — P / R / F1 per label × model (failure type analysis)

# %%
p_mat = pd.DataFrame({_model_short_name(n): res["per_label"].set_index("label")["precision"]
                       for n, res in ner_results.items()}).reindex(ENTITY_LABELS)
r_mat = pd.DataFrame({_model_short_name(n): res["per_label"].set_index("label")["recall"]
                       for n, res in ner_results.items()}).reindex(ENTITY_LABELS)
f_mat = pd.DataFrame({_model_short_name(n): res["per_label"].set_index("label")["f1"]
                       for n, res in ner_results.items()}).reindex(ENTITY_LABELS)

ncols_ner = len(ner_results)
fig, axes = plt.subplots(1, 3, figsize=(max(18, ncols_ner * 3 + 6), 9))
for ax, mat, title in zip(axes, [p_mat, r_mat, f_mat], ["Precision", "Recall", "F1"]):
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=0.3, ax=ax,
                vmin=0, vmax=1, cbar=False)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
plt.suptitle("NER — Precision / Recall / F1 per entity label × model", fontsize=13)
plt.tight_layout()
fig.savefig(OUT_DIR / "ner_label_prf_heatmap.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_label_prf_heatmap.pdf")

prf_rows = []
for n, res in ner_results.items():
    pl = res["per_label"].set_index("label").reindex(ENTITY_LABELS)
    for lbl in ENTITY_LABELS:
        prf_rows.append({"model": _model_short_name(n), "label": lbl,
                          "tp": int(pl.loc[lbl, "tp"]), "fp": int(pl.loc[lbl, "fp"]),
                          "fn": int(pl.loc[lbl, "fn"]),
                          "precision": pl.loc[lbl, "precision"],
                          "recall":    pl.loc[lbl, "recall"],
                          "f1":        pl.loc[lbl, "f1"]})
save_tex(pd.DataFrame(prf_rows).round(3), "ner_label_prf_all_models.tex", index=False)
print("Saved table: ner_label_prf_all_models.tex")


# %% [markdown]
# ## 7. NER — P / R / F1 per label (best model)

# %%
ens_pl = ner_results[best_ner_name]["per_label"].set_index("label").reindex(ENTITY_LABELS).reset_index()

fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(ens_pl)); w = 0.25
ax.bar(x - w, ens_pl["precision"], w, label="Precision", color="#4575b4")
ax.bar(x,     ens_pl["recall"],    w, label="Recall",    color="#74add1")
ax.bar(x + w, ens_pl["f1"],        w, label="F1",        color="#fdae61", edgecolor="black", linewidth=0.5)
for i, (_, row) in enumerate(ens_pl.iterrows()):
    ax.text(i - 0.01, 0.02, f"n={int(row['gold'])}", ha="center", fontsize=7, color="black", rotation=90)
ax.set_xticks(x); ax.set_xticklabels(ens_pl["label"], rotation=45, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title(f"NER — P / R / F1 per entity label ({best_ner_label})")
ax.legend(); plt.tight_layout()
fig.savefig(OUT_DIR / "ner_best_model_per_label_prf.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_best_model_per_label_prf.pdf")


# %% [markdown]
# ## 8. NER — Full entity confusion matrix (best model)

# %%
ROW_LABELS    = ENTITY_LABELS + ["not existing"]
COL_LABELS_CM = ENTITY_LABELS + ["not predicted"]
full_conf = pd.DataFrame(0, index=ROW_LABELS, columns=COL_LABELS_CM)

best_preds = ner_preds[best_ner_name]
for pmid, gold_doc in dev_gold.items():
    gold_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"] for e in gold_doc["entities"]}
    pred_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"]
                  for e in best_preds.get(pmid, {}).get("entities", [])}
    for span_key, g_lbl in gold_spans.items():
        if span_key in pred_spans:
            full_conf.loc[g_lbl, pred_spans[span_key]] += 1
        else:
            full_conf.loc[g_lbl, "not predicted"] += 1
    for span_key, p_lbl in pred_spans.items():
        if span_key not in gold_spans:
            full_conf.loc["not existing", p_lbl] += 1

print(f"\nConfusion matrix ({best_ner_label}):")
print(f"  Gold entities      : {full_conf.loc[ENTITY_LABELS].values.sum()}")
print(f"  Spurious preds     : {int(full_conf.loc['not existing'].sum())}")
print(f"  TP (diagonal sum)  : {sum(full_conf.loc[l, l] for l in ENTITY_LABELS)}")
print(f"  Label confusions   : {int(full_conf.loc[ENTITY_LABELS, ENTITY_LABELS].values.sum()) - sum(full_conf.loc[l, l] for l in ENTITY_LABELS)}")
print(f"  Missed spans       : {int(full_conf['not predicted'].sum())}")

annot = pd.DataFrame("", index=ROW_LABELS, columns=COL_LABELS_CM)
for r in ROW_LABELS:
    for c in COL_LABELS_CM:
        v = full_conf.loc[r, c]
        if v > 0:
            annot.loc[r, c] = f"{v}{'*' if r == c else ''}"

fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(full_conf, annot=annot, fmt="s", cmap="Blues",
            linewidths=0.5, ax=ax, vmin=0, cbar_kws={"label": "entity count"})
for i, lbl in enumerate(ROW_LABELS):
    if lbl in COL_LABELS_CM:
        j = COL_LABELS_CM.index(lbl)
        ax.add_patch(mpatches.Rectangle((j, i), 1, 1, fill=True, color="#4dac26", alpha=0.35, zorder=2))
n_lbl = len(ENTITY_LABELS)
for j in range(len(COL_LABELS_CM) - 1):
    ax.add_patch(mpatches.Rectangle((j, n_lbl), 1, 1, fill=True, color="#d62728", alpha=0.18, zorder=2))
for i in range(len(ROW_LABELS) - 1):
    ax.add_patch(mpatches.Rectangle((n_lbl, i), 1, 1, fill=True, color="#d62728", alpha=0.18, zorder=2))
ax.set_title(f"NER — Full entity confusion matrix ({best_ner_label})\n"
             "Green diagonal = TP  |  Blue off-diagonal = label confusion  |  "
             "Red column = missed (FN)  |  Red row = spurious (FP)\n* marks true-positive cells", fontsize=10)
ax.set_xlabel("Predicted label", fontsize=11); ax.set_ylabel("Gold label", fontsize=11)
ax.tick_params(axis="x", rotation=45, labelsize=9); ax.tick_params(axis="y", rotation=0, labelsize=9)
plt.tight_layout()
fig.savefig(OUT_DIR / "ner_label_confusion.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_label_confusion.pdf")


# %% [markdown]
# ## 9. NER — Per-document F1 distribution

# %%
per_doc_ner = ner_results[best_ner_name]["per_doc"]
print(f"\nPer-document statistics ({best_ner_label}):")
print(f"  Mean F1   : {per_doc_ner['f1'].mean():.4f}")
print(f"  Median F1 : {per_doc_ner['f1'].median():.4f}")
print(f"  Docs F1=1 : {(per_doc_ner['f1'] >= 0.999).sum()}")
print(f"  Docs F1=0 : {(per_doc_ner['f1'] == 0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(per_doc_ner["f1"], bins=20, color="steelblue", edgecolor="white")
axes[0].axvline(per_doc_ner["f1"].mean(), color="red", linewidth=1.5, linestyle="--",
                label=f"mean={per_doc_ner['f1'].mean():.3f}")
axes[0].set_xlabel("F1"); axes[0].set_ylabel("Documents")
axes[0].set_title("Per-document F1 distribution"); axes[0].legend()

axes[1].scatter(per_doc_ner["gold"], per_doc_ner["f1"], alpha=0.7,
                c=per_doc_ner["f1"], cmap="RdYlGn", edgecolors="grey", s=50)
axes[1].set_xlabel("Gold entities in document"); axes[1].set_ylabel("F1")
axes[1].set_title("F1 vs number of gold entities")
plt.suptitle(f"NER — Per-document metrics ({best_ner_label})")
plt.tight_layout()
fig.savefig(OUT_DIR / "ner_per_doc_f1.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_per_doc_f1.pdf")

print("\nWorst 5 documents:")
for _, row in per_doc_ner.sort_values("f1").head(5).iterrows():
    meta = dev_gold[row["pmid"]]["metadata"]
    print(f"  PMID {row['pmid']}  F1={row['f1']:.3f}  gold={int(row['gold'])}  pred={int(row['pred'])}  "
          f"TP={int(row['tp'])} FP={int(row['fp'])} FN={int(row['fn'])}")
    print(f"    {meta.get('title','')[:90]}")


# %% [markdown]
# ## 10. NER — Entities per document: gold vs best model

# %%
gold_counts = [len(v["entities"]) for v in dev_gold.values()]
pred_counts = [len(best_preds.get(pmid, {}).get("entities", [])) for pmid in dev_gold]

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(gold_counts, pred_counts, alpha=0.7, c="steelblue", edgecolors="grey", s=50)
ax.plot([0, max(gold_counts)], [0, max(gold_counts)], "k--", linewidth=0.8, label="perfect")
ax.set_xlabel("Gold entities"); ax.set_ylabel(f"Predicted entities ({best_ner_label})")
ax.set_title("NER — Entities per document: gold vs prediction"); ax.legend()
plt.tight_layout()
fig.savefig(OUT_DIR / "ner_entities_per_doc_scatter.pdf", bbox_inches="tight"); plt.close()
print("Saved: ner_entities_per_doc_scatter.pdf")
print(f"\nGold mean entities/doc  : {np.mean(gold_counts):.2f}")
print(f"Best model mean pred/doc: {np.mean(pred_counts):.2f}")


# %% [markdown]
# ## 11. RE — Compute metrics for all models

# %%
if not re_preds:
    print("\nNo RE prediction files found in output/. Run run.sh (without --skip-re) first.")
else:
    re_results = {}
    for name, preds in re_preds.items():
        re_results[name] = compute_622_metrics(dev_gold, preds)

    re_rows = []
    for name, res in re_results.items():
        ov = res["overall"]
        re_rows.append({"model": name, "label": name.replace("biomedbert_re_", "RE ").replace("_dev", ""),
                        "precision": ov["precision"], "recall": ov["recall"], "f1": ov["f1"],
                        "tp": ov["tp"], "fp": ov["fp"], "fn": ov["fn"]})

    re_summary = pd.DataFrame(re_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    print("\nRE — Overall P / R / F1:")
    print(re_summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4).to_string(index=False))
    save_tex(re_summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4), "re_model_summary.tex", index=False)

    best_re_name  = re_summary.iloc[0]["model"]
    best_re_label = re_summary.iloc[0]["label"]


# %% [markdown]
# ## 12. RE — Model comparison bar chart

# %%
    fig, ax = plt.subplots(figsize=(max(8, len(re_summary) * 2.5), 5))
    x = np.arange(len(re_summary)); w = 0.25
    ax.bar(x - w, re_summary["precision"], w, label="Precision", color="#4575b4")
    ax.bar(x,     re_summary["recall"],    w, label="Recall",    color="#74add1")
    bars = ax.bar(x + w, re_summary["f1"], w, label="F1", color="#fdae61", edgecolor="black", linewidth=0.7)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(re_summary["label"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("RE — Per-model Precision / Recall / F1"); ax.legend()
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_model_comparison.pdf", bbox_inches="tight"); plt.close()
    print("Saved: re_model_comparison.pdf")


# %% [markdown]
# ## 13. RE — Per-predicate metrics (best model)

# %%
    ens_pp = re_results[best_re_name]["per_predicate"].copy()
    seen_preds = set(ens_pp["predicate"]) if not ens_pp.empty else set()
    for r in RELATION_LABELS:
        if r not in seen_preds:
            ens_pp = pd.concat([ens_pp, pd.DataFrame([{
                "predicate": r, "tp": 0, "fp": 0, "fn": 0,
                "gold": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0
            }])], ignore_index=True)
    ens_pp = ens_pp.set_index("predicate").reindex(RELATION_LABELS).reset_index().fillna(0)
    ens_pp[["tp", "fp", "fn", "gold"]] = ens_pp[["tp", "fp", "fn", "gold"]].astype(int)
    print(f"\nPer-predicate metrics ({best_re_label}):")
    print(ens_pp[["predicate", "gold", "tp", "fp", "fn", "precision", "recall", "f1"]].round(3).to_string(index=False))
    save_tex(ens_pp[["predicate", "gold", "tp", "fp", "fn", "precision", "recall", "f1"]].round(3),
             "re_predicate_metrics.tex", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(ens_pp)); w = 0.25
    axes[0].barh(x - w, ens_pp["precision"], w, label="Precision", color="#4575b4")
    axes[0].barh(x,     ens_pp["recall"],    w, label="Recall",    color="#74add1")
    axes[0].barh(x + w, ens_pp["f1"],        w, label="F1",        color="#fdae61", edgecolor="black", linewidth=0.5)
    axes[0].set_yticks(x); axes[0].set_yticklabels(ens_pp["predicate"], fontsize=9)
    axes[0].set_xlim(0, 1.1); axes[0].set_xlabel("Score")
    axes[0].set_title("Predicate P / R / F1"); axes[0].legend()

    colors = plt.cm.RdYlGn(ens_pp["f1"].values)
    bars_re = axes[1].barh(ens_pp["predicate"], ens_pp["f1"], color=colors)
    for bar, gold, fp_, fn_ in zip(bars_re, ens_pp["gold"], ens_pp["fp"], ens_pp["fn"]):
        axes[1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"gold={gold}  FP={fp_}  FN={fn_}", va="center", fontsize=7)
    axes[1].set_xlim(0, 1.5); axes[1].set_xlabel("F1")
    axes[1].set_title("Predicate F1 with error counts")
    plt.suptitle(f"RE — Per-predicate metrics ({best_re_label})")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_predicate_metrics.pdf", bbox_inches="tight"); plt.close()
    print("Saved: re_predicate_metrics.pdf")


# %% [markdown]
# ## 14. RE — Per-predicate F1 heatmap (all models)

# %%
    if len(re_results) > 1:
        pred_f1_matrix = {}
        for name, res in re_results.items():
            label = name.replace("biomedbert_re_", "RE ").replace("_dev", "")
            pp = res["per_predicate"].set_index("predicate")["f1"] if not res["per_predicate"].empty else pd.Series(dtype=float)
            pred_f1_matrix[label] = {r: pp.get(r, 0.0) for r in RELATION_LABELS}
        heatmap_df = pd.DataFrame(pred_f1_matrix, index=RELATION_LABELS)
        fig, ax = plt.subplots(figsize=(max(10, len(heatmap_df.columns) * 2), 8))
        sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap="RdYlGn",
                    linewidths=0.3, ax=ax, vmin=0, vmax=1)
        ax.set_xlabel("Model"); ax.set_ylabel("Predicate")
        ax.set_title("RE — F1 per predicate × model"); ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        fig.savefig(OUT_DIR / "re_predicate_model_heatmap.pdf", bbox_inches="tight"); plt.close()
        print("Saved: re_predicate_model_heatmap.pdf")


# %% [markdown]
# ## 14b. RE — P / R / F1 per predicate × model (failure type analysis)

# %%
    re_p_cols = {}; re_r_cols = {}; re_f_cols = {}
    for n, res in re_results.items():
        lbl = n.replace("biomedbert_re_", "RE ").replace("_dev", "")
        pp_idx = res["per_predicate"].set_index("predicate") if not res["per_predicate"].empty else pd.DataFrame()
        re_p_cols[lbl] = {r: float(pp_idx.loc[r, "precision"]) if r in pp_idx.index else 0.0 for r in RELATION_LABELS}
        re_r_cols[lbl] = {r: float(pp_idx.loc[r, "recall"])    if r in pp_idx.index else 0.0 for r in RELATION_LABELS}
        re_f_cols[lbl] = {r: float(pp_idx.loc[r, "f1"])        if r in pp_idx.index else 0.0 for r in RELATION_LABELS}

    re_p_df = pd.DataFrame(re_p_cols, index=RELATION_LABELS)
    re_r_df = pd.DataFrame(re_r_cols, index=RELATION_LABELS)
    re_f_df = pd.DataFrame(re_f_cols, index=RELATION_LABELS)

    ncols_re = len(re_results)
    fig, axes = plt.subplots(1, 3, figsize=(max(18, ncols_re * 3 + 6), 10))
    for ax, mat, title in zip(axes, [re_p_df, re_r_df, re_f_df], ["Precision", "Recall", "F1"]):
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=0.3, ax=ax,
                    vmin=0, vmax=1, cbar=False)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", rotation=45, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)
    plt.suptitle("RE — Precision / Recall / F1 per predicate × model", fontsize=13)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_predicate_prf_heatmap.pdf", bbox_inches="tight"); plt.close()
    print("Saved: re_predicate_prf_heatmap.pdf")

    re_prf_rows = []
    for n, res in re_results.items():
        lbl = n.replace("biomedbert_re_", "RE ").replace("_dev", "")
        pp_idx = res["per_predicate"].set_index("predicate") if not res["per_predicate"].empty else pd.DataFrame()
        for r in RELATION_LABELS:
            if r in pp_idx.index:
                row = pp_idx.loc[r]
                re_prf_rows.append({"model": lbl, "predicate": r,
                                    "tp": int(row["tp"]), "fp": int(row["fp"]), "fn": int(row["fn"]),
                                    "precision": float(row["precision"]),
                                    "recall":    float(row["recall"]),
                                    "f1":        float(row["f1"])})
            else:
                gold_cnt = sum(len([t for t in doc["ternary_tag_based_relations"] if t["predicate"] == r])
                               for doc in dev_gold.values())
                re_prf_rows.append({"model": lbl, "predicate": r,
                                    "tp": 0, "fp": 0, "fn": gold_cnt,
                                    "precision": 0.0, "recall": 0.0, "f1": 0.0})
    save_tex(pd.DataFrame(re_prf_rows).round(3), "re_predicate_prf_all_models.tex", index=False)
    print("Saved table: re_predicate_prf_all_models.tex")


# %% [markdown]
# ## 15. RE — Error decomposition FP/FN categories

# %%
    best_re_preds = re_preds[best_re_name]
    fn_decomp, fp_decomp = decompose_errors(dev_gold, best_re_preds)

    fn_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
               "subject_not_seen", "object_not_seen", "missed_relation"]
    fp_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
               "subject_not_in_gold", "object_not_in_gold", "hallucinated"]

    if not fn_decomp.empty:
        print(f"\nTotal FNs: {len(fn_decomp)}")
        print("FN error breakdown:")
        print(fn_decomp[[c for c in fn_cols if c in fn_decomp.columns]].sum().sort_values(ascending=False).to_string())
        save_tex(fn_decomp[[c for c in fn_cols if c in fn_decomp.columns]].sum()
                 .sort_values(ascending=False).to_frame("count"), "re_fn_decomposition.tex")

    if not fp_decomp.empty:
        print(f"\nTotal FPs: {len(fp_decomp)}")
        print("FP error breakdown:")
        print(fp_decomp[[c for c in fp_cols if c in fp_decomp.columns]].sum().sort_values(ascending=False).to_string())
        save_tex(fp_decomp[[c for c in fp_cols if c in fp_decomp.columns]].sum()
                 .sort_values(ascending=False).to_frame("count"), "re_fp_decomposition.tex")

    labels_fn = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
                 "subject\nnot seen", "object\nnot seen", "missed\nrelation"]
    labels_fp = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
                 "subject\nnot in gold", "object\nnot in gold", "hallucinated"]
    fn_vals = [fn_decomp[c].sum() if not fn_decomp.empty and c in fn_decomp.columns else 0 for c in fn_cols]
    fp_vals = [fp_decomp[c].sum() if not fp_decomp.empty and c in fp_decomp.columns else 0 for c in fp_cols]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(labels_fn, fn_vals, color="#1f77b4")
    axes[0].set_ylabel("Count (categories can overlap)"); axes[0].set_title("False Negatives — error component")
    axes[1].bar(labels_fp, fp_vals, color="#d62728")
    axes[1].set_ylabel("Count (categories can overlap)"); axes[1].set_title("False Positives — error component")
    plt.suptitle(f"RE — Error decomposition ({best_re_label})")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_error_decomposition.pdf", bbox_inches="tight"); plt.close()
    print("Saved: re_error_decomposition.pdf")


# %% [markdown]
# ## 16. RE — FP/FN stacked by predicate

# %%
    if not fn_decomp.empty and "pred" in fn_decomp.columns:
        fn_stack = fn_decomp.groupby("pred")[[c for c in fn_cols if c in fn_decomp.columns]].sum()
        fn_stack = fn_stack.reindex([r for r in RELATION_LABELS if r in fn_stack.index])
        fp_stack = fp_decomp.groupby("pred")[[c for c in fp_cols if c in fp_decomp.columns]].sum() if not fp_decomp.empty and "pred" in fp_decomp.columns else pd.DataFrame()
        if not fp_decomp.empty and "pred" in fp_decomp.columns:
            fp_stack = fp_stack.reindex([r for r in RELATION_LABELS if r in fp_stack.index])

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        if not fn_stack.empty:
            fn_stack.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab10", edgecolor="white", linewidth=0.5)
            axes[0].set_xlabel("Predicate"); axes[0].set_ylabel("FN count")
            axes[0].set_title("FN error type per predicate"); axes[0].legend(fontsize=8)
            axes[0].tick_params(axis="x", rotation=90)
        if not fp_stack.empty:
            fp_stack.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10", edgecolor="white", linewidth=0.5)
            axes[1].set_xlabel("Predicate"); axes[1].set_ylabel("FP count")
            axes[1].set_title("FP error type per predicate"); axes[1].legend(fontsize=8)
            axes[1].tick_params(axis="x", rotation=90)
        plt.suptitle("RE — FP/FN per predicate")
        plt.tight_layout()
        fig.savefig(OUT_DIR / "re_fn_fp_stacked_per_predicate.pdf", bbox_inches="tight"); plt.close()
        print("Saved: re_fn_fp_stacked_per_predicate.pdf")


# %% [markdown]
# ## 17. RE — Predicate confusion matrix

# %%
    conf = build_predicate_confusion(dev_gold, best_re_preds)
    COL_LABELS_RE = RELATION_LABELS + ["no link"]
    active_rows = [r for r in RELATION_LABELS if sum(conf[r].values()) > 0]
    active_cols = [c for c in COL_LABELS_RE if any(conf[r].get(c, 0) > 0 for r in active_rows)]
    if active_rows and active_cols:
        conf_matrix = pd.DataFrame(
            [[conf[r].get(c, 0) for c in active_cols] for r in active_rows],
            index=active_rows, columns=active_cols,
        )
        save_tex(conf_matrix, "re_predicate_confusion_matrix.tex")
        conf_norm = conf_matrix.div(conf_matrix.sum(axis=1), axis=0).fillna(0)
        save_tex(conf_norm.round(3), "re_predicate_confusion_matrix_norm.tex")

        fig, ax = plt.subplots(figsize=(max(12, len(active_cols) * 0.75), max(6, len(active_rows) * 0.6)))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", linewidths=0.3, ax=ax)
        ax.set_xlabel("Predicted predicate"); ax.set_ylabel("Gold predicate")
        ax.tick_params(axis="x", rotation=90)
        fig.suptitle(f"RE — Predicate confusion matrix ({best_re_label})\n'no link' = no (subj,obj) prediction found", fontsize=12)
        plt.tight_layout()
        fig.savefig(OUT_DIR / "re_predicate_confusion_matrix.pdf", bbox_inches="tight"); plt.close()
        print("Saved: re_predicate_confusion_matrix.pdf")


# %% [markdown]
# ## 18. RE — Per-document F1 distribution

# %%
    per_doc_re = re_results[best_re_name]["per_doc"]
    print(f"\nPer-document statistics ({best_re_label}):")
    print(f"  Mean F1   : {per_doc_re['f1'].mean():.4f}")
    print(f"  Median F1 : {per_doc_re['f1'].median():.4f}")
    print(f"  Docs F1=1 : {(per_doc_re['f1'] >= 0.999).sum()}")
    print(f"  Docs F1=0 : {(per_doc_re['f1'] == 0).sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].hist(per_doc_re["f1"], bins=20, color="steelblue", edgecolor="white")
    axes[0].axvline(per_doc_re["f1"].mean(), color="red", linewidth=1.5, linestyle="--",
                    label=f"mean={per_doc_re['f1'].mean():.3f}")
    axes[0].set_xlabel("F1"); axes[0].set_ylabel("Documents")
    axes[0].set_title("Per-document F1 distribution"); axes[0].legend()
    axes[1].scatter(per_doc_re["gold"], per_doc_re["f1"], alpha=0.7,
                    c=per_doc_re["f1"], cmap="RdYlGn", edgecolors="grey", s=50)
    axes[1].set_xlabel("Gold triples in document"); axes[1].set_ylabel("F1")
    axes[1].set_title("F1 vs number of gold triples")
    plt.suptitle(f"RE — Per-document metrics ({best_re_label})")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_per_doc_f1.pdf", bbox_inches="tight"); plt.close()
    print("Saved: re_per_doc_f1.pdf")

    print("\nWorst 5 documents:")
    for _, row in per_doc_re.sort_values("f1").head(5).iterrows():
        meta = dev_gold[row["pmid"]]["metadata"]
        print(f"  PMID {row['pmid']}  F1={row['f1']:.3f}  gold={int(row['gold'])}  pred={int(row['pred'])}  "
              f"TP={int(row['tp'])}  FP={int(row['fp'])}  FN={int(row['fn'])}")
        print(f"    {meta.get('title','')[:90]}")
        if row["fp_list"]:
            print("    FPs:", [f"{t[0]}–[{t[1]}]→{t[2]}" for t in row["fp_list"][:3]])
        if row["fn_list"]:
            print("    FNs:", [f"{t[0]}–[{t[1]}]→{t[2]}" for t in row["fn_list"][:3]])


# %% [markdown]
# ## 19. RE — NER error propagation (how many gold triples are covered by NER predictions)

# %%
    ner_for_re_path = PRED_DIR / "bert_ner_dmis-lab_biosyn-sapbert-bc2gn_dev.json"
    if not ner_for_re_path.exists():
        crf_files = list(PRED_DIR.glob("crf_ner_dev_*.json"))
        ner_for_re_path = crf_files[0] if crf_files else None

    if ner_for_re_path and ner_for_re_path.exists():
        with open(ner_for_re_path) as f:
            ner_ens = json.load(f)
        ner_label_present = {pmid: {e["label"] for e in doc.get("entities", [])} for pmid, doc in ner_ens.items()}

        total_gold = ner_covered = ner_missing_subj = ner_missing_obj = ner_missing_both = 0
        for pmid, gold_doc in dev_gold.items():
            ner_labels = ner_label_present.get(pmid, set())
            for rel in gold_doc["ternary_tag_based_relations"]:
                total_gold += 1
                subj_ok = rel["subject_label"] in ner_labels
                obj_ok  = rel["object_label"]  in ner_labels
                if   subj_ok and obj_ok:   ner_covered      += 1
                elif not subj_ok and not obj_ok: ner_missing_both += 1
                elif not subj_ok:          ner_missing_subj += 1
                else:                      ner_missing_obj  += 1

        print(f"\nNER error propagation into RE (total gold triples={total_gold}):")
        print(f"  Entity pair covered by NER  : {ner_covered}  ({100*ner_covered/total_gold:.1f}%)")
        print(f"  Subject label missing       : {ner_missing_subj}  ({100*ner_missing_subj/total_gold:.1f}%)")
        print(f"  Object label missing        : {ner_missing_obj}  ({100*ner_missing_obj/total_gold:.1f}%)")
        print(f"  Both labels missing         : {ner_missing_both}  ({100*ner_missing_both/total_gold:.1f}%)")

        fig, ax = plt.subplots(figsize=(7, 4))
        labels_ner = ["NER covered", "subject\nmissing", "object\nmissing", "both\nmissing"]
        values_ner = [ner_covered, ner_missing_subj, ner_missing_obj, ner_missing_both]
        colors_ner = ["#4dac26", "#d62728", "#fdae61", "#8b0000"]
        bars_ner = ax.bar(labels_ner, values_ner, color=colors_ner)
        for bar in bars_ner:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("Gold triples")
        ax.set_title(f"NER coverage of gold RE entity pairs (n={total_gold})")
        plt.tight_layout()
        fig.savefig(OUT_DIR / "re_ner_coverage.pdf", bbox_inches="tight"); plt.close()
        print("Saved: re_ner_coverage.pdf")


# %% [markdown]
# ## 20. RE — Predicate distribution: gold vs predictions (JSD)

# %%
    all_preds_sorted = sorted(RELATION_LABELS)
    gold_pred_counts = Counter(r["predicate"] for doc in dev_gold.values()
                               for r in doc.get("ternary_tag_based_relations", []))
    ens_pred_counts  = Counter(r["predicate"] for doc in best_re_preds.values()
                               for r in doc.get("ternary_tag_based_relations", []))

    gold_total = sum(gold_pred_counts.values()) or 1
    ens_total  = sum(ens_pred_counts.values())  or 1
    gold_dist  = np.array([gold_pred_counts.get(p, 0) / gold_total for p in all_preds_sorted])
    ens_dist   = np.array([ens_pred_counts.get(p, 0)  / ens_total  for p in all_preds_sorted])
    jsd        = jensenshannon(gold_dist, ens_dist)

    dist_df = pd.DataFrame({
        "Predicate":   all_preds_sorted,
        "# Dev":       [gold_pred_counts.get(p, 0) for p in all_preds_sorted],
        "# Predicted": [ens_pred_counts.get(p, 0)  for p in all_preds_sorted],
        "% diff":      [round(100 * (ens_pred_counts.get(p, 0) / ens_total
                                     - gold_pred_counts.get(p, 0) / gold_total), 1)
                        for p in all_preds_sorted],
    }).sort_values("# Dev", ascending=False).reset_index(drop=True)
    print(f"\nJensen–Shannon divergence (gold ∥ predictions): {jsd:.4f}")
    print(dist_df.to_string(index=False))
    save_tex(dist_df, "re_predicate_distribution.tex", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(all_preds_sorted)); w = 0.38
    axes[0].bar(x - w/2, [gold_pred_counts.get(p, 0) for p in all_preds_sorted], w,
                label="Gold", color="#4393c3", edgecolor="white")
    axes[0].bar(x + w/2, [ens_pred_counts.get(p, 0)  for p in all_preds_sorted], w,
                label="Predicted", color="#d6604d", edgecolor="white")
    axes[0].set_xticks(x); axes[0].set_xticklabels(all_preds_sorted, rotation=90)
    axes[0].set_ylabel("Triple count"); axes[0].set_title("Predicate counts: gold vs predictions"); axes[0].legend()

    diffs  = ens_dist - gold_dist
    colors_d = ["#d6604d" if d > 0 else "#4393c3" for d in diffs]
    axes[1].bar(all_preds_sorted, diffs, color=colors_d, edgecolor="white")
    axes[1].set_xticks(range(len(all_preds_sorted)))
    axes[1].set_xticklabels(all_preds_sorted, rotation=90)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Predicted freq − Gold freq")
    axes[1].set_title(f"Predicate frequency difference (JSD={jsd:.4f})")
    plt.suptitle("RE — Predicate label distribution: gold vs predictions", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "re_predicate_distribution.pdf", bbox_inches="tight"); plt.close()
    print(f"Saved: re_predicate_distribution.pdf  (JSD={jsd:.4f})")


# %% [markdown]
# ## Summary

# %%
print("\n" + "=" * 60)
print("SUMMARY — paper_33 analysis complete")
print("=" * 60)
print(ner_summary[["label", "precision", "recall", "f1"]].round(4).to_string(index=False))
if re_preds:
    print()
    print(re_summary[["label", "precision", "recall", "f1"]].round(4).to_string(index=False))
print(f"\nFigures → {OUT_DIR}/")
print(f"Tables  → {TABLES_DIR}/")
