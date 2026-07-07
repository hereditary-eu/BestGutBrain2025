# %% [markdown]
# # NER Evaluation — New Models on Dev Set
#
# Evaluates the 9 individual NER models (from `paralel_task.sh`) and their
# 9-model entity-level majority-vote ensemble against the dev-set gold annotations.
#
# All predictions come from `data_inference_results_new/`.
# Ground truth: `data/Annotations/Dev/json_format/dev.json` (40 documents).
#
# **Matching rule:** strict — a predicted entity is a TP iff it has the same
# `(start_idx, end_idx, location, label)` as a gold entity in the same document.
# A span hit (same position, wrong label) is counted separately to distinguish
# span-detection errors from label-classification errors.

# %%
import os
import json
import glob
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.15)

REPO_ROOT = os.path.abspath("..")
OUT_DIR    = os.path.join(REPO_ROOT, "notebooks2", "figures")
TABLES_DIR = os.path.join(REPO_ROOT, "notebooks2", "tables")
os.makedirs(OUT_DIR,    exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

def save_tex(df, fname, **kwargs):
    kwargs.setdefault("float_format", "%.3f")
    kwargs.setdefault("na_rep", "—")
    df.to_latex(os.path.join(TABLES_DIR, fname), **kwargs)

DEV_GOLD_PATH  = os.path.join(REPO_ROOT, "data", "Annotations", "Dev", "json_format", "dev.json")
NER_INDIV_DIR  = os.path.join(REPO_ROOT, "data_inference_results_new", "ner_individual")
NER_ENS_PATH   = os.path.join(REPO_ROOT, "data_inference_results_new", "entity_ensemble", "9-entity-ensemble.json")

ENTITY_LABELS = [
    "anatomical location", "animal", "bacteria", "biomedical technique",
    "chemical", "DDF", "dietary supplement", "drug", "food", "gene",
    "human", "microbiome", "statistical technique",
]

# %% [markdown]
# ## 1. Load data

# %%
with open(DEV_GOLD_PATH) as f:
    dev_gold = json.load(f)

ner_individual = {}
for path in sorted(glob.glob(os.path.join(NER_INDIV_DIR, "*.json"))):
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path) as f:
        ner_individual[name] = json.load(f)

with open(NER_ENS_PATH) as f:
    ner_ensemble = json.load(f)

print(f"Dev gold documents : {len(dev_gold)}")
print(f"Individual models  : {len(ner_individual)}")
for name in sorted(ner_individual):
    print(f"  {name}")
print(f"Ensemble           : {len(ner_ensemble)} docs")


# %% [markdown]
# ## 2. Evaluation functions

# %%
def _model_short_name(filename: str) -> str:
    """Convert a filename like 61_bertdensecrf_BioLinkBERT-large_p1.5... to a readable label."""
    parts = filename.split("_")
    arch = parts[1] if len(parts) > 1 else "?"
    model = parts[2] if len(parts) > 2 else "?"
    seed_match = re.search(r"seed(\d+)", filename)
    seed = seed_match.group(1) if seed_match else "?"
    arch_short = {"bertdensecrf": "Dense+CRF", "bertlstmcrf": "LSTM+CRF", "huggingface": "Dense"}.get(arch, arch)
    model_short = model.replace("BiomedNLP-", "").replace("-uncased-abstract", "")
    w_label = {"2": "W 1", "3": "W 2"}.get(seed, f"seed{seed}")
    return f"{model_short}\n{arch_short} {w_label}"


def entity_metrics(gold_data: dict, pred_data: dict):
    """
    Compute entity-level strict P/R/F1 and per-label metrics.

    Returns a dict with:
      - overall: {precision, recall, f1, tp, fp, fn}
      - per_label: DataFrame with per-label P/R/F1
      - per_doc: DataFrame with per-document P/R/F1
      - label_confusion: Counter {(gold_label, pred_label): count}
        for span-matched but label-mismatched entities
    """
    tp_total = fp_total = fn_total = 0
    label_tp = Counter(); label_fp = Counter(); label_fn = Counter()
    label_confusion = Counter()
    per_doc_rows = []

    for pmid, gold_doc in gold_data.items():
        gold_entities = gold_doc["entities"]
        pred_entities = pred_data.get(pmid, {}).get("entities", [])

        gold_set  = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in gold_entities}
        pred_set  = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in pred_entities}

        # span-only sets (position + location, ignoring label)
        gold_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"] for e in gold_entities}
        pred_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"] for e in pred_entities}

        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        tp_total += tp; fp_total += fp; fn_total += fn

        # per-label counts
        for (s, e, loc, lbl) in gold_set & pred_set:
            label_tp[lbl] += 1
        for (s, e, loc, lbl) in pred_set - gold_set:
            label_fp[lbl] += 1
        for (s, e, loc, lbl) in gold_set - pred_set:
            label_fn[lbl] += 1

        # label confusion: span found but label wrong
        for span_key in set(gold_spans) & set(pred_spans):
            g_lbl = gold_spans[span_key]
            p_lbl = pred_spans[span_key]
            if g_lbl != p_lbl:
                label_confusion[(g_lbl, p_lbl)] += 1

        prec = tp / (tp + fp + 1e-10)
        rec  = tp / (tp + fn + 1e-10)
        f1   = 2 * prec * rec / (prec + rec + 1e-10)
        per_doc_rows.append({"pmid": pmid, "gold": len(gold_set), "pred": len(pred_set),
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": prec, "recall": rec, "f1": f1})

    micro_p  = tp_total / (tp_total + fp_total + 1e-10)
    micro_r  = tp_total / (tp_total + fn_total + 1e-10)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-10)

    per_label = pd.DataFrame([
        {"label": lbl,
         "tp": label_tp.get(lbl, 0),
         "fp": label_fp.get(lbl, 0),
         "fn": label_fn.get(lbl, 0),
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


# %% [markdown]
# ## 3. Compute metrics for all models

# %%
results = {}
for name, preds in ner_individual.items():
    results[name] = entity_metrics(dev_gold, preds)
results["9-ensemble"] = entity_metrics(dev_gold, ner_ensemble)

# Summary table
rows = []
for name, res in results.items():
    label = "9-ensemble" if name == "9-ensemble" else _model_short_name(name)
    ov = res["overall"]
    rows.append({"model": name, "label": label,
                 "precision": ov["precision"], "recall": ov["recall"], "f1": ov["f1"],
                 "tp": ov["tp"], "fp": ov["fp"], "fn": ov["fn"]})

summary = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
print("Overall P / R / F1 — all models:")
print(summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4).to_string(index=False))
save_tex(summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4), "ner_model_summary.tex", index=False)


# %% [markdown]
# ## 4. Model comparison — P / R / F1

# %%
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(summary))
w = 0.25
labels_short = [r["label"].replace("\n", " ") for _, r in summary.iterrows()]
bars_p = ax.bar(x - w, summary["precision"], w, label="Precision", color="#4575b4")
bars_r = ax.bar(x,     summary["recall"],    w, label="Recall",    color="#74add1")
bars_f = ax.bar(x + w, summary["f1"],        w, label="F1",        color="#fdae61", edgecolor="black", linewidth=0.7)

for bar in bars_f:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(labels_short, rotation=45, ha="right", fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("NER — Per-model Precision / Recall / F1\n(individual models + ensemble)")
ax.legend()
ax.axvline(len(summary) - 1.5, color="black", linewidth=1, linestyle="--", alpha=0.4)
ax.text(len(summary) - 1.4, 0.98, "ensemble →", fontsize=8, alpha=0.6)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_model_comparison.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 5. Per-label F1 — ensemble vs best individual

# %%
ens_per_label = results["9-ensemble"]["per_label"].set_index("label")

best_model_name = summary.iloc[0]["model"] if summary.iloc[0]["model"] != "9-ensemble" else summary.iloc[1]["model"]
best_per_label  = results[best_model_name]["per_label"].set_index("label")
best_label_str  = _model_short_name(best_model_name).replace("\n", " ")

label_compare = pd.DataFrame({
    "gold":          ens_per_label["gold"],
    "ensemble_f1":   ens_per_label["f1"],
    "best_ind_f1":   best_per_label["f1"],
}).reset_index()
label_compare["delta"] = label_compare["ensemble_f1"] - label_compare["best_ind_f1"]
label_compare = label_compare.set_index("label").reindex(ENTITY_LABELS).reset_index()

print(f"\nPer-label F1 — 9-ensemble vs best individual ({best_label_str}):")
print(label_compare[["label", "gold", "ensemble_f1", "best_ind_f1", "delta"]].round(3).to_string(index=False))
save_tex(label_compare[["label", "gold", "ensemble_f1", "best_ind_f1", "delta"]].round(3), "ner_per_label_f1.tex", index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

x = np.arange(len(label_compare))
w = 0.38
labels = label_compare["label"].tolist()
axes[0].bar(x - w/2, label_compare["ensemble_f1"], w, label="9-ensemble", color="#4575b4")
axes[0].bar(x + w/2, label_compare["best_ind_f1"], w, label=f"Best individual ({best_label_str})", color="#fdae61")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("F1")
axes[0].set_title("Per-label F1: ensemble vs best individual model")
axes[0].legend()

colors = ["#d73027" if d < 0 else "#4575b4" for d in label_compare["delta"]]
axes[1].barh(label_compare["label"], label_compare["delta"], color=colors)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("Ensemble F1 − Best Individual F1")
axes[1].set_title("Ensemble gain per label\n(blue = ensemble better, red = ensemble worse)")

plt.suptitle("NER — Per-label F1 comparison", y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_per_label_f1.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 6. Per-label heatmap — all models

# %%
label_f1_matrix = pd.DataFrame(
    {(name if name == "9-ensemble" else _model_short_name(name).replace("\n", " ")): res["per_label"].set_index("label")["f1"]
     for name, res in results.items()}
)
# Sort columns: put ensemble last
cols = [c for c in label_f1_matrix.columns if c != "9-ensemble"] + ["9-ensemble"]
label_f1_matrix = label_f1_matrix[cols]
# Rows in canonical ENTITY_LABELS order
label_f1_matrix = label_f1_matrix.reindex(ENTITY_LABELS)

fig, ax = plt.subplots(figsize=(max(12, len(cols) * 1.5), 8))
sns.heatmap(label_f1_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.3, ax=ax, vmin=0, vmax=1, cbar_kws={"label": "F1"})
ax.set_xlabel("Model")
ax.set_ylabel("Entity label")
ax.set_title("NER — F1 per label × model")
ax.tick_params(axis="x", rotation=90)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_label_model_heatmap.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 7. Precision / Recall per label — ensemble

# %%
ens_pl = results["9-ensemble"]["per_label"].set_index("label").reindex(ENTITY_LABELS).reset_index()

fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(ens_pl))
w = 0.25
ax.bar(x - w, ens_pl["precision"], w, label="Precision", color="#4575b4")
ax.bar(x,     ens_pl["recall"],    w, label="Recall",    color="#74add1")
ax.bar(x + w, ens_pl["f1"],        w, label="F1",        color="#fdae61", edgecolor="black", linewidth=0.5)
for i, (_, row) in enumerate(ens_pl.iterrows()):
    ax.text(i - 0.01, 0.02, f"n={int(row['gold'])}", ha="center", fontsize=7, color="black", rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(ens_pl["label"], rotation=45, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("NER — P / R / F1 per entity label")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_ensemble_per_label_prf.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 8. Full entity confusion matrix (9-ensemble)
#
# Rows = gold entity labels + **"not existing"** (predicted spans with no gold match — FP spans).
# Columns = predicted entity labels + **"not predicted"** (gold spans with no prediction — FN spans).
#
# Every gold entity contributes exactly one cell in its row:
# - correct label predicted → diagonal (TP)
# - wrong label predicted (span found) → off-diagonal
# - span not found at all → "not predicted" column
#
# Every spurious prediction (span not in gold) contributes to "not existing" row.
# Bottom-right cell (not existing × not predicted) is always 0 by construction.

# %%
ROW_LABELS = ENTITY_LABELS + ["not existing"]
COL_LABELS_CM = ENTITY_LABELS + ["not predicted"]

full_conf = pd.DataFrame(0, index=ROW_LABELS, columns=COL_LABELS_CM)

for pmid, gold_doc in dev_gold.items():
    gold_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"]
                  for e in gold_doc["entities"]}
    pred_spans = {(e["start_idx"], e["end_idx"], e["location"]): e["label"]
                  for e in ner_ensemble.get(pmid, {}).get("entities", [])}

    for span_key, g_lbl in gold_spans.items():
        if span_key in pred_spans:
            full_conf.loc[g_lbl, pred_spans[span_key]] += 1   # TP or label-confusion
        else:
            full_conf.loc[g_lbl, "not predicted"] += 1        # missed span

    for span_key, p_lbl in pred_spans.items():
        if span_key not in gold_spans:
            full_conf.loc["not existing", p_lbl] += 1         # spurious prediction

print("Confusion matrix totals:")
print(f"  Gold entities      : {full_conf.loc[ENTITY_LABELS].values.sum()}")
print(f"  Spurious preds     : {int(full_conf.loc['not existing'].sum())}")
print(f"  TP (diagonal sum)  : {sum(full_conf.loc[l, l] for l in ENTITY_LABELS)}")
print(f"  Label confusions   : {int(full_conf.loc[ENTITY_LABELS, ENTITY_LABELS].values.sum()) - sum(full_conf.loc[l, l] for l in ENTITY_LABELS)}")
print(f"  Missed spans       : {int(full_conf['not predicted'].sum())}")

# Annotate non-zero cells only; highlight the diagonal with a '*' suffix
annot = pd.DataFrame("", index=ROW_LABELS, columns=COL_LABELS_CM)
for r in ROW_LABELS:
    for c in COL_LABELS_CM:
        v = full_conf.loc[r, c]
        if v > 0:
            marker = "*" if r == c else ""   # mark TPs
            annot.loc[r, c] = f"{v}{marker}"

# Two-tone colormap: use a mask to colour the TP diagonal differently
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(16, 14))

# Base heatmap (full matrix, Blues)
sns.heatmap(full_conf, annot=annot, fmt="s", cmap="Blues",
            linewidths=0.5, ax=ax, vmin=0,
            cbar_kws={"label": "entity count"})

# Overlay TP diagonal cells with a green tint
for i, lbl in enumerate(ROW_LABELS):
    if lbl in COL_LABELS_CM:
        j = COL_LABELS_CM.index(lbl)
        ax.add_patch(mpatches.Rectangle((j, i), 1, 1,
                     fill=True, color="#4dac26", alpha=0.35, zorder=2))

# Overlay the "not existing" row and "not predicted" column with a red tint
n_lbl = len(ENTITY_LABELS)
for j in range(len(COL_LABELS_CM) - 1):          # "not existing" row
    ax.add_patch(mpatches.Rectangle((j, n_lbl), 1, 1,
                 fill=True, color="#d62728", alpha=0.18, zorder=2))
for i in range(len(ROW_LABELS) - 1):              # "not predicted" column
    ax.add_patch(mpatches.Rectangle((n_lbl, i), 1, 1,
                 fill=True, color="#d62728", alpha=0.18, zorder=2))

ax.set_title(
    "NER — Full entity confusion matrix\n"
    "Green diagonal = TP  |  Blue off-diagonal = label confusion  |  "
    "Red column = missed spans (FN)  |  Red row = spurious predictions (FP)\n"
    "* marks true-positive cells",
    fontsize=10,
)
ax.set_xlabel("Predicted label", fontsize=11)
ax.set_ylabel("Gold label", fontsize=11)
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", rotation=0,  labelsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_label_confusion.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 9. Per-document F1 distribution — ensemble

# %%
per_doc = results["9-ensemble"]["per_doc"]
print("\nPer-document statistics (9-ensemble):")
print(f"  Mean F1   : {per_doc['f1'].mean():.4f}")
print(f"  Median F1 : {per_doc['f1'].median():.4f}")
print(f"  Docs F1=1 : {(per_doc['f1'] >= 0.999).sum()}")
print(f"  Docs F1=0 : {(per_doc['f1'] == 0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(per_doc["f1"], bins=20, color="steelblue", edgecolor="white")
axes[0].axvline(per_doc["f1"].mean(), color="red", linewidth=1.5, linestyle="--", label=f"mean={per_doc['f1'].mean():.3f}")
axes[0].set_xlabel("F1"); axes[0].set_ylabel("Documents")
axes[0].set_title("Per-document F1 distribution"); axes[0].legend()

axes[1].scatter(per_doc["gold"], per_doc["f1"], alpha=0.7,
                c=per_doc["f1"], cmap="RdYlGn", edgecolors="grey", s=50)
axes[1].set_xlabel("Gold entities in document"); axes[1].set_ylabel("F1")
axes[1].set_title("F1 vs number of gold entities")

plt.suptitle("NER — Per-document metrics")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_per_doc_f1.pdf"), bbox_inches="tight")
plt.show()

worst = per_doc.sort_values("f1").head(5)
print("\nWorst 5 documents:")
for _, row in worst.iterrows():
    meta = dev_gold[row["pmid"]]["metadata"]
    print(f"  PMID {row['pmid']}  F1={row['f1']:.3f}  gold={int(row['gold'])}  pred={int(row['pred'])}  "
          f"TP={int(row['tp'])} FP={int(row['fp'])} FN={int(row['fn'])}")
    print(f"    {meta['title'][:90]}")


# %% [markdown]
# ## 10. Entities per document — gold vs predictions

# %%
gold_counts = [len(v["entities"]) for v in dev_gold.values()]
ens_counts  = [len(ner_ensemble.get(pmid, {}).get("entities", [])) for pmid in dev_gold]

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(gold_counts, ens_counts, alpha=0.7, c="steelblue", edgecolors="grey", s=50)
ax.plot([0, max(gold_counts)], [0, max(gold_counts)], "k--", linewidth=0.8, label="perfect")
ax.set_xlabel("Gold entities"); ax.set_ylabel("Predicted entities (9-ensemble)")
ax.set_title("NER — Entities per document: gold vs prediction")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_entities_per_doc_scatter.pdf"), bbox_inches="tight")
plt.show()

print(f"\nGold mean entities/doc   : {np.mean(gold_counts):.2f}")
print(f"Ensemble mean pred/doc   : {np.mean(ens_counts):.2f}")


# %% [markdown]
# ## Summary

# %%
print("\n" + "=" * 60)
print("SUMMARY — NER evaluation on dev set")
print("=" * 60)
print(summary[["label", "precision", "recall", "f1"]].round(4).to_string(index=False))
print(f"\nFigures saved to: {OUT_DIR}/")
