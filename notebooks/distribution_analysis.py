"""
Distribution analysis: RE 6.2.2 predictions on dev set vs test set.

Since the test set has no gold annotations, this mirrors the cross-split NER
distribution analysis: we compare what the model predicts on the dev documents
against what it predicts on the test documents to spot systematic shifts.

Run with:
    singularity exec gutinstict.sif python3 notebooks/distribution_analysis.py

Figures are saved to notebooks/figures/.

Files used
----------
Dev  predictions : data_inference_results_6.2.2_evaluated_on_dev/3-ensemble_results/6.2.2.json
Test predictions : Gut-Instincts_GutBrainIE_2025/Gut-Instincts_T622_6229eedev3re/Gut-Instincts_T622_6229eedev3re.json
Dev  gold        : data/Annotations/Dev/json_format/dev.json  (used as reference only)
"""

import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from itertools import product

sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
TABLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
os.makedirs(OUT_DIR,    exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

def save_tex(df, fname, **kwargs):
    kwargs.setdefault("float_format", "%.3f")
    kwargs.setdefault("na_rep", "—")
    df.to_latex(os.path.join(TABLES_DIR, fname), **kwargs)

DEV_PRED_PATH  = os.path.join(REPO_ROOT, "data_inference_results_6.2.2_evaluated_on_dev",
                               "3-ensemble_results", "6.2.2.json")
TEST_PRED_PATH = os.path.join(REPO_ROOT, "Gut-Instincts_GutBrainIE_2025",
                               "Gut-Instincts_T622_6229eedev3re",
                               "Gut-Instincts_T622_6229eedev3re.json")
DEV_GOLD_PATH  = os.path.join(REPO_ROOT, "data", "Annotations", "Dev",
                               "json_format", "dev.json")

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

# ── Load data ──────────────────────────────────────────────────────────────────
with open(DEV_PRED_PATH)  as f: dev_pred  = json.load(f)
with open(TEST_PRED_PATH) as f: test_pred = json.load(f)
with open(DEV_GOLD_PATH)  as f: dev_gold  = json.load(f)

def triples(data):
    return [
        (r["subject_label"], r["predicate"], r["object_label"])
        for v in data.values()
        for r in v.get("ternary_tag_based_relations", [])
    ]

dev_triples  = triples(dev_pred)
test_triples = triples(test_pred)
gold_triples = triples(dev_gold)   # gold on dev, for reference

dev_total  = len(dev_triples)
test_total = len(test_triples)
gold_total = len(gold_triples)

print(f"Dev  predictions : {len(dev_pred)} docs, {dev_total} triples, {len(set(dev_triples))} unique")
print(f"Test predictions : {len(test_pred)} docs, {test_total} triples, {len(set(test_triples))} unique")
print(f"Dev  gold        : {len(dev_gold)} docs, {gold_total} triples, {len(set(gold_triples))} unique  [reference]")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Triples per document
# ══════════════════════════════════════════════════════════════════════════════
dev_per_doc  = [len(v.get("ternary_tag_based_relations", [])) for v in dev_pred.values()]
test_per_doc = [len(v.get("ternary_tag_based_relations", [])) for v in test_pred.values()]
gold_per_doc = [len(v.get("ternary_tag_based_relations", [])) for v in dev_gold.values()]

print(f"\nTriples per doc — dev pred:  mean={np.mean(dev_per_doc):.1f}, std={np.std(dev_per_doc):.1f}, max={max(dev_per_doc)}")
print(f"Triples per doc — test pred: mean={np.mean(test_per_doc):.1f}, std={np.std(test_per_doc):.1f}, max={max(test_per_doc)}")
print(f"Triples per doc — dev gold:  mean={np.mean(gold_per_doc):.1f}, std={np.std(gold_per_doc):.1f}, max={max(gold_per_doc)}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([gold_per_doc, dev_per_doc, test_per_doc],
           tick_labels=["Dev gold", "Dev pred (3-ens)", "Test pred (RE submission)"],
           patch_artist=True,
           boxprops=dict(facecolor="lightsteelblue"),
           medianprops=dict(color="red", linewidth=2))
ax.set_ylabel("Triples per document")
ax.set_title("RE — Triples per document\nDev gold / Dev predictions / Test predictions")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_triples_per_doc_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_triples_per_doc_dev_vs_test.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Predicate distribution
# ══════════════════════════════════════════════════════════════════════════════
dev_pred_counts  = Counter(t[1] for t in dev_triples)
test_pred_counts = Counter(t[1] for t in test_triples)
gold_pred_counts = Counter(t[1] for t in gold_triples)

pred_df = pd.DataFrame({
    "predicate":  RELATION_LABELS,
    "gold_count": [gold_pred_counts.get(p, 0) for p in RELATION_LABELS],
    "dev_count":  [dev_pred_counts.get(p, 0)  for p in RELATION_LABELS],
    "test_count": [test_pred_counts.get(p, 0) for p in RELATION_LABELS],
})
pred_df["gold_pct"] = pred_df["gold_count"] / gold_total * 100
pred_df["dev_pct"]  = pred_df["dev_count"]  / dev_total  * 100
pred_df["test_pct"] = pred_df["test_count"] / test_total * 100
pred_df["ratio_dev_test"] = (pred_df["test_pct"] / pred_df["dev_pct"].replace(0, np.nan)).round(3)
pred_df = pred_df.sort_values("gold_count", ascending=False).reset_index(drop=True)

print("\nPredicate distribution:")
print(pred_df[["predicate","gold_count","gold_pct","dev_count","dev_pct","test_count","test_pct","ratio_dev_test"]].round(2).to_string(index=False))
save_tex(pred_df[["predicate","gold_count","gold_pct","dev_count","dev_pct","test_count","test_pct","ratio_dev_test"]].round(2), "re_predicate_distribution.tex", index=False)

x = np.arange(len(RELATION_LABELS)); w = 0.25
fig, axes = plt.subplots(1, 2, figsize=(18, 5))

for ax, col_g, col_d, col_t, ylabel, title in [
    (axes[0], "gold_count", "dev_count",  "test_count",  "Count",       "Predicate counts"),
    (axes[1], "gold_pct",   "dev_pct",    "test_pct",    "% of triples","Predicate relative distribution"),
]:
    pord = pred_df.sort_values(col_g, ascending=False)["predicate"].tolist()
    xi = np.arange(len(pord))
    ax.bar(xi - w, pred_df.set_index("predicate").loc[pord, col_g], w, label="Dev gold",             color="grey",      alpha=0.7)
    ax.bar(xi,     pred_df.set_index("predicate").loc[pord, col_d], w, label="Dev pred (3-ens)",      color="steelblue", alpha=0.85)
    ax.bar(xi + w, pred_df.set_index("predicate").loc[pord, col_t], w, label="Test pred (RE submission)", color="coral", alpha=0.85)
    ax.set_xticks(xi); ax.set_xticklabels(pord, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8)

fig.suptitle("RE — Predicate distribution: gold / dev pred / test pred")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_distribution_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_predicate_distribution_dev_vs_test.pdf")

# Ratio test/dev per predicate
fig, ax = plt.subplots(figsize=(11, 4))
ratio_sorted = pred_df.sort_values("ratio_dev_test", ascending=False)
colors = ["#d73027" if r > 1 else "#4575b4" for r in ratio_sorted["ratio_dev_test"].fillna(0)]
ax.bar(ratio_sorted["predicate"], ratio_sorted["ratio_dev_test"], color=colors)
ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="ratio = 1 (same distribution)")
ax.set_ylabel("Test % / Dev %  (> 1 more in test, < 1 less in test)")
ax.set_title("RE — Predicate ratio: test predictions vs dev predictions")
ax.legend()
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_ratio_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_predicate_ratio_dev_vs_test.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Subject label distribution
# ══════════════════════════════════════════════════════════════════════════════
dev_subj_counts  = Counter(t[0] for t in dev_triples)
test_subj_counts = Counter(t[0] for t in test_triples)
gold_subj_counts = Counter(t[0] for t in gold_triples)

subj_df = pd.DataFrame({
    "label":      ENTITY_LABELS,
    "gold_count": [gold_subj_counts.get(l, 0) for l in ENTITY_LABELS],
    "dev_count":  [dev_subj_counts.get(l, 0)  for l in ENTITY_LABELS],
    "test_count": [test_subj_counts.get(l, 0) for l in ENTITY_LABELS],
})
subj_df["gold_pct"] = subj_df["gold_count"] / max(gold_total, 1) * 100
subj_df["dev_pct"]  = subj_df["dev_count"]  / max(dev_total, 1)  * 100
subj_df["test_pct"] = subj_df["test_count"] / max(test_total, 1) * 100
subj_df["ratio_dev_test"] = (subj_df["test_pct"] / subj_df["dev_pct"].replace(0, np.nan)).round(3)
subj_df = subj_df.sort_values("gold_count", ascending=False).reset_index(drop=True)

print("\nSubject label distribution:")
print(subj_df[["label","gold_count","dev_count","test_count","ratio_dev_test"]].round(2).to_string(index=False))
save_tex(subj_df[["label","gold_count","dev_count","test_count","ratio_dev_test"]].round(2), "re_subject_distribution.tex", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Object label distribution
# ══════════════════════════════════════════════════════════════════════════════
dev_obj_counts  = Counter(t[2] for t in dev_triples)
test_obj_counts = Counter(t[2] for t in test_triples)
gold_obj_counts = Counter(t[2] for t in gold_triples)

obj_df = pd.DataFrame({
    "label":      ENTITY_LABELS,
    "gold_count": [gold_obj_counts.get(l, 0) for l in ENTITY_LABELS],
    "dev_count":  [dev_obj_counts.get(l, 0)  for l in ENTITY_LABELS],
    "test_count": [test_obj_counts.get(l, 0) for l in ENTITY_LABELS],
})
obj_df["gold_pct"] = obj_df["gold_count"] / max(gold_total, 1) * 100
obj_df["dev_pct"]  = obj_df["dev_count"]  / max(dev_total, 1)  * 100
obj_df["test_pct"] = obj_df["test_count"] / max(test_total, 1) * 100
obj_df["ratio_dev_test"] = (obj_df["test_pct"] / obj_df["dev_pct"].replace(0, np.nan)).round(3)
obj_df = obj_df.sort_values("gold_count", ascending=False).reset_index(drop=True)

print("\nObject label distribution:")
print(obj_df[["label","gold_count","dev_count","test_count","ratio_dev_test"]].round(2).to_string(index=False))
save_tex(obj_df[["label","gold_count","dev_count","test_count","ratio_dev_test"]].round(2), "re_object_distribution.tex", index=False)

# ── Combined subject/object figure ────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(18, 10))

for row, (df, role) in enumerate([(subj_df, "Subject"), (obj_df, "Object")]):
    lord = df.sort_values("gold_count", ascending=False)["label"].tolist()
    xi = np.arange(len(lord))
    idx = df.set_index("label")

    ax = axes[row][0]
    ax.bar(xi - w, idx.loc[lord, "gold_count"], w, label="Dev gold",                color="grey",      alpha=0.7)
    ax.bar(xi,     idx.loc[lord, "dev_count"],  w, label="Dev pred (3-ens)",         color="steelblue", alpha=0.85)
    ax.bar(xi + w, idx.loc[lord, "test_count"], w, label="Test pred (RE submission)", color="coral",    alpha=0.85)
    ax.set_xticks(xi); ax.set_xticklabels(lord, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count"); ax.set_title(f"{role} label counts"); ax.legend(fontsize=8)

    ax2 = axes[row][1]
    ratio_s = df.sort_values("ratio_dev_test", ascending=False)
    colors2 = ["#d73027" if r > 1 else "#4575b4" for r in ratio_s["ratio_dev_test"].fillna(0)]
    ax2.bar(ratio_s["label"], ratio_s["ratio_dev_test"], color=colors2)
    ax2.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax2.set_ylabel("Test % / Dev %")
    ax2.set_title(f"{role} label ratio (test / dev)")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=8)

fig.suptitle("RE — Subject/Object label distribution: gold / dev pred / test pred")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_entity_label_distribution_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_entity_label_distribution_dev_vs_test.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Triple-type distribution (unique triples)
# ══════════════════════════════════════════════════════════════════════════════
dev_triple_counts  = Counter(dev_triples)
test_triple_counts = Counter(test_triples)
gold_triple_counts = Counter(gold_triples)

all_triples = sorted(set(dev_triple_counts) | set(test_triple_counts) | set(gold_triple_counts))
triple_df = pd.DataFrame({
    "triple":      all_triples,
    "gold_count":  [gold_triple_counts.get(t, 0) for t in all_triples],
    "dev_count":   [dev_triple_counts.get(t, 0)  for t in all_triples],
    "test_count":  [test_triple_counts.get(t, 0) for t in all_triples],
})
triple_df["label"] = triple_df["triple"].apply(lambda t: f"{t[0]} –[{t[1]}]→ {t[2]}")
triple_df["ratio"] = (triple_df["test_count"] / triple_df["dev_count"].replace(0, np.nan)).round(3)

# Only present triples where at least one of dev/test has predictions
triple_df = triple_df[(triple_df["dev_count"] > 0) | (triple_df["test_count"] > 0)]
triple_df = triple_df.sort_values("gold_count", ascending=False).reset_index(drop=True)

print(f"\nUnique triples across dev+test predictions: {len(triple_df)}")
print(f"  Only in dev pred  : {((triple_df['dev_count']>0) & (triple_df['test_count']==0)).sum()}")
print(f"  Only in test pred : {((triple_df['dev_count']==0) & (triple_df['test_count']>0)).sum()}")
print(f"  In both           : {((triple_df['dev_count']>0) & (triple_df['test_count']>0)).sum()}")

# ── Heatmap: gold presence vs dev/test presence ────────────────────────────────
presence_df = triple_df.copy()
presence_df["in_gold"] = presence_df["gold_count"] > 0
presence_df["in_dev"]  = presence_df["dev_count"]  > 0
presence_df["in_test"] = presence_df["test_count"] > 0

overlap = presence_df.groupby(["in_dev","in_test"]).size().reset_index(name="n")
print("\nTriple presence overlap (dev pred / test pred):")
print(overlap.to_string(index=False))
save_tex(overlap, "re_triple_overlap.tex", index=False)

# ── Fig: top triples count comparison ────────────────────────────────────────
top_n = 30
top = triple_df.sort_values("dev_count", ascending=False).head(top_n)
xi = np.arange(len(top)); w2 = 0.3

fig, ax = plt.subplots(figsize=(14, max(6, len(top) * 0.35)))
ax.barh(xi + w2/2, top["gold_count"], w2, label="Dev gold",                color="grey",      alpha=0.7)
ax.barh(xi,        top["dev_count"],  w2, label="Dev pred (3-ens)",         color="steelblue", alpha=0.85)
ax.barh(xi - w2/2, top["test_count"], w2, label="Test pred (RE submission)", color="coral",    alpha=0.85)
ax.set_yticks(xi); ax.set_yticklabels(top["label"], fontsize=8)
ax.set_xlabel("Count"); ax.legend(fontsize=9)
ax.set_title(f"RE — Top {top_n} triples by dev-pred count (gold / dev pred / test pred)")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_top_triples_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_top_triples_dev_vs_test.pdf")

# ── Fig: triples exclusive to dev or test ─────────────────────────────────────
only_dev  = triple_df[(triple_df["dev_count"] > 0) & (triple_df["test_count"] == 0)].sort_values("dev_count", ascending=False)
only_test = triple_df[(triple_df["dev_count"] == 0) & (triple_df["test_count"] > 0)].sort_values("test_count", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, max(5, max(len(only_dev), len(only_test)) * 0.35)))
if len(only_dev):
    axes[0].barh(only_dev["label"], only_dev["dev_count"], color="steelblue", alpha=0.85)
    axes[0].set_xlabel("Count"); axes[0].set_title(f"Triples only in Dev predictions (n={len(only_dev)})")
else:
    axes[0].text(0.5, 0.5, "None", ha="center"); axes[0].set_title("Triples only in Dev predictions")

if len(only_test):
    axes[1].barh(only_test["label"], only_test["test_count"], color="coral", alpha=0.85)
    axes[1].set_xlabel("Count"); axes[1].set_title(f"Triples only in Test predictions (n={len(only_test)})")
else:
    axes[1].text(0.5, 0.5, "None", ha="center"); axes[1].set_title("Triples only in Test predictions")

fig.suptitle("RE — Triples exclusive to dev or test predictions")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_exclusive_triples_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_exclusive_triples_dev_vs_test.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Predicate × subject/object heatmaps (dev vs test)
# ══════════════════════════════════════════════════════════════════════════════
def make_pivot(triples_list, row_fn, col_fn, row_vals, col_vals):
    counts = Counter((row_fn(t), col_fn(t)) for t in triples_list)
    return pd.DataFrame(
        [[counts.get((r, c), 0) for c in col_vals] for r in row_vals],
        index=row_vals, columns=col_vals
    )

def diff_heatmap(dev_t, test_t, row_fn, col_fn, row_vals, col_vals, title, fname):
    piv_dev  = make_pivot(dev_t,  row_fn, col_fn, row_vals, col_vals)
    piv_test = make_pivot(test_t, row_fn, col_fn, row_vals, col_vals)
    diff = piv_test - piv_dev

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for ax, data, subtitle, cmap, fmt in [
        (axes[0], piv_dev,  "Dev predictions",  "Blues", "d"),
        (axes[1], piv_test, "Test predictions", "Blues", "d"),
        (axes[2], diff,     "Diff (test − dev)", "RdBu_r", "d"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, linewidths=0.3,
                    ax=ax, cbar=True, center=0 if fmt == "d" and "Diff" in subtitle else None)
        ax.set_title(subtitle)

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {fname}")

diff_heatmap(
    dev_triples, test_triples,
    lambda t: t[0], lambda t: t[1],
    ENTITY_LABELS, RELATION_LABELS,
    "RE — Subject label × Predicate  (dev pred / test pred / diff)",
    "re_subj_pred_heatmap_dev_vs_test.pdf"
)

diff_heatmap(
    dev_triples, test_triples,
    lambda t: t[1], lambda t: t[2],
    RELATION_LABELS, ENTITY_LABELS,
    "RE — Predicate × Object label  (dev pred / test pred / diff)",
    "re_pred_obj_heatmap_dev_vs_test.pdf"
)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Per-document triple count correlation
# ══════════════════════════════════════════════════════════════════════════════
gold_per_doc_map = {pmid: len(v.get("ternary_tag_based_relations", [])) for pmid, v in dev_gold.items()}
dev_per_doc_map  = {pmid: len(v.get("ternary_tag_based_relations", [])) for pmid, v in dev_pred.items()}
pmids_dev = list(dev_gold.keys())
gold_counts_aligned = [gold_per_doc_map[p] for p in pmids_dev]
dev_counts_aligned  = [dev_per_doc_map[p]  for p in pmids_dev]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(gold_counts_aligned, dev_counts_aligned, alpha=0.7, color="steelblue", edgecolors="grey")
m, b = np.polyfit(gold_counts_aligned, dev_counts_aligned, 1)
xs = np.linspace(min(gold_counts_aligned), max(gold_counts_aligned), 50)
axes[0].plot(xs, m*xs + b, "r--", linewidth=1.2, label=f"y={m:.2f}x+{b:.2f}")
axes[0].set_xlabel("Gold triples (dev)"); axes[0].set_ylabel("Predicted triples (dev)")
axes[0].set_title("Dev: predicted vs gold triples per document")
axes[0].legend()

axes[1].hist(dev_per_doc,  bins=15, alpha=0.6, label="Dev pred",  color="steelblue")
axes[1].hist(test_per_doc, bins=15, alpha=0.6, label="Test pred", color="coral")
axes[1].set_xlabel("Triples per document"); axes[1].set_ylabel("Documents")
axes[1].set_title("Distribution of triples per document")
axes[1].legend()

fig.suptitle("RE — Per-document triple counts")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_per_doc_counts_dev_vs_test.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_per_doc_counts_dev_vs_test.pdf")

corr = np.corrcoef(gold_counts_aligned, dev_counts_aligned)[0, 1]
print(f"\nPearson correlation (gold triples vs dev predictions per doc): r={corr:.3f}")


print("\n" + "="*70)
print(f"All figures saved to {OUT_DIR}/")
print("="*70)
