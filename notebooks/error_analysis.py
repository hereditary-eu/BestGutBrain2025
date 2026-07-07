"""
Error analysis: NER (subtask 6.1) and RE 6.2.2 (Ternary Tag-Based) vs dev-set gold annotations.

Run with:
    singularity exec gutinstict.sif python3 notebooks/error_analysis.py

Figures are saved to notebooks/figures/.

Data notes
----------
NER submission  : T61 NER submission – evaluated on TEST set (different PMIDs from dev).
                  No dev-evaluated NER predictions exist in the repo, so this section
                  compares label *distributions* only (different document sets).
RE 6.2.2        : Ternary Tag-Based RE – dev-evaluated proxy uses the 3-model ensemble
                  from data_inference_results_6.2.2_evaluated_on_dev/3-ensemble_results/6.2.2.json
                  (same 3 RE models as in the submission).
"""

import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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

DEV_GOLD_PATH        = os.path.join(REPO_ROOT, "data", "Annotations", "Dev", "json_format", "dev.json")
NER_SUBMISSION_PATH  = os.path.join(REPO_ROOT, "Gut-Instincts_GutBrainIE_2025", "Gut-Instincts_T61_5eedev", "Gut-Instincts_T61_5eedev.json")
RE_622_3ENS_PATH     = os.path.join(REPO_ROOT, "data_inference_results_6.2.2_evaluated_on_dev", "3-ensemble_results", "6.2.2.json")
RE_622_5ENS_PATH     = os.path.join(REPO_ROOT, "data_inference_results_re_evaluated_on_dev_ee9_5", "5-ensemble_results", "6.2.2.json")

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
with open(DEV_GOLD_PATH) as f:
    dev_gold = json.load(f)
with open(NER_SUBMISSION_PATH) as f:
    ner_submission = json.load(f)
with open(RE_622_3ENS_PATH) as f:
    re_622_3ens = json.load(f)
with open(RE_622_5ENS_PATH) as f:
    re_622_5ens = json.load(f)

print(f"Dev gold docs       : {len(dev_gold)}")
print(f"NER submission docs : {len(ner_submission)}  (test set – different PMIDs)")
print(f"RE 3-ens dev docs   : {len(re_622_3ens)}")
print(f"RE 5-ens dev docs   : {len(re_622_5ens)}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – Subtask 6.1 NER — distribution analysis
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1 — Subtask 6.1 NER  [cross-split distribution]")
print("="*70)

gold_ent_counts = Counter(e["label"] for v in dev_gold.values() for e in v["entities"])
pred_ent_counts = Counter(e["label"] for v in ner_submission.values() for e in v["entities"])
gold_total = sum(gold_ent_counts.values())
pred_total = sum(pred_ent_counts.values())

ner_df = pd.DataFrame({
    "label":      ENTITY_LABELS,
    "gold_count": [gold_ent_counts.get(l, 0) for l in ENTITY_LABELS],
    "pred_count": [pred_ent_counts.get(l, 0) for l in ENTITY_LABELS],
})
ner_df["gold_pct"] = ner_df["gold_count"] / gold_total * 100
ner_df["pred_pct"] = ner_df["pred_count"] / pred_total * 100
ner_df["ratio"]    = ner_df["pred_pct"] / ner_df["gold_pct"].replace(0, np.nan)
ner_df = ner_df.sort_values("gold_count", ascending=False).reset_index(drop=True)

print(f"\nGold total entities (dev, 40 docs)  : {gold_total}")
print(f"Predicted entities  (test, 40 docs) : {pred_total}")
print(ner_df[["label", "gold_count", "gold_pct", "pred_count", "pred_pct", "ratio"]].round(2).to_string(index=False))
save_tex(ner_df[["label", "gold_count", "gold_pct", "pred_count", "pred_pct", "ratio"]].round(2), "ner_entity_distribution.tex", index=False)

# ── Fig 1 — count + % side-by-side ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
labels = ner_df["label"].tolist()
x = np.arange(len(labels))
w = 0.38

for ax, ycol_g, ycol_p, ylabel, title in [
    (axes[0], "gold_count", "pred_count", "Count", "Entity counts per label"),
    (axes[1], "gold_pct",   "pred_pct",   "% of total", "Relative entity label distribution"),
]:
    ax.bar(x - w/2, ner_df[ycol_g], w, label="Dev gold",              color="steelblue")
    ax.bar(x + w/2, ner_df[ycol_p], w, label="NER submission (test)", color="coral")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()

fig.suptitle(
    "NER — Entity Label Distribution Comparison", y=1.01
)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_label_distribution.pdf"), bbox_inches="tight")
plt.close(fig)
print("\n[saved] ner_label_distribution.pdf")

# ── Fig 2 — over/under-prediction ratio ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
colors = ["#d73027" if r > 1 else "#4575b4" for r in ner_df["ratio"].fillna(0)]
ax.barh(ner_df["label"], ner_df["ratio"], color=colors)
ax.axvline(1.0, color="black", linewidth=1.2, linestyle="--", label="ratio = 1 (balanced)")
ax.set_xlabel("Predicted % / Gold %  (> 1 over-predicted, < 1 under-predicted)")
ax.set_title("NER — Relative over/under-prediction per entity label")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_ratio.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] ner_ratio.pdf")

# ── Fig 3 — span length distribution ─────────────────────────────────────────
gold_lengths = [int(e["end_idx"]) - int(e["start_idx"]) for v in dev_gold.values() for e in v["entities"]]
pred_lengths = [int(e["end_idx"]) - int(e["start_idx"]) for v in ner_submission.values() for e in v["entities"]]
bins = np.arange(0, 100, 5)
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(gold_lengths, bins=bins, alpha=0.55, label=f"Dev gold (n={len(gold_lengths)})", color="steelblue")
ax.hist(pred_lengths, bins=bins, alpha=0.55, label=f"NER submission test (n={len(pred_lengths)})", color="coral")
ax.set_xlabel("Span length (characters)"); ax.set_ylabel("Count")
ax.set_title("Entity span length distribution"); ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_span_lengths.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] ner_span_lengths.pdf")
print(f"  Gold           — mean: {np.mean(gold_lengths):.1f}, median: {np.median(gold_lengths):.0f}, max: {max(gold_lengths)}")
print(f"  NER submission — mean: {np.mean(pred_lengths):.1f}, median: {np.median(pred_lengths):.0f}, max: {max(pred_lengths)}")

# ── Fig 4 — entities per document ────────────────────────────────────────────
gold_per_doc = [len(v["entities"]) for v in dev_gold.values()]
pred_per_doc = [len(v["entities"]) for v in ner_submission.values()]
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([gold_per_doc, pred_per_doc], labels=["Dev gold", "NER submission (test)"], patch_artist=True,
           boxprops=dict(facecolor="lightsteelblue"), medianprops=dict(color="red", linewidth=2))
ax.set_ylabel("Entities per document")
ax.set_title("NER — Entities per document: gold vs predictions")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_entities_per_doc.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] ner_entities_per_doc.pdf")
print(f"  Gold           per doc: mean={np.mean(gold_per_doc):.1f}, std={np.std(gold_per_doc):.1f}")
print(f"  NER submission per doc: mean={np.mean(pred_per_doc):.1f}, std={np.std(pred_per_doc):.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Subtask 6.2.2 Ternary Tag-Based RE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 2 — Subtask 6.2.2 Ternary Tag-Based RE")
print("="*70)


def compute_622_metrics(gold_data, pred_data):
    gold_sets = {
        pmid: set(
            (r["subject_label"], r["predicate"], r["object_label"])
            for r in doc["ternary_tag_based_relations"]
        )
        for pmid, doc in gold_data.items()
    }
    pred_sets = {
        pmid: set(
            (r["subject_label"], r["predicate"], r["object_label"])
            for r in doc.get("ternary_tag_based_relations", [])
        )
        for pmid, doc in pred_data.items()
    }

    tp_triples = Counter()
    fp_triples = Counter()
    fn_triples = Counter()
    per_doc_rows = []

    for pmid in gold_data:
        g = gold_sets.get(pmid, set())
        p = pred_sets.get(pmid, set())
        for t in g & p: tp_triples[t] += 1
        for t in p - g: fp_triples[t] += 1
        for t in g - p: fn_triples[t] += 1

        tp = len(g & p); fp = len(p - g); fn = len(g - p)
        prec = tp / (tp + fp + 1e-10)
        rec  = tp / (tp + fn + 1e-10)
        f1   = 2 * prec * rec / (prec + rec + 1e-10)
        per_doc_rows.append({"pmid": pmid, "gold": len(g), "pred": len(p),
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": prec, "recall": rec, "f1": f1,
                              "fp_list": sorted(p - g), "fn_list": sorted(g - p),
                              "tp_list": sorted(g & p)})

    total_tp = sum(tp_triples.values())
    total_fp = sum(fp_triples.values())
    total_fn = sum(fn_triples.values())
    micro_p  = total_tp / (total_tp + total_fp + 1e-10)
    micro_r  = total_tp / (total_tp + total_fn + 1e-10)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-10)

    all_gold_triples = set().union(*gold_sets.values())
    per_class = []
    for triple in sorted(all_gold_triples):
        tp = tp_triples[triple]; fp = fp_triples[triple]; fn = fn_triples[triple]
        p_ = tp / (tp + fp + 1e-10); r_ = tp / (tp + fn + 1e-10)
        f1_ = 2 * p_ * r_ / (p_ + r_ + 1e-10)
        per_class.append({"triple": triple, "subj": triple[0], "pred": triple[1], "obj": triple[2],
                           "tp": tp, "fp": fp, "fn": fn, "gold": tp + fn,
                           "precision": p_, "recall": r_, "f1": f1_})

    return {
        "micro_p": micro_p, "micro_r": micro_r, "micro_f1": micro_f1,
        "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
        "tp_triples": tp_triples, "fp_triples": fp_triples, "fn_triples": fn_triples,
        "per_class": pd.DataFrame(per_class),
        "per_doc": pd.DataFrame(per_doc_rows),
    }


r3 = compute_622_metrics(dev_gold, re_622_3ens)
r5 = compute_622_metrics(dev_gold, re_622_5ens)

# ── Overall metrics ───────────────────────────────────────────────────────────
def macro_metrics(per_class_df):
    return per_class_df["precision"].mean(), per_class_df["recall"].mean(), per_class_df["f1"].mean()

m3_p, m3_r, m3_f1 = macro_metrics(r3["per_class"])
m5_p, m5_r, m5_f1 = macro_metrics(r5["per_class"])

summary = pd.DataFrame([
    {"run": "3-model ensemble",
     "micro_P": r3["micro_p"], "micro_R": r3["micro_r"], "micro_F1": r3["micro_f1"],
     "macro_P": m3_p, "macro_R": m3_r, "macro_F1": m3_f1,
     "TP": r3["total_tp"], "FP": r3["total_fp"], "FN": r3["total_fn"]},
    {"run": "5-model ensemble",
     "micro_P": r5["micro_p"], "micro_R": r5["micro_r"], "micro_F1": r5["micro_f1"],
     "macro_P": m5_p, "macro_R": m5_r, "macro_F1": m5_f1,
     "TP": r5["total_tp"], "FP": r5["total_fp"], "FN": r5["total_fn"]},
]).set_index("run")
print("\nOverall metrics:")
print(summary.round(4).to_string())
save_tex(summary.round(4), "re_overall_metrics.tex")

# ── Per-triple metrics ────────────────────────────────────────────────────────
pc = r3["per_class"].sort_values("f1", ascending=False)
print(f"\nUnique gold triples: {len(pc)}")
print("\nPer-triple metrics (sorted by F1):")
print(pc[["subj","pred","obj","gold","tp","fp","fn","precision","recall","f1"]].round(3).to_string(index=False))
save_tex(pc[["subj","pred","obj","gold","tp","fp","fn","precision","recall","f1"]].round(3), "re_per_triple_metrics.tex", index=False)

# ── Predicate-level aggregation ───────────────────────────────────────────────
pred_agg = pc.groupby("pred").agg(gold=("gold","sum"), tp=("tp","sum"), fp=("fp","sum"), fn=("fn","sum")).reset_index()
pred_agg["precision"] = pred_agg["tp"] / (pred_agg["tp"] + pred_agg["fp"] + 1e-10)
pred_agg["recall"]    = pred_agg["tp"] / (pred_agg["tp"] + pred_agg["fn"] + 1e-10)
pred_agg["f1"]        = 2 * pred_agg["precision"] * pred_agg["recall"] / (pred_agg["precision"] + pred_agg["recall"] + 1e-10)
pred_agg = pred_agg.sort_values("f1", ascending=False)
print("\nPredicate-level aggregated metrics:")
print(pred_agg.round(3).to_string(index=False))
save_tex(pred_agg.round(3), "re_predicate_metrics.tex", index=False)

# ── Top FP / FN triples ───────────────────────────────────────────────────────
fp_df = pd.DataFrame([
    {"subject_label": t[0], "predicate": t[1], "object_label": t[2], "count": c}
    for t, c in r3["fp_triples"].most_common()
])
fn_df = pd.DataFrame([
    {"subject_label": t[0], "predicate": t[1], "object_label": t[2], "count": c}
    for t, c in r3["fn_triples"].most_common()
])
print(f"\nTop false positives  (unique FP triples: {len(fp_df)}):")
print(fp_df.head(15).to_string(index=False))
save_tex(fp_df.head(15), "re_top_fp_triples.tex", index=False)
print(f"\nTop false negatives  (unique FN triples: {len(fn_df)}):")
print(fn_df.head(15).to_string(index=False))
save_tex(fn_df.head(15), "re_top_fn_triples.tex", index=False)

# ── Per-document worst cases ──────────────────────────────────────────────────
per_doc = r3["per_doc"].sort_values("f1")
print("\nWorst 10 documents by F1:")
print(per_doc[["pmid","gold","pred","tp","fp","fn","precision","recall","f1"]].head(10).round(3).to_string(index=False))
save_tex(per_doc[["pmid","gold","pred","tp","fp","fn","precision","recall","f1"]].head(10).round(3), "re_worst_docs.tex", index=False)
print(f"\nMean F1:   {per_doc['f1'].mean():.4f}")
print(f"Median F1: {per_doc['f1'].median():.4f}")
print(f"Docs F1=0: {(per_doc['f1']==0).sum()}  |  Docs F1=1: {(per_doc['f1']==1.0).sum()}")

print("\nDetailed FP/FN for 5 worst documents:")
for _, row in per_doc.head(5).iterrows():
    pmid = row["pmid"]
    meta = dev_gold[pmid]["metadata"]
    print(f'\n  PMID {pmid} — F1={row["f1"]:.3f}')
    print(f'    Title: {meta["title"][:90]}')
    print(f'    Gold={row["gold"]} Pred={row["pred"]} TP={row["tp"]} FP={row["fp"]} FN={row["fn"]}')
    if row["tp_list"]:
        print("    TPs:", [f'{t[0]} –[{t[1]}]→ {t[2]}' for t in row["tp_list"]])
    if row["fp_list"]:
        print("    FPs:", [f'{t[0]} –[{t[1]}]→ {t[2]}' for t in row["fp_list"]])
    if row["fn_list"]:
        print("    FNs:", [f'{t[0]} –[{t[1]}]→ {t[2]}' for t in row["fn_list"]])


# ── Fig 5 — per-triple F1 bar chart ──────────────────────────────────────────
pc_sorted = r3["per_class"].sort_values("f1")
triple_labels = [
    f'{r["subj"]} –[{r["pred"]}]→ {r["obj"]}  (gold={r["gold"]})'
    for _, r in pc_sorted.iterrows()
]
fig, ax = plt.subplots(figsize=(14, max(5, len(pc_sorted) * 0.35)))
colors = plt.cm.RdYlGn(pc_sorted["f1"].values)
ax.barh(triple_labels, pc_sorted["f1"], color=colors)
ax.set_xlabel("F1"); ax.set_xlim(0, 1)
ax.set_title("RE — Per-triple F1")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_per_triple_f1.pdf"), bbox_inches="tight")
plt.close(fig)
print("\n[saved] re_per_triple_f1.pdf")

# ── Fig 6 — P vs R scatter ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(pc["recall"], pc["precision"], c=pc["f1"], cmap="RdYlGn",
                s=pc["gold"]*15+20, alpha=0.8, edgecolors="grey", linewidths=0.5)
plt.colorbar(sc, ax=ax, label="F1")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
ax.set_title("Per-triple Precision vs Recall\n(bubble size ∝ gold count)")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_pr_scatter.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_pr_scatter.pdf")

# ── Fig 7 — predicate-only P / R / F1 ───────────────────────────────────────
pred_sorted = pred_agg.sort_values("f1", ascending=True)
x = np.arange(len(pred_sorted)); w = 0.25

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# grouped P / R / F1 bars
ax = axes[0]
ax.barh(x - w, pred_sorted["precision"], w, label="Precision", color="#4575b4")
ax.barh(x,     pred_sorted["recall"],    w, label="Recall",    color="#74add1")
ax.barh(x + w, pred_sorted["f1"],        w, label="F1",        color="#fdae61")
ax.set_yticks(x); ax.set_yticklabels(pred_sorted["pred"])
ax.set_xlim(0, 1); ax.set_xlabel("Score")
ax.set_title("Predicate P / R / F1"); ax.legend()

# gold count alongside F1
ax2 = axes[1]
colors = plt.cm.RdYlGn(pred_sorted["f1"].values)
bars = ax2.barh(pred_sorted["pred"], pred_sorted["f1"], color=colors)
for bar, gold in zip(bars, pred_sorted["gold"]):
    ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f"gold={gold}", va="center", fontsize=8)
ax2.set_xlim(0, 1.15); ax2.set_xlabel("F1")
ax2.set_title("Predicate F1  (gold = total gold instances)")

fig.suptitle("RE — Predicate-level metrics")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_metrics.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_predicate_metrics.pdf")

# ── Error decomposition: what component caused the error? ─────────────────────
# For each FN triple (A, r, B) not predicted in a document we check:
#   wrong_predicate : a predicted triple shares (A, *, B) — right entities, wrong relation
#   wrong_subject   : a predicted triple shares (*, r, B) — right predicate+object, wrong subject
#   wrong_object    : a predicted triple shares (A, r, *) — right predicate+subject, wrong object
#   subj_not_seen   : no predicted triple has subject_label A → entity type never predicted
#   obj_not_seen    : no predicted triple has object_label B → entity type never predicted
#   missed_relation : entity labels A and B both appear in predictions but relation skipped
# A single FN can satisfy multiple conditions; all matching categories are recorded.

def decompose_errors(gold_data, pred_data):
    gold_sets = {
        pmid: set(
            (r["subject_label"], r["predicate"], r["object_label"])
            for r in doc["ternary_tag_based_relations"]
        )
        for pmid, doc in gold_data.items()
    }
    pred_sets = {
        pmid: set(
            (r["subject_label"], r["predicate"], r["object_label"])
            for r in doc.get("ternary_tag_based_relations", [])
        )
        for pmid, doc in pred_data.items()
    }

    fn_categories = []   # one row per FN instance
    fp_categories = []   # one row per FP instance

    for pmid in gold_data:
        g = gold_sets.get(pmid, set())
        p = pred_sets.get(pmid, set())

        pred_subjs = {t[0] for t in p}
        pred_objs  = {t[2] for t in p}

        # ── Categorise FNs ────────────────────────────────────────────────────
        for (A, r, B) in g - p:
            wrong_pred = any(t[0] == A and t[2] == B for t in p)
            wrong_subj = any(t[1] == r and t[2] == B for t in p)
            wrong_obj  = any(t[0] == A and t[1] == r for t in p)
            subj_not_seen = A not in pred_subjs
            obj_not_seen  = B not in pred_objs
            missed = not any([wrong_pred, wrong_subj, wrong_obj, subj_not_seen, obj_not_seen])
            fn_categories.append({
                "pmid": pmid, "subj": A, "pred": r, "obj": B,
                "wrong_predicate": wrong_pred,
                "wrong_subject":   wrong_subj,
                "wrong_object":    wrong_obj,
                "subject_not_seen": subj_not_seen,
                "object_not_seen":  obj_not_seen,
                "missed_relation":  missed,
            })

        # ── Categorise FPs ────────────────────────────────────────────────────
        gold_subjs = {t[0] for t in g}
        gold_objs  = {t[2] for t in g}
        for (A, r, B) in p - g:
            wrong_pred = any(t[0] == A and t[2] == B for t in g)
            wrong_subj = any(t[1] == r and t[2] == B for t in g)
            wrong_obj  = any(t[0] == A and t[1] == r for t in g)
            subj_absent = A not in gold_subjs
            obj_absent  = B not in gold_objs
            hallucinated = not any([wrong_pred, wrong_subj, wrong_obj, subj_absent, obj_absent])
            fp_categories.append({
                "pmid": pmid, "subj": A, "pred": r, "obj": B,
                "wrong_predicate":  wrong_pred,
                "wrong_subject":    wrong_subj,
                "wrong_object":     wrong_obj,
                "subject_not_in_gold": subj_absent,
                "object_not_in_gold":  obj_absent,
                "hallucinated":        hallucinated,
            })

    return pd.DataFrame(fn_categories), pd.DataFrame(fp_categories)


fn_decomp, fp_decomp = decompose_errors(dev_gold, re_622_3ens)

fn_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
           "subject_not_seen", "object_not_seen", "missed_relation"]
fp_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
           "subject_not_in_gold", "object_not_in_gold", "hallucinated"]

fn_totals = fn_decomp[fn_cols].sum().sort_values(ascending=False)
fp_totals = fp_decomp[fp_cols].sum().sort_values(ascending=False)

print("\nFN error decomposition (counts, can overlap):")
print(fn_totals.to_string())
save_tex(fn_totals.to_frame("count"), "re_fn_decomposition.tex")
print(f"  Total FNs: {len(fn_decomp)}")
print("\nFP error decomposition (counts, can overlap):")
print(fp_totals.to_string())
save_tex(fp_totals.to_frame("count"), "re_fp_decomposition.tex")
print(f"  Total FPs: {len(fp_decomp)}")

# breakdown by predicate
print("\nFN error type by predicate:")
fn_by_pred = fn_decomp.groupby("pred")[fn_cols].sum()
fn_by_pred["total_fn"] = fn_by_pred.sum(axis=1)
print(fn_by_pred.sort_values("total_fn", ascending=False).to_string())
save_tex(fn_by_pred.sort_values("total_fn", ascending=False), "re_fn_by_predicate.tex")

print("\nFP error type by predicate:")
fp_by_pred_decomp = fp_decomp.groupby("pred")[fp_cols].sum()
fp_by_pred_decomp["total_fp"] = fp_by_pred_decomp.sum(axis=1)
print(fp_by_pred_decomp.sort_values("total_fp", ascending=False).to_string())
save_tex(fp_by_pred_decomp.sort_values("total_fp", ascending=False), "re_fp_by_predicate.tex")

# ── Fig — FN error decomposition bar chart ────────────────────────────────────
labels_fn = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
             "subject\nnot seen", "object\nnot seen", "missed\nrelation"]
labels_fp = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
             "subject\nnot in gold", "object\nnot in gold", "hallucinated"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(labels_fn, [fn_totals.get(c, 0) for c in fn_cols], color="#1f77b4")
axes[0].set_ylabel("Count  (FNs can appear in multiple categories)")
axes[0].set_title("False Negatives — error component")

axes[1].bar(labels_fp, [fp_totals.get(c, 0) for c in fp_cols], color="#d62728")
axes[1].set_ylabel("Count  (FPs can appear in multiple categories)")
axes[1].set_title("False Positives — error component")

fig.suptitle("RE — Error decomposition by component")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_error_decomposition.pdf"), bbox_inches="tight")
plt.close(fig)
print("\n[saved] re_error_decomposition.pdf")

# ── Fig — error type stacked by predicate (FNs) ───────────────────────────────
fn_stack = fn_decomp.groupby("pred")[fn_cols].sum()
fn_stack = fn_stack.loc[fn_stack.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(12, 5))
fn_stack.plot(kind="bar", stacked=True, ax=ax,
              colormap="tab10", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Predicate"); ax.set_ylabel("FN count")
ax.set_title("RE — FN error type per predicate")
ax.legend(loc="upper right", fontsize=8)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_fn_error_type_per_predicate.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_fn_error_type_per_predicate.pdf")

# ── Fig — error type stacked by predicate (FPs) ───────────────────────────────
fp_stack = fp_decomp.groupby("pred")[fp_cols].sum()
fp_stack = fp_stack.loc[fp_stack.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(12, 5))
fp_stack.plot(kind="bar", stacked=True, ax=ax,
              colormap="tab10", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Predicate"); ax.set_ylabel("FP count")
ax.set_title("RE — FP error type per predicate")
ax.legend(loc="upper right", fontsize=8)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_fp_error_type_per_predicate.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_fp_error_type_per_predicate.pdf")

# ── Fig 7b — predicate P vs R scatter ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(pred_agg["recall"], pred_agg["precision"], c=pred_agg["f1"],
                cmap="RdYlGn", s=pred_agg["gold"]*8+40, alpha=0.85,
                edgecolors="grey", linewidths=0.5, vmin=0, vmax=1)
for _, row in pred_agg.iterrows():
    ax.annotate(row["pred"], (row["recall"], row["precision"]),
                textcoords="offset points", xytext=(5, 3), fontsize=7)
plt.colorbar(sc, ax=ax, label="F1")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.05, 1.15)
ax.set_title("Predicate Precision vs Recall\n(bubble size ∝ gold count)")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_pr_scatter.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_predicate_pr_scatter.pdf")

# ── Fig 8 — FP vs FN per predicate ───────────────────────────────────────────
fp_by_pred = fp_df.groupby("predicate")["count"].sum()
fn_by_pred = fn_df.groupby("predicate")["count"].sum()
all_preds  = sorted(set(fp_by_pred.index) | set(fn_by_pred.index))
fp_vals = [fp_by_pred.get(p, 0) for p in all_preds]
fn_vals = [fn_by_pred.get(p, 0) for p in all_preds]

x = np.arange(len(all_preds)); w = 0.38
fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x - w/2, fp_vals, w, label="False Positives (over-predicted)", color="#d62728")
ax.bar(x + w/2, fn_vals, w, label="False Negatives (under-predicted)", color="#1f77b4")
ax.set_xticks(x); ax.set_xticklabels(all_preds, rotation=45, ha="right")
ax.set_ylabel("Count"); ax.legend()
ax.set_title("RE — FP vs FN per predicate")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_fp_fn_per_predicate.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_fp_fn_per_predicate.pdf")

# ── Fig 8 — net error per predicate ──────────────────────────────────────────
net = {p: fp_by_pred.get(p, 0) - fn_by_pred.get(p, 0) for p in all_preds}
fig, ax = plt.subplots(figsize=(11, 4))
colors = ["#d62728" if v > 0 else "#1f77b4" for v in net.values()]
ax.bar(all_preds, list(net.values()), color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("FP − FN  (+ over-predicted, − under-predicted)")
ax.set_title("Net prediction error per predicate")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_net_error_per_predicate.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_net_error_per_predicate.pdf")

# ── Fig 9 — gold count heatmaps ───────────────────────────────────────────────
def pivot_heatmap(df, row_col, col_col, val_col, title, fname, figsize=(14, 7)):
    pivot = df.pivot_table(index=row_col, columns=col_col, values=val_col, aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pivot, annot=True, fmt="d", cmap="Blues", linewidths=0.3, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {fname}")

pivot_heatmap(pc, "subj", "pred", "gold", "Gold counts: subject_label × predicate", "re_gold_subj_pred.pdf")
pivot_heatmap(pc, "pred", "obj",  "gold", "Gold counts: predicate × object_label",  "re_gold_pred_obj.pdf")
pivot_heatmap(fp_df, "subject_label", "predicate", "count", "FP counts: subject_label × predicate", "re_fp_subj_pred.pdf")
pivot_heatmap(fn_df, "subject_label", "predicate", "count", "FN counts: subject_label × predicate", "re_fn_subj_pred.pdf")

# ── Fig 10 — per-document F1 distribution ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(per_doc["f1"], bins=20, color="steelblue", edgecolor="white")
axes[0].set_xlabel("F1"); axes[0].set_ylabel("Documents"); axes[0].set_title("Per-document F1 distribution")
axes[1].scatter(per_doc["gold"], per_doc["f1"], alpha=0.7, c=per_doc["f1"], cmap="RdYlGn", edgecolors="grey")
axes[1].set_xlabel("Gold triples in document"); axes[1].set_ylabel("F1")
axes[1].set_title("F1 vs number of gold triples")
plt.suptitle("RE — Per-document metrics")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_per_doc_f1.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_per_doc_f1.pdf")

# ── Fig 11 — 3-model vs 5-model ensemble comparison ──────────────────────────
pc5 = r5["per_class"]
compare = r3["per_class"][["triple","f1"]].merge(pc5[["triple","f1"]], on="triple", suffixes=("_3ens","_5ens"))
compare["f1_delta"] = compare["f1_3ens"] - compare["f1_5ens"]
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(compare["f1_5ens"], compare["f1_3ens"], alpha=0.8, s=60, color="steelblue")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
ax.set_xlabel("F1 — 5-model ensemble"); ax.set_ylabel("F1 — 3-model ensemble")
ax.set_title("Per-triple F1: 3 vs 5 model ensemble")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_3vs5_ensemble.pdf"), bbox_inches="tight")
plt.close(fig)
print("[saved] re_3vs5_ensemble.pdf")

better3 = compare[compare["f1_delta"] >  0.05][["triple","f1_3ens","f1_5ens","f1_delta"]]
better5 = compare[compare["f1_delta"] < -0.05][["triple","f1_3ens","f1_5ens","f1_delta"]]
if not better3.empty:
    print("\nTriples where 3-model ensemble is better (Δ > 0.05):")
    print(better3.round(3).to_string(index=False))
if not better5.empty:
    print("\nTriples where 5-model ensemble is better (Δ < -0.05):")
    print(better5.round(3).to_string(index=False))

print("\n" + "="*70)
print(f"All figures saved to {OUT_DIR}/")
print("="*70)
