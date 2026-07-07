# %% [markdown]
# # RE 6.2.2 Evaluation — New Models on Dev Set
#
# Evaluates the 3 individual RE models (from `paralel_task.sh`) and their
# 3-model relation-level majority-vote ensemble against the dev-set gold annotations.
#
# NER input to RE: `data_inference_results_new/entity_ensemble/9-entity-ensemble.json`
# RE individual predictions: `data_inference_results_new/re_622_individual/`
# RE ensemble: `data_inference_results_new/re_622_3ensemble/3-ensemble.json`
# Ground truth: `data/Annotations/Dev/json_format/dev.json`
#
# **Matching rule:** a predicted triple `(subject_label, predicate, object_label)` is a TP
# iff the identical triple appears in the gold set of the same document.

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

DEV_GOLD_PATH = os.path.join(REPO_ROOT, "data", "Annotations", "Dev", "json_format", "dev.json")
RE_INDIV_DIR  = os.path.join(REPO_ROOT, "data_inference_results_new", "re_622_individual")
RE_ENS_PATH   = os.path.join(REPO_ROOT, "data_inference_results_new", "re_622_3ensemble", "3-ensemble.json")

RELATION_LABELS = [
    "administered", "affect", "change abundance", "change effect",
    "change expression", "compared to", "impact", "influence", "interact",
    "is a", "is linked to", "located in", "part of", "produced by",
    "strike", "target", "used by",
]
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

re_individual = {}
for path in sorted(glob.glob(os.path.join(RE_INDIV_DIR, "*.json"))):
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path) as f:
        re_individual[name] = json.load(f)

with open(RE_ENS_PATH) as f:
    re_ensemble = json.load(f)

print(f"Dev gold documents : {len(dev_gold)}")
print(f"Individual RE models: {len(re_individual)}")
for name in sorted(re_individual):
    print(f"  {name}")
print(f"RE ensemble docs   : {len(re_ensemble)}")


# %% [markdown]
# ## 2. Evaluation functions

# %%
def _re_short_name(filename: str) -> str:
    """Convert 622_re_BioLinkBERT-base_p1.5g1.5s1b0.75_Truerro_10nsm_seed2 to a readable label."""
    parts = filename.split("_")
    model = parts[2] if len(parts) > 2 else filename
    # extract weight signature
    wt_match = re.search(r"_(p[\d.,]+[^_]+)", filename)
    wt = wt_match.group(1) if wt_match else ""
    seed_match = re.search(r"seed(\d+)", filename)
    seed = {"2": "W 1", "3": "W 2"}.get(seed_match.group(1), f"seed{seed_match.group(1)}") if seed_match else ""
    return f"{model}\n{wt} {seed}".strip()


def compute_622_metrics(gold_data: dict, pred_data: dict):
    """
    Compute micro P/R/F1 for subtask 6.2.2 (ternary tag-based RE).

    Returns dict with overall metrics, per-predicate, per-triple, per-doc DataFrames,
    and raw FP/FN counters.
    """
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

    tp_triples = Counter(); fp_triples = Counter(); fn_triples = Counter()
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
                              "fp_list": sorted(p - g), "fn_list": sorted(g - p)})

    total_tp = sum(tp_triples.values())
    total_fp = sum(fp_triples.values())
    total_fn = sum(fn_triples.values())
    micro_p  = total_tp / (total_tp + total_fp + 1e-10)
    micro_r  = total_tp / (total_tp + total_fn + 1e-10)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-10)

    # per-predicate aggregation
    pred_tp = Counter(); pred_fp = Counter(); pred_fn = Counter()
    for (s, r, o), c in tp_triples.items(): pred_tp[r] += c
    for (s, r, o), c in fp_triples.items(): pred_fp[r] += c
    for (s, r, o), c in fn_triples.items(): pred_fn[r] += c
    pred_agg_rows = []
    for r in sorted(set(pred_tp) | set(pred_fp) | set(pred_fn)):
        tp_ = pred_tp[r]; fp_ = pred_fp[r]; fn_ = pred_fn[r]
        p_ = tp_ / (tp_ + fp_ + 1e-10)
        r_ = tp_ / (tp_ + fn_ + 1e-10)
        f1_ = 2 * p_ * r_ / (p_ + r_ + 1e-10)
        pred_agg_rows.append({"predicate": r, "tp": tp_, "fp": fp_, "fn": fn_,
                               "gold": tp_ + fn_, "precision": p_, "recall": r_, "f1": f1_})
    per_predicate = pd.DataFrame(pred_agg_rows).sort_values("f1", ascending=False)

    # per-triple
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


# %% [markdown]
# ## 3. Compute metrics for all models

# %%
results = {}
for name, preds in re_individual.items():
    results[name] = compute_622_metrics(dev_gold, preds)
results["3-ensemble"] = compute_622_metrics(dev_gold, re_ensemble)

rows = []
for name, res in results.items():
    label = "3-ensemble" if name == "3-ensemble" else _re_short_name(name).replace("\n", " ")
    ov = res["overall"]
    rows.append({"model": name, "label": label,
                 "precision": ov["precision"], "recall": ov["recall"], "f1": ov["f1"],
                 "tp": ov["tp"], "fp": ov["fp"], "fn": ov["fn"]})

summary = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
print("Overall P / R / F1:")
print(summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4).to_string(index=False))
save_tex(summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4), "re_model_summary.tex", index=False)


# %% [markdown]
# ## 4. Model comparison — P / R / F1

# %%
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(summary))
w = 0.25
labels_short = summary["label"].tolist()

ax.bar(x - w, summary["precision"], w, label="Precision", color="#4575b4")
ax.bar(x,     summary["recall"],    w, label="Recall",    color="#74add1")
bars = ax.bar(x + w, summary["f1"], w, label="F1", color="#fdae61", edgecolor="black", linewidth=0.7)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(labels_short, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("RE — Per-model Precision / Recall / F1\n(individual models + ensemble)")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_model_comparison.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 5. Per-predicate metrics — ensemble

# %%
ens_pp = results["3-ensemble"]["per_predicate"].copy()

# Add predicates with zero gold occurrences in this test set
seen_preds = set(ens_pp["predicate"])
for r in RELATION_LABELS:
    if r not in seen_preds:
        ens_pp = pd.concat([ens_pp, pd.DataFrame([{
            "predicate": r, "tp": 0, "fp": 0, "fn": 0,
            "gold": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0
        }])], ignore_index=True)

# Canonical RELATION_LABELS order
ens_pp = ens_pp.set_index("predicate").reindex(RELATION_LABELS).reset_index().fillna(0)
ens_pp[["tp", "fp", "fn", "gold"]] = ens_pp[["tp", "fp", "fn", "gold"]].astype(int)
print("Per-predicate metrics (3-ensemble):")
print(ens_pp[["predicate", "gold", "tp", "fp", "fn", "precision", "recall", "f1"]].round(3).to_string(index=False))
save_tex(ens_pp[["predicate", "gold", "tp", "fp", "fn", "precision", "recall", "f1"]].round(3), "re_predicate_metrics.tex", index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# P / R / F1 bars — canonical order
x = np.arange(len(ens_pp)); w = 0.25
axes[0].barh(x - w, ens_pp["precision"], w, label="Precision", color="#4575b4")
axes[0].barh(x,     ens_pp["recall"],    w, label="Recall",    color="#74add1")
axes[0].barh(x + w, ens_pp["f1"],        w, label="F1",        color="#fdae61",
             edgecolor="black", linewidth=0.5)
axes[0].set_yticks(x)
axes[0].set_yticklabels(ens_pp["predicate"], fontsize=9)
axes[0].set_xlim(0, 1.1); axes[0].set_xlabel("Score")
axes[0].set_title("Predicate P / R / F1 (canonical order)"); axes[0].legend()

# F1 with gold count annotation — canonical order
colors = plt.cm.RdYlGn(ens_pp["f1"].values)
bars = axes[1].barh(ens_pp["predicate"], ens_pp["f1"], color=colors)
for bar, gold, fp_, fn_ in zip(bars, ens_pp["gold"], ens_pp["fp"], ens_pp["fn"]):
    axes[1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"gold={gold}  FP={fp_}  FN={fn_}", va="center", fontsize=7)
axes[1].set_xlim(0, 1.4); axes[1].set_xlabel("F1")
axes[1].set_title("Predicate F1 with error counts")

plt.suptitle("RE — Per-predicate metrics")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_metrics.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 6. Per-predicate F1 heatmap — all models

# %%
pred_f1_matrix = {}
for name, res in results.items():
    label = "3-ensemble" if name == "3-ensemble" else _re_short_name(name).replace("\n", " ")
    pp = res["per_predicate"].set_index("predicate")["f1"]
    pred_f1_matrix[label] = {r: pp.get(r, 0.0) for r in RELATION_LABELS}

heatmap_df = pd.DataFrame(pred_f1_matrix, index=RELATION_LABELS)
# Rows in canonical RELATION_LABELS order
heatmap_df = heatmap_df.reindex(RELATION_LABELS)

fig, ax = plt.subplots(figsize=(max(10, len(heatmap_df.columns) * 2), 8))
sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.3, ax=ax, vmin=0, vmax=1)
ax.set_xlabel("Model"); ax.set_ylabel("Predicate")
ax.set_title("RE — F1 per predicate × model")
ax.tick_params(axis="x", rotation=90)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_model_heatmap.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 7. Error decomposition — FP/FN categories (ensemble)

# %%
def decompose_errors(gold_data, pred_data):
    """Classify each FN and FP triple into causal categories."""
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
        g = gold_sets.get(pmid, set())
        p = pred_sets.get(pmid, set())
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

    return pd.DataFrame(fn_rows), pd.DataFrame(fp_rows)


fn_decomp, fp_decomp = decompose_errors(dev_gold, re_ensemble)

fn_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
           "subject_not_seen", "object_not_seen", "missed_relation"]
fp_cols = ["wrong_predicate", "wrong_subject", "wrong_object",
           "subject_not_in_gold", "object_not_in_gold", "hallucinated"]

print(f"Total FNs: {len(fn_decomp)}")
print("FN error breakdown:")
print(fn_decomp[fn_cols].sum().sort_values(ascending=False).to_string())
save_tex(fn_decomp[fn_cols].sum().sort_values(ascending=False).to_frame("count"), "re_fn_decomposition.tex")

print(f"\nTotal FPs: {len(fp_decomp)}")
print("FP error breakdown:")
print(fp_decomp[fp_cols].sum().sort_values(ascending=False).to_string())
save_tex(fp_decomp[fp_cols].sum().sort_values(ascending=False).to_frame("count"), "re_fp_decomposition.tex")

labels_fn = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
             "subject\nnot seen", "object\nnot seen", "missed\nrelation"]
labels_fp = ["wrong\npredicate", "wrong\nsubject", "wrong\nobject",
             "subject\nnot in gold", "object\nnot in gold", "hallucinated"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fn_vals = [fn_decomp[fn_cols].sum().get(c, 0) for c in fn_cols]
fp_vals = [fp_decomp[fp_cols].sum().get(c, 0) for c in fp_cols]
axes[0].bar(labels_fn, fn_vals, color="#1f77b4")
axes[0].set_ylabel("Count (categories can overlap)"); axes[0].set_title("False Negatives — error component")
axes[1].bar(labels_fp, fp_vals, color="#d62728")
axes[1].set_ylabel("Count (categories can overlap)"); axes[1].set_title("False Positives — error component")
plt.suptitle("RE — Error decomposition")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_error_decomposition.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 8. FP and FN stacked by predicate

# %%
fn_stack = fn_decomp.groupby("pred")[fn_cols].sum()
fn_stack = fn_stack.reindex([r for r in RELATION_LABELS if r in fn_stack.index])
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fn_stack.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab10", edgecolor="white", linewidth=0.5)
axes[0].set_xlabel("Predicate"); axes[0].set_ylabel("FN count")
axes[0].set_title("FN error type per predicate")
axes[0].legend(fontsize=8); axes[0].tick_params(axis="x", rotation=90)

fp_stack = fp_decomp.groupby("pred")[fp_cols].sum()
fp_stack = fp_stack.reindex([r for r in RELATION_LABELS if r in fp_stack.index])
fp_stack.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10", edgecolor="white", linewidth=0.5)
axes[1].set_xlabel("Predicate"); axes[1].set_ylabel("FP count")
axes[1].set_title("FP error type per predicate")
axes[1].legend(fontsize=8); axes[1].tick_params(axis="x", rotation=90)

plt.suptitle("RE — FP/FN per predicate")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_fn_fp_stacked_per_predicate.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 9. Predicate confusion matrix (gold vs predicted predicate on matched entity pairs)

# %%
from collections import defaultdict

COL_LABELS = RELATION_LABELS + ["no link"]

def build_predicate_confusion(gold_data, pred_data):
    """
    For each gold triple (subj, r_gold, obj) in a document:
    - If the identical triple is predicted → r_gold → r_gold (TP)
    - Else if (subj, *, obj) exists in predictions → r_gold → first such pred
    - Else → r_gold → 'no link'
    """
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
                if alternatives:
                    conf[r_g][alternatives[0]] += 1
                else:
                    conf[r_g]["no link"] += 1
    return conf


conf = build_predicate_confusion(dev_gold, re_ensemble)

active_rows = [r for r in RELATION_LABELS if sum(conf[r].values()) > 0]
active_cols = [c for c in COL_LABELS if any(conf[r].get(c, 0) > 0 for r in active_rows)]

conf_matrix = pd.DataFrame(
    [[conf[r].get(c, 0) for c in active_cols] for r in active_rows],
    index=active_rows, columns=active_cols,
)
conf_norm = conf_matrix.div(conf_matrix.sum(axis=1), axis=0).fillna(0)

print("\nPredicate confusion matrix (raw counts):")
print(conf_matrix.to_string())
save_tex(conf_matrix, "re_predicate_confusion_matrix.tex")
save_tex(conf_norm.round(3), "re_predicate_confusion_matrix_norm.tex")

fig, ax = plt.subplots(figsize=(max(12, len(active_cols) * 0.75),
                                max(6, len(active_rows) * 0.6)))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", linewidths=0.3,
            ax=ax, cbar=True)
ax.set_xlabel("Predicted predicate"); ax.set_ylabel("Gold predicate")
ax.tick_params(axis="x", rotation=90)

fig.suptitle("RE — Gold vs predicted predicate\n"
             "'no link' = gold triple with no (subj, obj) prediction in that document", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_confusion_matrix.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 10. Per-document F1 distribution

# %%
per_doc = results["3-ensemble"]["per_doc"]
print(f"\nPer-document statistics (3-ensemble):")
print(f"  Mean F1   : {per_doc['f1'].mean():.4f}")
print(f"  Median F1 : {per_doc['f1'].median():.4f}")
print(f"  Docs F1=1 : {(per_doc['f1'] >= 0.999).sum()}")
print(f"  Docs F1=0 : {(per_doc['f1'] == 0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(per_doc["f1"], bins=20, color="steelblue", edgecolor="white")
axes[0].axvline(per_doc["f1"].mean(), color="red", linewidth=1.5, linestyle="--",
                label=f"mean={per_doc['f1'].mean():.3f}")
axes[0].set_xlabel("F1"); axes[0].set_ylabel("Documents")
axes[0].set_title("Per-document F1 distribution"); axes[0].legend()

axes[1].scatter(per_doc["gold"], per_doc["f1"], alpha=0.7,
                c=per_doc["f1"], cmap="RdYlGn", edgecolors="grey", s=50)
axes[1].set_xlabel("Gold triples in document"); axes[1].set_ylabel("F1")
axes[1].set_title("F1 vs number of gold triples")
plt.suptitle("RE — Per-document metrics")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_per_doc_f1.pdf"), bbox_inches="tight")
plt.show()

print("\nWorst 5 documents:")
for _, row in per_doc.sort_values("f1").head(5).iterrows():
    meta = dev_gold[row["pmid"]]["metadata"]
    print(f"  PMID {row['pmid']}  F1={row['f1']:.3f}  gold={int(row['gold'])}  pred={int(row['pred'])}  "
          f"TP={int(row['tp'])}  FP={int(row['fp'])}  FN={int(row['fn'])}")
    print(f"    {meta['title'][:90]}")
    if row["fp_list"]:
        print("    FPs:", [f"{t[0]}–[{t[1]}]→{t[2]}" for t in row["fp_list"][:3]])
    if row["fn_list"]:
        print("    FNs:", [f"{t[0]}–[{t[1]}]→{t[2]}" for t in row["fn_list"][:3]])


# %% [markdown]
# ## 11. NER error propagation into RE

# %%
# For each gold triple (A, r, B): was the entity-pair (A, B) produced by NER ensemble?
# This tells us how many RE errors come from upstream NER mistakes.

ner_ens_path = os.path.join(REPO_ROOT, "data_inference_results_new", "entity_ensemble", "9-entity-ensemble.json")
with open(ner_ens_path) as f:
    ner_ens = json.load(f)

ner_label_present = {}   # pmid -> set of entity labels predicted by NER
for pmid, doc in ner_ens.items():
    ner_label_present[pmid] = {e["label"] for e in doc.get("entities", [])}

total_gold = 0; ner_covered = 0; ner_missing_subj = 0; ner_missing_obj = 0; ner_missing_both = 0

pred_triple_set = {
    pmid: {(r["subject_label"], r["predicate"], r["object_label"])
           for r in doc.get("ternary_tag_based_relations", [])}
    for pmid, doc in re_ensemble.items()
}

for pmid, gold_doc in dev_gold.items():
    ner_labels = ner_label_present.get(pmid, set())
    for rel in gold_doc["ternary_tag_based_relations"]:
        total_gold += 1
        A, r, B = rel["subject_label"], rel["predicate"], rel["object_label"]
        subj_ok = A in ner_labels
        obj_ok  = B in ner_labels
        if subj_ok and obj_ok:
            ner_covered += 1
        elif not subj_ok and not obj_ok:
            ner_missing_both += 1
        elif not subj_ok:
            ner_missing_subj += 1
        else:
            ner_missing_obj  += 1

print(f"\nNER error propagation into RE (gold triples, total={total_gold}):")
print(f"  Entity pair covered by NER   : {ner_covered}  ({100*ner_covered/total_gold:.1f}%)")
print(f"  Subject label missing in NER : {ner_missing_subj}  ({100*ner_missing_subj/total_gold:.1f}%)")
print(f"  Object label missing in NER  : {ner_missing_obj}   ({100*ner_missing_obj/total_gold:.1f}%)")
print(f"  Both labels missing in NER   : {ner_missing_both}  ({100*ner_missing_both/total_gold:.1f}%)")

labels_ner = ["NER covered", "subject\nmissing", "object\nmissing", "both\nmissing"]
values_ner  = [ner_covered, ner_missing_subj, ner_missing_obj, ner_missing_both]
colors_ner  = ["#4dac26", "#d62728", "#fdae61", "#8b0000"]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(labels_ner, values_ner, color=colors_ner)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
            str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Gold triples")
ax.set_title(f"NER coverage of gold RE entity pairs (n={total_gold})\n"
             "NER covered = both subject and object label predicted for that document")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_ner_coverage.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 12. Predicate label distribution — gold vs predictions
#
# Comparing the normalised frequency of each predicate in the dev gold annotations
# and in the RE ensemble predictions.  Jensen–Shannon divergence quantifies how
# different the two distributions are.

# %%
from scipy.spatial.distance import jensenshannon

all_preds = sorted(RELATION_LABELS)

gold_pred_counts = Counter(
    r["predicate"]
    for doc in dev_gold.values()
    for r in doc.get("ternary_tag_based_relations", [])
)
ens_pred_counts = Counter(
    r["predicate"]
    for doc in re_ensemble.values()
    for r in doc.get("ternary_tag_based_relations", [])
)

gold_total = sum(gold_pred_counts.values())
ens_total  = sum(ens_pred_counts.values())

gold_dist = np.array([gold_pred_counts.get(p, 0) / gold_total for p in all_preds])
ens_dist  = np.array([ens_pred_counts.get(p, 0) / ens_total  for p in all_preds])

jsd = jensenshannon(gold_dist, ens_dist)

dist_df = pd.DataFrame({
    "Predicate":   all_preds,
    "# Dev":       [gold_pred_counts.get(p, 0) for p in all_preds],
    "# Predicted": [ens_pred_counts.get(p, 0)  for p in all_preds],
    "% diff":      [round(100 * (ens_pred_counts.get(p, 0) / ens_total
                                 - gold_pred_counts.get(p, 0) / gold_total), 1)
                    for p in all_preds],
}).sort_values("# Dev", ascending=False).reset_index(drop=True)

print(f"Jensen–Shannon divergence (gold ∥ predictions): {jsd:.4f}")
print()
print(dist_df.to_string(index=False))
save_tex(dist_df, "re_predicate_distribution.tex", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

x = np.arange(len(all_preds))
w = 0.38
ax = axes[0]
ax.bar(x - w/2, [gold_pred_counts.get(p, 0) for p in all_preds], w,
       label="Gold", color="#4393c3", edgecolor="white")
ax.bar(x + w/2, [ens_pred_counts.get(p, 0)  for p in all_preds], w,
       label="Predicted", color="#d6604d", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(all_preds, rotation=90)
ax.set_ylabel("Triple count")
ax.set_title("RE — Predicate counts: gold vs predictions")
ax.legend()

ax2 = axes[1]
diffs = ens_dist - gold_dist
colors = ["#d6604d" if d > 0 else "#4393c3" for d in diffs]
bars = ax2.bar(all_preds, diffs, color=colors, edgecolor="white")
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_xticklabels(all_preds, rotation=90)
ax2.set_ylabel("Predicted freq − Gold freq")
ax2.set_title(f"RE — Predicate frequency difference\n(JSD = {jsd:.4f})")

fig.suptitle("RE — Predicate label distribution: gold vs predictions", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_predicate_distribution.pdf"), bbox_inches="tight")
plt.show()
print(f"[saved] re_predicate_distribution.pdf  (JSD = {jsd:.4f})")


# %% [markdown]
# ## Summary

# %%
print("\n" + "=" * 60)
print("SUMMARY — RE 6.2.2 evaluation on dev set")
print("=" * 60)
print(summary[["label", "precision", "recall", "f1", "tp", "fp", "fn"]].round(4).to_string(index=False))
print(f"\nFigures saved to: {OUT_DIR}/")
