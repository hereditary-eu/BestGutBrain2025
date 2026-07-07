# %% [markdown]
# # RE Task 6.2.3 — Mention-Based Relation Extraction
#
# **Task definition**: Given a document, identify the actual entity mentions involved
# in each relation and predict the relation type.  A relation is expressed as a triple
# `(entityMention1 ; relationLabel ; entityMention2)`, where the mentions are the
# exact text spans from the document.
#
# This is strictly harder than task **6.2.2** (tag-based RE), which only requires
# predicting the label-type triple `(entityLabel1 ; relationLabel ; entityLabel2)`.
# In 6.2.3 you must also resolve *which specific mentions* participate in the relation.
#
# **What our system can and cannot do**
#
# Our RE pipeline (NER ensemble → 6.2.2 RE ensemble) was not trained for 6.2.3.
# To estimate performance we derive mention-level predictions by the *Cartesian-product*
# heuristic: for every predicted tag-based triple `(A, p, B)` in a document, we emit
# all pairs `(span_a, p, span_b)` where `span_a` is any NER-predicted entity with
# label `A` and `span_b` any NER-predicted entity with label `B`.  This maximises
# recall at the cost of precision.
#
# **Sections**
# 1. Gold 6.2.3 data — counts, expansion factor vs 6.2.2, span diversity
# 2. NER span coverage of gold mention pairs
# 3. Derived predictions — evaluation summary
# 4. Per-predicate analysis
# 5. FN analysis — what mention pairs do we miss and why?
# 6. FP analysis — why is precision so low?
# 7. Verdict

# %%
import json, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict

REPO_ROOT  = os.path.abspath("..")
OUT_DIR    = os.path.join(REPO_ROOT, "notebooks2", "figures")
TABLES_DIR = os.path.join(REPO_ROOT, "notebooks2", "tables")
os.makedirs(OUT_DIR,    exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

matplotlib.rcParams.update({"font.size": 13})

DEV_GOLD_PATH = os.path.join(REPO_ROOT, "data", "Annotations", "Dev", "json_format", "dev.json")
NER_ENS_PATH  = os.path.join(REPO_ROOT, "data_inference_results_new", "entity_ensemble", "9-entity-ensemble.json")
RE_ENS_PATH   = os.path.join(REPO_ROOT, "data_inference_results_new", "re_622_3ensemble", "3-ensemble.json")

with open(DEV_GOLD_PATH) as f: dev_gold = json.load(f)
with open(NER_ENS_PATH)  as f: ner_ens  = json.load(f)
with open(RE_ENS_PATH)   as f: re_622   = json.load(f)

PREDICATES = sorted({
    r["predicate"]
    for doc in dev_gold.values()
    for r in doc.get("ternary_mention_based_relations", [])
})

def save_tex(df, fname, **kw):
    kw.setdefault("float_format", "%.3f")
    kw.setdefault("na_rep", "—")
    with open(os.path.join(TABLES_DIR, fname), "w") as fh:
        fh.write(df.to_latex(**kw))

# %%
# helper: get gold mention-based triples as a set of (pmid, subj, pred, obj)
gold_mbr = {
    pmid: {(r["subject_text_span"], r["predicate"], r["object_text_span"])
           for r in doc.get("ternary_mention_based_relations", [])}
    for pmid, doc in dev_gold.items()
}
gold_tbr = {
    pmid: {(r["subject_label"], r["predicate"], r["object_label"])
           for r in doc.get("ternary_tag_based_relations", [])}
    for pmid, doc in dev_gold.items()
}

total_mbr = sum(len(v) for v in gold_mbr.values())
total_tbr = sum(len(v) for v in gold_tbr.values())
print(f"Gold triples — tag-based (6.2.2): {total_tbr}")
print(f"Gold triples — mention-based (6.2.3): {total_mbr}")
print(f"Expansion factor: {total_mbr / total_tbr:.2f}×")

# %% [markdown]
# ## 1. Gold Data — 6.2.3 vs 6.2.2
#
# Each tag-based triple `(A_label, predicate, B_label)` in a document maps to one
# or more mention-based triples.  The expansion factor depends on how many distinct
# entity mentions of each type participate in that relation.  Predicates like *affect*
# and *influence* have the highest expansion (up to ~4×) because documents tend to
# mention many DDF variants.

# %%
# Per-predicate expansion
pred_stats = []
for pred in PREDICATES:
    n_tag = sum(
        sum(1 for r in doc.get("ternary_tag_based_relations", []) if r["predicate"] == pred)
        for doc in dev_gold.values()
    )
    n_men = sum(
        sum(1 for r in doc.get("ternary_mention_based_relations", []) if r["predicate"] == pred)
        for doc in dev_gold.values()
    )
    pred_stats.append({"Predicate": pred, "Tag-based": n_tag, "Mention-based": n_men,
                       "Expansion": round(n_men / n_tag, 2) if n_tag > 0 else float("nan")})

pred_df = pd.DataFrame(pred_stats).sort_values("Expansion", ascending=False)
print(pred_df.to_string(index=False))
save_tex(pred_df, "re_623_expansion_per_predicate.tex", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

ax = axes[0]
x = np.arange(len(pred_df))
w = 0.38
ax.bar(x - w/2, pred_df["Tag-based"],     w, label="Tag-based (6.2.2)", color="#4393c3")
ax.bar(x + w/2, pred_df["Mention-based"], w, label="Mention-based (6.2.3)", color="#d6604d")
ax.set_xticks(x)
ax.set_xticklabels(pred_df["Predicate"], rotation=90)
ax.set_ylabel("Triples")
ax.set_title("Triple counts per predicate:\n6.2.2 vs 6.2.3")
ax.legend()

ax2 = axes[1]
colors = ["#d6604d" if v >= 3 else "#4393c3" if v >= 2 else "#92c5de"
          for v in pred_df["Expansion"]]
bars = ax2.bar(x, pred_df["Expansion"], color=colors)
for bar, v in zip(bars, pred_df["Expansion"]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
             f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax2.axhline(total_mbr / total_tbr, color="black", linestyle="--", linewidth=1,
            label=f"Overall mean ({total_mbr/total_tbr:.2f}×)")
ax2.set_xticks(x)
ax2.set_xticklabels(pred_df["Predicate"], rotation=90)
ax2.set_ylabel("Mention-based / Tag-based")
ax2.set_title("Expansion factor per predicate\n(6.2.3 / 6.2.2)")
ax2.legend()

fig.suptitle("RE — Tag-based (6.2.2) vs mention-based (6.2.3) gold triples", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_expansion_factor.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_expansion_factor.pdf")

# %% [markdown]
# ### Unique mention spans per entity label
#
# The number of distinct text spans for each label reflects how ambiguous entity
# resolution is.  *DDF* (178 unique spans) is by far the hardest: any of dozens of
# disease names can appear as a subject or object.

# %%
by_label = defaultdict(set)
for doc in dev_gold.values():
    for r in doc.get("ternary_mention_based_relations", []):
        by_label[r["subject_label"]].add(r["subject_text_span"])
        by_label[r["object_label"]].add(r["object_text_span"])

label_spans_df = pd.DataFrame(
    [{"Entity label": lbl, "Unique mention spans": len(spans)}
     for lbl, spans in sorted(by_label.items(), key=lambda x: -len(x[1]))]
)
print(label_spans_df.to_string(index=False))
save_tex(label_spans_df, "re_623_unique_spans_per_label.tex", index=False)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(label_spans_df["Entity label"], label_spans_df["Unique mention spans"],
              color="#4393c3", edgecolor="white")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)
ax.set_xticklabels(label_spans_df["Entity label"], rotation=45, ha="right")
ax.set_ylabel("Unique text spans")
ax.set_title("Unique entity mention spans per label\n(dev gold, 6.2.3)")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_spans_per_label.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_spans_per_label.pdf")

# %% [markdown]
# ## 2. NER Span Coverage of Gold Mention Pairs
#
# A gold mention-based triple can only become a TP if both entity spans appear in the
# NER ensemble's output with the correct label.  We check this here before even
# considering RE.

# %%
ner_span_set = {
    pmid: {(e["text_span"].lower(), e["label"]) for e in doc.get("entities", [])}
    for pmid, doc in ner_ens.items()
}

cov_rows = []
for pmid, doc in dev_gold.items():
    ner_spans = ner_span_set.get(pmid, set())
    for r in doc.get("ternary_mention_based_relations", []):
        s = (r["subject_text_span"].lower(), r["subject_label"])
        o = (r["object_text_span"].lower(),  r["object_label"])
        s_ok = s in ner_spans
        o_ok = o in ner_spans
        cov_rows.append({
            "pmid":       pmid,
            "predicate":  r["predicate"],
            "subj_span":  r["subject_text_span"],
            "obj_span":   r["object_text_span"],
            "subj_label": r["subject_label"],
            "obj_label":  r["object_label"],
            "subj_in_ner": s_ok,
            "obj_in_ner":  o_ok,
            "both_in_ner": s_ok and o_ok,
        })

cov_df = pd.DataFrame(cov_rows)
n = len(cov_df)
both = cov_df["both_in_ner"].sum()
only_s = (cov_df["subj_in_ner"] & ~cov_df["obj_in_ner"]).sum()
only_o = (~cov_df["subj_in_ner"] & cov_df["obj_in_ner"]).sum()
neither = (~cov_df["subj_in_ner"] & ~cov_df["obj_in_ner"]).sum()

print(f"Gold mention-based triples : {n}")
print(f"  Both spans in NER        : {both}   ({100*both/n:.1f}%)")
print(f"  Only subject in NER      : {only_s}  ({100*only_s/n:.1f}%)")
print(f"  Only object in NER       : {only_o}   ({100*only_o/n:.1f}%)")
print(f"  Neither span in NER      : {neither}   ({100*neither/n:.1f}%)")
print(f"\nUpper-bound recall from NER: {100*both/n:.1f}%")

ner_cov_summary = pd.DataFrame([
    {"NER coverage":    "Both spans found",   "Count": int(both),    "% of gold": round(100*both/n, 1)},
    {"NER coverage":    "Subject only",       "Count": int(only_s),  "% of gold": round(100*only_s/n, 1)},
    {"NER coverage":    "Object only",        "Count": int(only_o),  "% of gold": round(100*only_o/n, 1)},
    {"NER coverage":    "Neither span found", "Count": int(neither), "% of gold": round(100*neither/n, 1)},
])
save_tex(ner_cov_summary, "re_623_ner_span_coverage.tex", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# left: overall pie
ax = axes[0]
sizes  = [both, only_s, only_o, neither]
labels = [f"Both found\n({both}, {100*both/n:.0f}%)",
          f"Subject only\n({only_s}, {100*only_s/n:.0f}%)",
          f"Object only\n({only_o}, {100*only_o/n:.0f}%)",
          f"Neither\n({neither}, {100*neither/n:.0f}%)"]
colors = ["#4dac26", "#fdae61", "#f4a582", "#d62728"]
ax.pie(sizes, labels=labels, colors=colors, startangle=90,
       wedgeprops=dict(edgecolor="white", linewidth=1.5))
ax.set_title("NER span coverage of\ngold 6.2.3 mention pairs")

# right: per-predicate coverage rate
pred_cov = (cov_df.groupby("predicate")["both_in_ner"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "covered", "count": "total"}))
pred_cov["coverage"] = pred_cov["covered"] / pred_cov["total"]
pred_cov = pred_cov.sort_values("coverage")

ax2 = axes[1]
bar_colors = ["#d62728" if v < 0.7 else "#fdae61" if v < 0.85 else "#4dac26"
              for v in pred_cov["coverage"]]
bars = ax2.barh(pred_cov.index, pred_cov["coverage"], color=bar_colors)
ax2.axvline(both / n, color="black", linestyle="--", linewidth=1,
            label=f"Overall ({100*both/n:.0f}%)")
ax2.set_xlabel("Fraction of gold mention pairs where both spans found in NER")
ax2.set_title("NER span coverage per predicate")
ax2.set_xlim(0, 1.05)
for bar, v in zip(bars, pred_cov["coverage"]):
    ax2.text(v + 0.01, bar.get_y() + bar.get_height()/2,
             f"{100*v:.0f}%", va="center", fontsize=9)
ax2.legend()

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_ner_span_coverage.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_ner_span_coverage.pdf")

# %% [markdown]
# ## 3. Derived Predictions — Cartesian Product Strategy
#
# Since our RE model operates at the type level, we derive 6.2.3 predictions as
# follows: for every predicted tag-based triple `(A_label, pred, B_label)` in
# document `d`, emit all pairs `(span_a, pred, span_b)` where
#
# * `span_a` is any NER-predicted entity with label `A` in `d`
# * `span_b` is any NER-predicted entity with label `B` in `d`
#
# This guarantees that any gold mention pair covered by NER **can** be recovered,
# but it also generates every spurious combination.

# %%
def derive_623(ner_data, re_data):
    predictions = {}
    for pmid, re_doc in re_data.items():
        ner_entities = ner_data.get(pmid, {}).get("entities", [])
        by_label = defaultdict(set)
        for e in ner_entities:
            by_label[e["label"]].add(e["text_span"])
        triples = set()
        for rel in re_doc.get("ternary_tag_based_relations", []):
            A, pred, B = rel["subject_label"], rel["predicate"], rel["object_label"]
            for s in by_label[A]:
                for o in by_label[B]:
                    triples.add((s, pred, o))
        predictions[pmid] = triples
    return predictions

pred_623 = derive_623(ner_ens, re_622)

eval_rows = []
for pmid in dev_gold:
    gold = gold_mbr.get(pmid, set())
    pred = pred_623.get(pmid, set())
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    eval_rows.append({"pmid": pmid, "gold": len(gold), "pred": len(pred),
                      "tp": tp, "fp": fp, "fn": fn})

eval_df = pd.DataFrame(eval_rows)
TP = eval_df["tp"].sum(); FP = eval_df["fp"].sum(); FN = eval_df["fn"].sum()
P  = TP / (TP + FP) if (TP + FP) > 0 else 0
R  = TP / (TP + FN) if (TP + FN) > 0 else 0
F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0

print("Derived 6.2.3 predictions (Cartesian product):")
print(f"  Total gold   : {total_mbr}")
print(f"  Total pred   : {int(eval_df['pred'].sum())}")
print(f"  TP={int(TP)}  FP={int(FP)}  FN={int(FN)}")
print(f"  Precision : {P:.3f}")
print(f"  Recall    : {R:.3f}")
print(f"  F1        : {F1:.3f}")

# %% [markdown]
# ## 4. Per-predicate Precision / Recall / F1

# %%
pred_eval = []
for pred in PREDICATES:
    g = sum(sum(1 for s, p, o in gold_mbr.get(pmid, set()) if p == pred)
            for pmid in dev_gold)
    p_ = sum(sum(1 for s, p, o in pred_623.get(pmid, set()) if p == pred)
             for pmid in dev_gold)
    tp_ = sum(
        sum(1 for t in (gold_mbr.get(pmid, set()) & pred_623.get(pmid, set())) if t[1] == pred)
        for pmid in dev_gold
    )
    fp_ = p_ - tp_
    fn_ = g - tp_
    prec = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0
    rec  = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0
    f1_  = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    pred_eval.append({"Predicate": pred, "Gold": g, "Pred": p_,
                      "TP": tp_, "FP": fp_, "FN": fn_,
                      "Precision": round(prec, 3), "Recall": round(rec, 3), "F1": round(f1_, 3)})

pred_eval_df = pd.DataFrame(pred_eval).sort_values("F1", ascending=False)
print(pred_eval_df.to_string(index=False))
save_tex(pred_eval_df, "re_623_per_predicate_metrics.tex", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# left: P / R / F1 per predicate
ax = axes[0]
x = np.arange(len(pred_eval_df))
w = 0.26
ax.bar(x - w, pred_eval_df["Precision"], w, label="Precision", color="#1f77b4")
ax.bar(x,     pred_eval_df["Recall"],    w, label="Recall",    color="#ff7f0e")
ax.bar(x + w, pred_eval_df["F1"],        w, label="F1",        color="#2ca02c")
ax.set_xticks(x)
ax.set_xticklabels(pred_eval_df["Predicate"], rotation=90)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("RE 6.2.3 — Per-predicate Precision / Recall / F1\n(Cartesian-product derivation)")
ax.legend()

# right: TP / FP / FN stacked
ax2 = axes[1]
pred_eval_sorted = pred_eval_df.sort_values("Gold", ascending=False)
x2 = np.arange(len(pred_eval_sorted))
ax2.bar(x2, pred_eval_sorted["TP"], label="TP", color="#4dac26")
ax2.bar(x2, pred_eval_sorted["FN"], label="FN", color="#d62728",
        bottom=pred_eval_sorted["TP"])
ax2.bar(x2, pred_eval_sorted["FP"].clip(upper=200), label="FP (capped at 200)", color="#fdae61",
        bottom=pred_eval_sorted["TP"] + pred_eval_sorted["FN"])
ax2.set_xticks(x2)
ax2.set_xticklabels(pred_eval_sorted["Predicate"], rotation=90)
ax2.set_ylabel("Triples")
ax2.set_title("RE 6.2.3 — TP / FN / FP per predicate\n(FP capped at 200 for readability)")
ax2.legend()

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_per_predicate_metrics.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_per_predicate_metrics.pdf")

# %% [markdown]
# ## 5. FN Analysis — What Do We Miss?
#
# False negatives split into two causes:
# 1. **NER gap**: at least one of the two mention spans was not predicted by NER →
#    the Cartesian product cannot generate the correct pair.
# 2. **Tag-based RE miss**: the NER spans are present but the tag-level triple
#    `(A_label, pred, B_label)` was not predicted by our 6.2.2 ensemble → no
#    Cartesian-product pairs with that predicate are generated at all.

# %%
fn_rows = []
for pmid, doc in dev_gold.items():
    ner_spans = ner_span_set.get(pmid, set())
    re_tag_preds = {(r["subject_label"], r["predicate"], r["object_label"])
                   for r in re_622.get(pmid, {}).get("ternary_tag_based_relations", [])}
    gold = gold_mbr.get(pmid, set())
    pred = pred_623.get(pmid, set())
    for s_text, pred_lbl, o_text in gold - pred:
        rel = next(r for r in doc.get("ternary_mention_based_relations", [])
                   if r["subject_text_span"] == s_text and r["predicate"] == pred_lbl
                   and r["object_text_span"] == o_text)
        s_lbl = rel["subject_label"]; o_lbl = rel["object_label"]
        s_in_ner = (s_text.lower(), s_lbl) in ner_spans
        o_in_ner = (o_text.lower(), o_lbl) in ner_spans
        tag_in_re = (s_lbl, pred_lbl, o_lbl) in re_tag_preds
        if not s_in_ner or not o_in_ner:
            cause = "NER gap"
        elif not tag_in_re:
            cause = "RE tag miss"
        else:
            cause = "other"   # both spans found, tag predicted, but still FN (shouldn't happen)
        fn_rows.append({"pmid": pmid, "subject": s_text, "predicate": pred_lbl,
                        "object": o_text, "subj_label": s_lbl, "obj_label": o_lbl,
                        "subj_in_ner": s_in_ner, "obj_in_ner": o_in_ner,
                        "tag_in_re": tag_in_re, "cause": cause})

fn_df = pd.DataFrame(fn_rows)
cause_counts = fn_df["cause"].value_counts()
print(f"Total FNs: {len(fn_df)}")
print(cause_counts.to_string())
print()
print("FNs by cause and predicate:")
print(fn_df.groupby(["predicate","cause"]).size().unstack(fill_value=0).to_string())
save_tex(fn_df.groupby(["predicate","cause"]).size().unstack(fill_value=0).reset_index(),
         "re_623_fn_by_predicate.tex", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# left: FN cause pie
ax = axes[0]
colors_cause = {"NER gap": "#d62728", "RE tag miss": "#ff7f0e", "other": "#aec7e8"}
ax.pie(cause_counts.values, labels=[f"{k}\n({v})" for k, v in cause_counts.items()],
       colors=[colors_cause[k] for k in cause_counts.index],
       startangle=90, wedgeprops=dict(edgecolor="white", linewidth=1.5))
ax.set_title(f"6.2.3 FN cause breakdown\n(total FN = {len(fn_df)})")

# right: stacked bar by predicate
ax2 = axes[1]
fn_pivot = fn_df.groupby(["predicate","cause"]).size().unstack(fill_value=0)
fn_pivot = fn_pivot.reindex(columns=["NER gap","RE tag miss","other"], fill_value=0)
fn_pivot = fn_pivot.loc[fn_pivot.sum(axis=1) > 0]
fn_pivot = fn_pivot.loc[fn_pivot.sum(axis=1).sort_values(ascending=False).index]
x3 = np.arange(len(fn_pivot))
bottom = np.zeros(len(fn_pivot))
for cause, color in [("NER gap","#d62728"),("RE tag miss","#ff7f0e"),("other","#aec7e8")]:
    vals = fn_pivot.get(cause, pd.Series(0, index=fn_pivot.index)).values
    ax2.bar(x3, vals, label=cause, color=color, bottom=bottom)
    bottom += vals
ax2.set_xticks(x3)
ax2.set_xticklabels(fn_pivot.index, rotation=90)
ax2.set_ylabel("FN count")
ax2.set_title("6.2.3 FN cause per predicate")
ax2.legend()

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_fn_cause.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_fn_cause.pdf")

# %% [markdown]
# ## 6. FP Analysis — Why Is Precision So Low?
#
# With the Cartesian-product strategy, for every predicted tag-level triple
# `(A_label, pred, B_label)` with `k_A` subject mentions and `k_B` object mentions,
# we emit `k_A × k_B` mention-level triples, of which only a few are in the gold.
# The FP count is dominated by predicates with many entity mentions per document.

# %%
fp_rows = []
for pmid, doc in dev_gold.items():
    gold = gold_mbr.get(pmid, set())
    pred = pred_623.get(pmid, set())
    for s_text, pred_lbl, o_text in pred - gold:
        fp_rows.append({"pmid": pmid, "subject": s_text, "predicate": pred_lbl, "object": o_text})

fp_df = pd.DataFrame(fp_rows)
fp_per_pred = fp_df["predicate"].value_counts().rename("FP count")

# FP:TP ratio
fp_tp = pd.DataFrame({
    "FP": fp_per_pred,
    "TP": pd.Series({row["Predicate"]: row["TP"] for _, row in pred_eval_df.iterrows()})
}).fillna(0)
fp_tp["FP:TP ratio"] = (fp_tp["FP"] / fp_tp["TP"].replace(0, np.nan)).round(1)
fp_tp = fp_tp.sort_values("FP", ascending=False)
print("FP count and FP:TP ratio per predicate:")
print(fp_tp.to_string())
save_tex(fp_tp.reset_index().rename(columns={"index": "Predicate"}),
         "re_623_fp_per_predicate.tex")

# %%
# How many NER entities per label per document? (source of Cartesian explosion)
ner_counts_per_label = defaultdict(list)
for pmid in dev_gold:
    ner_doc = ner_ens.get(pmid, {}).get("entities", [])
    from collections import Counter as Ctr
    label_cnt = Ctr(e["label"] for e in ner_doc)
    for lbl, cnt in label_cnt.items():
        ner_counts_per_label[lbl].append(cnt)

print("\nMean NER entity count per label per document (for docs where that label appears):")
label_density = {lbl: np.mean(counts) for lbl, counts in ner_counts_per_label.items()}
for lbl, mean in sorted(label_density.items(), key=lambda x: -x[1]):
    print(f"  {lbl:30s}: {mean:.2f}")

# %%
fig, ax = plt.subplots(figsize=(13, 5))
fp_by_pred = pred_eval_df.set_index("Predicate")[["TP","FP"]].sort_values("FP", ascending=False)
x4 = np.arange(len(fp_by_pred))
ax.bar(x4, fp_by_pred["TP"], label="TP", color="#4dac26")
ax.bar(x4, fp_by_pred["FP"], label="FP", color="#fdae61", bottom=fp_by_pred["TP"])
for i, (_, row) in enumerate(fp_by_pred.iterrows()):
    ratio = row["FP"] / row["TP"] if row["TP"] > 0 else float("inf")
    ax.text(i, row["TP"] + row["FP"] + 5,
            f'{ratio:.0f}:1' if ratio != float("inf") else "∞",
            ha="center", va="bottom", fontsize=8)
ax.set_xticks(x4)
ax.set_xticklabels(fp_by_pred.index, rotation=90)
ax.set_ylabel("Triples")
ax.set_title("RE 6.2.3 — TP vs FP per predicate\n(ratio = FP per TP shown above bars)")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_fp_tp_per_predicate.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_fp_tp_per_predicate.pdf")

# %% [markdown]
# ## 7. Verdict
#
# | Metric | Tag-based 6.2.2 | Mention-based 6.2.3 (derived) |
# |---|---|---|
# | Gold triples | 230 | 560 |
# | TP | — | — |
# | Precision | — | — |
# | Recall | — | — |
# | F1 | — | — |
#
# (Values filled in below.)
#
# **Why the system cannot do 6.2.3 properly**
#
# 1. The RE model was trained on type-level (tag-based) targets — it never learns
#    which specific entity mentions are involved in a relation.
# 2. The Cartesian-product expansion produces ~34× more predictions than gold,
#    crushing precision to ~5 %.
# 3. Even with perfect tag-based predictions, the Cartesian expansion would still
#    yield high FP counts for predicates like *affect* and *influence* where many
#    DDF mentions co-occur with a DDF or microbiome subject.
# 4. Solving 6.2.3 properly requires a model that either operates directly on
#    mention spans (e.g. span-pair classification) or uses cross-attention to
#    select which entity pairs are related.

# %%
# Pull 6.2.2 performance from earlier computation
from collections import defaultdict as ddict

gold_tbr_list = [(pmid, r["subject_label"], r["predicate"], r["object_label"])
                 for pmid, doc in dev_gold.items()
                 for r in doc.get("ternary_tag_based_relations", [])]
pred_tbr_set = {
    pmid: {(r["subject_label"], r["predicate"], r["object_label"])
           for r in doc.get("ternary_tag_based_relations", [])}
    for pmid, doc in re_622.items()
}
tp_tag = sum(1 for pmid, A, p, B in gold_tbr_list if (A,p,B) in pred_tbr_set.get(pmid, set()))
fp_tag = sum(len(pred_tbr_set.get(pmid,set()) - {(A,p,B) for _,A,p,B in gold_tbr_list if _==pmid})
             for pmid in dev_gold)
fn_tag = total_tbr - tp_tag
prec_tag = tp_tag / (tp_tag + fp_tag) if (tp_tag + fp_tag) > 0 else 0
rec_tag  = tp_tag / (tp_tag + fn_tag) if (tp_tag + fn_tag) > 0 else 0
f1_tag   = 2*prec_tag*rec_tag/(prec_tag+rec_tag) if (prec_tag+rec_tag) > 0 else 0

verdict_df = pd.DataFrame([
    {"Task": "6.2.2 tag-based", "Gold": total_tbr, "Pred": int(sum(len(v) for v in pred_tbr_set.values())),
     "TP": tp_tag, "FP": fp_tag, "FN": fn_tag,
     "Precision": round(prec_tag,3), "Recall": round(rec_tag,3), "F1": round(f1_tag,3)},
    {"Task": "6.2.3 mention-based (derived)", "Gold": total_mbr,
     "Pred": int(eval_df["pred"].sum()),
     "TP": int(TP), "FP": int(FP), "FN": int(FN),
     "Precision": round(P,3), "Recall": round(R,3), "F1": round(F1,3)},
])
print("\nComparison — 6.2.2 vs derived 6.2.3:")
print(verdict_df.to_string(index=False))
save_tex(verdict_df, "re_623_vs_622_comparison.tex", index=False)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
x5   = np.arange(3)
w5   = 0.35
prf  = [["Precision","Recall","F1"],
        [prec_tag, rec_tag, f1_tag],
        [P, R, F1]]
ax.bar(x5 - w5/2, prf[1], w5, label="6.2.2 tag-based",         color="#4393c3")
ax.bar(x5 + w5/2, prf[2], w5, label="6.2.3 mention (derived)", color="#d6604d")
ax.set_xticks(x5)
ax.set_xticklabels(prf[0])
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("RE — 6.2.2 (tag-based) vs 6.2.3 (mention-based, derived)\nDev set")
ax.legend()
for i, (v1, v2) in enumerate(zip(prf[1], prf[2])):
    ax.text(i - w5/2, v1 + 0.02, f"{v1:.3f}", ha="center", fontsize=9)
    ax.text(i + w5/2, v2 + 0.02, f"{v2:.3f}", ha="center", fontsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "re_623_vs_622.pdf"), bbox_inches="tight")
plt.show()
print("[saved] re_623_vs_622.pdf")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"  6.2.2 F1: {f1_tag:.3f}  (P={prec_tag:.3f}, R={rec_tag:.3f})")
print(f"  6.2.3 F1: {F1:.3f}  (P={P:.3f}, R={R:.3f})  [Cartesian-product derivation]")
print(f"\n  The Cartesian product generates {int(eval_df['pred'].sum())} predictions")
print(f"  for {total_mbr} gold triples — a {int(eval_df['pred'].sum())/total_mbr:.1f}× over-generation.")
print(f"\n  FNs: {int(FN)} total")
fn_cause_str = fn_df['cause'].value_counts().to_string()
for line in fn_cause_str.split('\n'):
    print(f"    {line}")
print(f"\n  Upper-bound 6.2.3 recall (if NER covers all spans): {100*both/n:.1f}%")
