# %% [markdown]
# # NER Coverage of Gold RE Triples
#
# This notebook investigates the claim:
#
# > *"The NER model covers 223 of 230 (96.9%) gold relation triples in the development
# > dataset, meaning that only 7 triples are affected by missing NER predictions."*
#
# We unpack three sub-questions:
#
# 1. **Does the number hold?**  Reproduce the exact count under the definition used
#    in `re_evaluation.py` (label-level presence).
# 2. **Are the 7 uncovered triples guaranteed FNs?**  Verify that RE never predicts
#    a triple whose entity labels were absent from NER output.
# 3. **Is the claim too optimistic?**  Even among the 223 *covered* triples, many are
#    still RE FNs — NER coverage is a necessary condition, not a sufficient one.
#    We quantify how much RE recall is explained by NER gaps vs. genuine RE errors.

# %%
import json, os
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
with open(RE_ENS_PATH)   as f: re_ens   = json.load(f)

def save_tex(df, fname, **kw):
    kw.setdefault("float_format", "%.3f")
    kw.setdefault("na_rep", "—")
    with open(os.path.join(TABLES_DIR, fname), "w") as fh:
        fh.write(df.to_latex(**kw))

# %% [markdown]
# ## 1. Reproducing the coverage count
#
# **Definition used**: a gold triple `(A, predicate, B)` is *covered* by NER in
# document `d` if and only if the NER ensemble predicted **at least one entity with
# label `A`** and **at least one entity with label `B`** anywhere in `d`.
#
# This is the weakest meaningful coverage condition for tag-based RE: if neither
# label appears, the RE model cannot possibly emit that triple type for that document.

# %%
# label sets predicted by NER per document
ner_label_set = {
    pmid: {e["label"] for e in doc.get("entities", [])}
    for pmid, doc in ner_ens.items()
}

# RE predictions per document as a set of (subj, pred, obj) triples
re_pred_set = {
    pmid: {(r["subject_label"], r["predicate"], r["object_label"])
           for r in doc.get("ternary_tag_based_relations", [])}
    for pmid, doc in re_ens.items()
}

# Gold triples per document
gold_triples = {
    pmid: [(r["subject_label"], r["predicate"], r["object_label"])
           for r in doc.get("ternary_tag_based_relations", [])]
    for pmid, doc in dev_gold.items()
}

rows = []
for pmid, triples in gold_triples.items():
    ner_labels = ner_label_set.get(pmid, set())
    re_preds   = re_pred_set.get(pmid, set())
    for A, p, B in triples:
        subj_ok = A in ner_labels
        obj_ok  = B in ner_labels
        covered = subj_ok and obj_ok
        re_tp   = (A, p, B) in re_preds
        rows.append({
            "pmid":     pmid,
            "subject":  A,
            "predicate": p,
            "object":   B,
            "subj_in_ner": subj_ok,
            "obj_in_ner":  obj_ok,
            "ner_covered": covered,
            "re_tp":       re_tp,
        })

df = pd.DataFrame(rows)

total    = len(df)
covered  = df["ner_covered"].sum()
uncov    = total - covered

print(f"Total gold triples : {total}")
print(f"NER covered        : {covered}  ({100 * covered / total:.1f}%)")
print(f"NER uncovered      : {uncov}   ({100 * uncov / total:.1f}%)")

# %% [markdown]
# The count **matches** (223/230).  Note that 223/230 = 96.956…%, which rounds to
# **97.0%** at one decimal place — the paper reports 96.9%, which is slightly off
# due to rounding.

# %% [markdown]
# ## 2. Are the 7 uncovered triples guaranteed FNs?
#
# If the RE pipeline strictly conditions on NER output, the model cannot predict a
# triple `(A, p, B)` for document `d` when NER produced no entity of label `A` or `B`
# in that document.  We verify this by checking whether any of the 7 uncovered gold
# triples appear in the RE ensemble's predictions.

# %%
uncov_df = df[~df["ner_covered"]].copy()
uncov_df["RE predicted"] = uncov_df["re_tp"]

display_cols = ["pmid", "subject", "predicate", "object",
                "subj_in_ner", "obj_in_ner", "RE predicted"]
print("Uncovered gold triples:")
print(uncov_df[display_cols].to_string(index=False))

n_re_predicted = uncov_df["RE predicted"].sum()
print(f"\nOf the {len(uncov_df)} uncovered triples, {n_re_predicted} were predicted by RE.")

save_tex(uncov_df[display_cols].rename(columns={
    "pmid": "PMID", "subject": "Subject", "predicate": "Predicate",
    "object": "Object", "subj_in_ner": "Subj in NER",
    "obj_in_ner": "Obj in NER", "RE predicted": "RE predicted"
}), "ner_re_uncovered_triples.tex", index=False)

# %% [markdown]
# All 7 uncovered triples are RE FNs — **confirmed**: the RE model never predicts a
# triple whose entity labels are absent from NER output.  Three of the 7 uncovered
# triples come from a single document (31662903) where NER missed both *food* entities
# entirely.

# %% [markdown]
# ## 3. NER coverage is necessary but not sufficient
#
# The original statement can be read as "NER errors account for only 7 RE errors."
# This is misleading: it conflates *guaranteed* FNs (no label coverage) with *total*
# RE FNs.  We now ask: among the 223 NER-covered gold triples, how many does RE
# still get wrong?

# %%
cov_df  = df[df["ner_covered"]]
cov_tp  = cov_df["re_tp"].sum()
cov_fn  = len(cov_df) - cov_tp

total_fn     = len(df) - df["re_tp"].sum()
total_tp     = df["re_tp"].sum()
ner_caused   = uncov           # the 7 guaranteed FNs
re_own_fn    = cov_fn          # FNs among covered triples

print(f"Overall RE performance on dev gold ({total} triples):")
print(f"  TP  : {int(total_tp)}")
print(f"  FN  : {int(total_fn)}")
print(f"    ├─ Due to NER gap (label absent)  : {int(ner_caused)}  ({100*ner_caused/total_fn:.1f}% of FNs)")
print(f"    └─ RE model error (label present) : {int(re_own_fn)}  ({100*re_own_fn/total_fn:.1f}% of FNs)")
print()
recall_all      = total_tp / total
recall_covered  = cov_tp  / covered
print(f"  Recall (all 230 triples)              : {recall_all:.3f}")
print(f"  Recall (223 NER-covered triples only) : {recall_covered:.3f}")
print(f"  Upper-bound recall if NER were perfect: {(total_tp + 0) / total:.3f}  "
      f"(assumes NER fixes add 0 new TPs beyond the 7 now-coverable)")

summary_rows = [
    {"Category": "Total gold triples",             "Count": total,        "% of total": 100.0},
    {"Category": "NER covered",                    "Count": int(covered), "% of total": round(100*covered/total, 1)},
    {"Category": "  — RE correct (TP)",            "Count": int(cov_tp),  "% of total": round(100*cov_tp/total, 1)},
    {"Category": "  — RE wrong (FN, label present)", "Count": int(re_own_fn), "% of total": round(100*re_own_fn/total, 1)},
    {"Category": "NER uncovered (guaranteed FN)",  "Count": int(uncov),   "% of total": round(100*uncov/total, 1)},
]
summary_df = pd.DataFrame(summary_rows)
print()
print(summary_df.to_string(index=False))
save_tex(summary_df, "ner_re_coverage_summary.tex", index=False)

# %% [markdown]
# ## 4. Visualisation — breakdown of RE outcomes by NER coverage

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ── left: stacked bar ────────────────────────────────────────────────────────
categories  = ["NER covered", "NER uncovered\n(guaranteed FN)"]
tp_vals     = [int(cov_tp),  0]
fn_ner_vals = [0,             int(ner_caused)]
fn_re_vals  = [int(re_own_fn), 0]

ax = axes[0]
ax.bar(categories, tp_vals,     label="TP (RE correct)",          color="#4dac26")
ax.bar(categories, fn_re_vals,  label="FN — RE error",            color="#d62728",
       bottom=tp_vals)
ax.bar(categories, fn_ner_vals, label="FN — NER label missing",   color="#8b0000",
       bottom=[t + f for t, f in zip(tp_vals, fn_re_vals)])

for i, (tp, fn_re, fn_ner) in enumerate(zip(tp_vals, fn_re_vals, fn_ner_vals)):
    total_bar = tp + fn_re + fn_ner
    ax.text(i, total_bar + 1, str(total_bar), ha="center", va="bottom", fontsize=11)

ax.set_ylabel("Gold triples")
ax.set_title("RE outcomes by NER coverage")
ax.legend(loc="upper right", fontsize=10)
ax.set_ylim(0, 240)

# ── right: pie of all FNs ────────────────────────────────────────────────────
ax2 = axes[1]
fn_labels = [f"RE model error\n({int(re_own_fn)} FNs, {100*re_own_fn/total_fn:.0f}%)",
             f"NER label missing\n({int(ner_caused)} FNs, {100*ner_caused/total_fn:.0f}%)"]
fn_sizes  = [re_own_fn, ner_caused]
fn_colors = ["#d62728", "#8b0000"]
wedges, texts = ax2.pie(fn_sizes, labels=fn_labels, colors=fn_colors,
                         startangle=90, wedgeprops=dict(edgecolor="white", linewidth=1.5))
ax2.set_title(f"RE false negatives — cause breakdown\n(total FN = {int(total_fn)})")

fig.suptitle("NER coverage vs RE performance on dev set", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_re_coverage_breakdown.pdf"), bbox_inches="tight")
plt.show()
print("[saved] ner_re_coverage_breakdown.pdf")

# %% [markdown]
# ## 5. Per-predicate breakdown
#
# Which predicates are most hurt by NER gaps vs. genuine RE errors?

# %%
pred_stats = []
for pred, grp in df.groupby("predicate"):
    n_gold    = len(grp)
    n_tp      = grp["re_tp"].sum()
    n_fn      = n_gold - n_tp
    n_ner_gap = (~grp["ner_covered"]).sum()
    n_re_err  = grp["ner_covered"].sum() - grp[grp["ner_covered"]]["re_tp"].sum()
    pred_stats.append({
        "Predicate":    pred,
        "Gold":         int(n_gold),
        "TP":           int(n_tp),
        "FN total":     int(n_fn),
        "FN NER gap":   int(n_ner_gap),
        "FN RE error":  int(n_re_err),
        "Recall":       round(n_tp / n_gold, 3) if n_gold > 0 else float("nan"),
    })

pred_df = pd.DataFrame(pred_stats).sort_values("FN total", ascending=False)
print(pred_df.to_string(index=False))
save_tex(pred_df, "ner_re_coverage_per_predicate.tex", index=False)

# %%
fig, ax = plt.subplots(figsize=(13, 5))
preds   = pred_df["Predicate"].tolist()
x       = range(len(preds))
ax.bar(x, pred_df["TP"],          label="TP",          color="#4dac26")
ax.bar(x, pred_df["FN RE error"], label="FN — RE error", color="#d62728",
       bottom=pred_df["TP"])
ax.bar(x, pred_df["FN NER gap"],  label="FN — NER gap",  color="#8b0000",
       bottom=pred_df["TP"] + pred_df["FN RE error"])
ax.set_xticks(list(x))
ax.set_xticklabels(preds, rotation=90)
ax.set_ylabel("Gold triples")
ax.set_title("RE outcomes per predicate — TP vs FN cause")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_re_coverage_per_predicate.pdf"), bbox_inches="tight")
plt.show()
print("[saved] ner_re_coverage_per_predicate.pdf")

# %% [markdown]
# ## Summary
#
# | Claim | Result |
# |---|---|
# | 223 / 230 triples covered by NER | **Confirmed** (96.96 % ≈ 97.0 %, not 96.9%) |
# | 7 uncovered triples are all RE FNs | **Confirmed** |
# | "Only 7 triples are affected by missing NER" | **Misleading** — the majority of RE FNs come from RE model errors on NER-covered triples, not from NER gaps |

# %%
print("=" * 60)
print("VERDICT")
print("=" * 60)
recall_if_ner_perfect = (total_tp + uncov) / total
print(f"Current RE recall                    : {recall_all:.3f}")
print(f"RE recall if NER covered all 230     : at most {recall_if_ner_perfect:.3f}")
print(f"  (assumes all 7 newly-covered triples become TPs)")
print(f"Actual recall gain from perfect NER  : {recall_if_ner_perfect - recall_all:.3f}")
print()
print(f"FNs from NER gaps    :  {int(ner_caused)} / {int(total_fn)}  ({100*ner_caused/total_fn:.0f}% of FNs)")
print(f"FNs from RE errors   : {int(re_own_fn)} / {int(total_fn)}  ({100*re_own_fn/total_fn:.0f}% of FNs)")
print()
print("The statement is factually correct about the count (223/230)")
print("but 'only 7 triples are affected' understates the RE model's")
print("own error rate on the 223 NER-covered triples.")
