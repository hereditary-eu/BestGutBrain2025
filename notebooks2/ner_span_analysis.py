# %% [markdown]
# # NER Span Misalignment Analysis — 9-ensemble on Dev Set
#
# Goes beyond exact-match evaluation to examine **how** the ensemble's predictions
# deviate from gold annotations.
#
# **Error taxonomy** (applied to every non-exact-match gold/pred pair in the same
# document and location field):
#
# | Code | Name | Description |
# |------|------|-------------|
# | `exact_wrong_label` | Label confusion | Span boundaries identical, wrong entity type |
# | `pred_subset` | Under-prediction | Predicted span is strictly inside the gold span |
# | `pred_superset` | Over-prediction | Predicted span strictly contains the gold span |
# | `partial_overlap` | Boundary shift | Spans overlap but neither contains the other |
# | `missed` | Completely missed | Gold entity has no overlapping prediction at all |
# | `spurious` | Spurious (FP) | Predicted entity has no overlapping gold at all |

# %%
import os
import json
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import HTML, display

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
NER_ENS_PATH  = os.path.join(REPO_ROOT, "data_inference_results_new", "entity_ensemble", "9-entity-ensemble.json")

ENTITY_LABELS = [
    "anatomical location", "animal", "bacteria", "biomedical technique",
    "chemical", "DDF", "dietary supplement", "drug", "food", "gene",
    "human", "microbiome", "statistical technique",
]

ERROR_ORDER = [
    "exact_wrong_label", "pred_subset", "pred_superset",
    "partial_overlap", "missed", "spurious",
]
ERROR_COLORS = {
    "exact_wrong_label": "#e6ab02",
    "pred_subset":       "#1b9e77",
    "pred_superset":     "#d95f02",
    "partial_overlap":   "#7570b3",
    "missed":            "#e7298a",
    "spurious":          "#66a61e",
}
ERROR_LABELS = {
    "exact_wrong_label": "Wrong label (exact span)",
    "pred_subset":       "Under-prediction (pred ⊂ gold)",
    "pred_superset":     "Over-prediction (pred ⊃ gold)",
    "partial_overlap":   "Boundary shift (partial overlap)",
    "missed":            "Completely missed",
    "spurious":          "Spurious (no gold match)",
}

with open(DEV_GOLD_PATH) as f:
    dev_gold = json.load(f)
with open(NER_ENS_PATH) as f:
    ner_ensemble = json.load(f)

print(f"Dev documents : {len(dev_gold)}")
print(f"Ensemble docs : {len(ner_ensemble)}")


# %% [markdown]
# ## 1. Span overlap utilities

# %%
def span_overlap_type(gs, ge, ps, pe):
    """Classify the relationship between a gold span (gs,ge) and pred span (ps,pe)."""
    ov_s = max(gs, ps)
    ov_e = min(ge, pe)
    if ov_s >= ov_e:
        return "none"
    if gs == ps and ge == pe:
        return "exact"
    if ps >= gs and pe <= ge:
        return "pred_subset"
    if gs >= ps and ge <= pe:
        return "pred_superset"
    return "partial_overlap"


def overlap_fraction(gs, ge, ps, pe):
    """Fraction of the gold span that is covered by the predicted span."""
    ov = max(0, min(ge, pe) - max(gs, ps))
    return ov / max(ge - gs, 1)


def get_text(doc, location):
    """Return the raw text for a given location ('title' or 'abstract')."""
    return doc["metadata"].get(location, "")


def snippet(text, start, end, context=60):
    """Return a plain-text snippet with the span marked by >>> ... <<<."""
    lo = max(0, start - context)
    hi = min(len(text), end + context)
    prefix = ("…" if lo > 0 else "") + text[lo:start]
    span   = text[start:end]
    suffix = text[end:hi] + ("…" if hi < len(text) else "")
    return f"{prefix}>>>{span}<<<{suffix}"


# %% [markdown]
# ## 2. Build the span-level error table

# %%
records = []   # one row per error event

for pmid, gold_doc in dev_gold.items():
    text_map = {
        "title":    get_text(gold_doc, "title"),
        "abstract": get_text(gold_doc, "abstract"),
    }

    gold_entities = gold_doc["entities"]
    pred_entities = ner_ensemble.get(pmid, {}).get("entities", [])

    # Index by (start, end, location) → entity dict
    gold_by_span = {(e["start_idx"], e["end_idx"], e["location"]): e for e in gold_entities}
    pred_by_span = {(e["start_idx"], e["end_idx"], e["location"]): e for e in pred_entities}

    exact_gold_keys = set(gold_by_span) & set(pred_by_span)
    exact_gold_matches = {k for k in exact_gold_keys
                          if gold_by_span[k]["label"] == pred_by_span[k]["label"]}

    # ---- Gold-side: find best-matching pred for each non-exact-TP gold entity ----
    unmatched_gold = set(gold_by_span) - exact_gold_matches
    used_pred_keys  = set()  # track preds already "consumed" by a gold entity

    for gk in unmatched_gold:
        ge = gold_by_span[gk]
        gs, g_end, g_loc, g_lbl = ge["start_idx"], ge["end_idx"], ge["location"], ge["label"]

        # exact span but wrong label
        if gk in pred_by_span and gold_by_span[gk]["label"] != pred_by_span[gk]["label"]:
            pe = pred_by_span[gk]
            records.append({
                "pmid": pmid, "error_type": "exact_wrong_label",
                "gold_label": g_lbl, "pred_label": pe["label"],
                "gold_start": gs, "gold_end": g_end, "location": g_loc,
                "pred_start": gs, "pred_end": g_end,
                "gold_text": ge.get("text_span", ""),
                "pred_text": pe.get("text_span", ""),
                "start_delta": 0, "end_delta": 0,
                "context": snippet(text_map[g_loc], gs, g_end),
            })
            used_pred_keys.add(gk)
            continue

        # overlapping pred spans
        candidates = [
            pk for pk in pred_by_span
            if pk[2] == g_loc and pk not in used_pred_keys
            and span_overlap_type(gs, g_end, pk[0], pk[1]) not in ("none", "exact")
        ]

        if not candidates:
            records.append({
                "pmid": pmid, "error_type": "missed",
                "gold_label": g_lbl, "pred_label": None,
                "gold_start": gs, "gold_end": g_end, "location": g_loc,
                "pred_start": None, "pred_end": None,
                "gold_text": ge.get("text_span", ""),
                "pred_text": None,
                "start_delta": None, "end_delta": None,
                "context": snippet(text_map[g_loc], gs, g_end),
            })
            continue

        # pick best candidate by overlap fraction
        best_pk = max(candidates, key=lambda pk: overlap_fraction(gs, g_end, pk[0], pk[1]))
        pe = pred_by_span[best_pk]
        ov_type = span_overlap_type(gs, g_end, best_pk[0], best_pk[1])
        records.append({
            "pmid": pmid, "error_type": ov_type,
            "gold_label": g_lbl, "pred_label": pe["label"],
            "gold_start": gs, "gold_end": g_end, "location": g_loc,
            "pred_start": best_pk[0], "pred_end": best_pk[1],
            "gold_text": ge.get("text_span", ""),
            "pred_text": pe.get("text_span", ""),
            "start_delta": best_pk[0] - gs,
            "end_delta": best_pk[1] - g_end,
            "context": snippet(text_map[g_loc], gs, g_end),
        })
        used_pred_keys.add(best_pk)

    # ---- Pred-side: spurious predictions (no gold match at all) ----
    unmatched_pred = set(pred_by_span) - exact_gold_matches - used_pred_keys
    for pk in unmatched_pred:
        pe = pred_by_span[pk]
        ps, p_end, p_loc, p_lbl = pe["start_idx"], pe["end_idx"], pe["location"], pe["label"]
        has_overlap = any(
            span_overlap_type(gk[0], gk[1], ps, p_end) not in ("none",)
            for gk in gold_by_span if gk[2] == p_loc
        )
        if not has_overlap:
            records.append({
                "pmid": pmid, "error_type": "spurious",
                "gold_label": None, "pred_label": p_lbl,
                "gold_start": None, "gold_end": None, "location": p_loc,
                "pred_start": ps, "pred_end": p_end,
                "gold_text": None,
                "pred_text": pe.get("text_span", ""),
                "start_delta": None, "end_delta": None,
                "context": snippet(text_map[p_loc], ps, p_end),
            })

df = pd.DataFrame(records)
print(f"Total error events : {len(df)}")
print(df["error_type"].value_counts().to_string())
save_tex(df["error_type"].value_counts().reindex(ERROR_ORDER).fillna(0).astype(int).to_frame("count"), "ner_span_error_counts.tex")


# %% [markdown]
# ## 3. Error type distribution

# %%
counts = df["error_type"].value_counts().reindex(ERROR_ORDER).fillna(0).astype(int)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(
    [ERROR_LABELS[k] for k in ERROR_ORDER],
    [counts[k] for k in ERROR_ORDER],
    color=[ERROR_COLORS[k] for k in ERROR_ORDER],
    edgecolor="white",
)
for bar, k in zip(bars, ERROR_ORDER):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1, str(int(h)),
            ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Count")
ax.set_title("NER — Span error taxonomy")
ax.tick_params(axis="x", rotation=90)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_span_error_counts.pdf"), bbox_inches="tight")
plt.show()

total_gold = sum(len(v["entities"]) for v in dev_gold.values())
total_pred = sum(len(ner_ensemble.get(p, {}).get("entities", [])) for p in dev_gold)
print(f"\nTotal gold entities : {total_gold}")
print(f"Total pred entities : {total_pred}")
print(f"\nError rates (as % of gold):")
for k in ERROR_ORDER:
    if k != "spurious":
        print(f"  {ERROR_LABELS[k]:<40} {counts[k]:>4}  ({100*counts[k]/total_gold:.1f}%)")
print(f"  {ERROR_LABELS['spurious']:<40} {counts['spurious']:>4}  ({100*counts['spurious']/total_pred:.1f}% of pred)")


# %% [markdown]
# ## 4. Per-label error breakdown

# %%
# For gold-side errors (wrong_label, subset, superset, partial, missed): use gold_label
# For spurious: use pred_label
def row_label(row):
    if row["error_type"] == "spurious":
        return row["pred_label"]
    return row["gold_label"]

df["label"] = df.apply(row_label, axis=1)

# Build stacked bar matrix: labels × error_types
label_err = pd.DataFrame(0, index=ENTITY_LABELS, columns=ERROR_ORDER)
for _, row in df.iterrows():
    lbl = row["label"]
    if lbl in ENTITY_LABELS:
        label_err.loc[lbl, row["error_type"]] += 1

fig, ax = plt.subplots(figsize=(14, 6))
bottom = np.zeros(len(ENTITY_LABELS))
x = np.arange(len(ENTITY_LABELS))
for err in ERROR_ORDER:
    vals = label_err[err].values
    ax.bar(x, vals, bottom=bottom, label=ERROR_LABELS[err],
           color=ERROR_COLORS[err], edgecolor="white", linewidth=0.4)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(ENTITY_LABELS, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Error count")
ax.set_title("NER — Error types per entity label")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_span_error_per_label.pdf"), bbox_inches="tight")
plt.show()

# Normalised version (% of all errors for that label)
label_err_norm = label_err.div(label_err.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

fig, ax = plt.subplots(figsize=(14, 6))
bottom = np.zeros(len(ENTITY_LABELS))
for err in ERROR_ORDER:
    vals = label_err_norm[err].values
    ax.bar(x, vals, bottom=bottom, label=ERROR_LABELS[err],
           color=ERROR_COLORS[err], edgecolor="white", linewidth=0.4)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(ENTITY_LABELS, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Proportion of errors")
ax.set_title("NER — Error type proportions per entity label")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_span_error_per_label_norm.pdf"), bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 5. Confusion matrix — near-miss predictions
#
# Rows = gold label, columns = predicted label, for all **non-missed** errors
# (cases where there is a predicted span that overlaps the gold span, even if
# the boundaries or label are wrong).  "spurious" rows use `None` for gold label.

# %%
near_miss_types = {"exact_wrong_label", "pred_subset", "pred_superset", "partial_overlap"}
near_miss_df = df[df["error_type"].isin(near_miss_types)].copy()

cm = pd.DataFrame(0, index=ENTITY_LABELS, columns=ENTITY_LABELS)
for _, row in near_miss_df.iterrows():
    gl, pl = row["gold_label"], row["pred_label"]
    if gl in ENTITY_LABELS and pl in ENTITY_LABELS:
        cm.loc[gl, pl] += 1

annot = pd.DataFrame("", index=ENTITY_LABELS, columns=ENTITY_LABELS)
for r in ENTITY_LABELS:
    for c in ENTITY_LABELS:
        v = cm.loc[r, c]
        if v > 0:
            marker = "*" if r == c else ""
            annot.loc[r, c] = f"{v}{marker}"

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(cm, annot=annot, fmt="s", cmap="YlOrRd",
            linewidths=0.4, ax=ax, vmin=0,
            cbar_kws={"label": "near-miss count"})
for i, lbl in enumerate(ENTITY_LABELS):
    j = ENTITY_LABELS.index(lbl)
    ax.add_patch(mpatches.Rectangle((j, i), 1, 1,
                 fill=True, color="#4dac26", alpha=0.25, zorder=2))
ax.set_title(
    "NER — Near-miss confusion matrix\n"
    "Includes: wrong label (exact span), under-pred, over-pred, boundary shift\n"
    "* = same gold and pred label (boundary error only)",
    fontsize=10,
)
ax.set_xlabel("Predicted label", fontsize=11)
ax.set_ylabel("Gold label", fontsize=11)
ax.tick_params(axis="x", rotation=90, labelsize=9)
ax.tick_params(axis="y", rotation=0,  labelsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_near_miss_confusion.pdf"), bbox_inches="tight")
plt.show()

print("Near-miss confusion matrix:")
print(cm[cm.sum(axis=1) > 0][cm.columns[cm.sum() > 0]])
save_tex(cm[cm.sum(axis=1) > 0][cm.columns[cm.sum() > 0]], "ner_near_miss_confusion.tex")


# %% [markdown]
# ## 6. Boundary offset analysis
#
# For under-/over-prediction and partial-overlap cases, how many characters off are
# the start and end boundaries?

# %%
boundary_types = {"pred_subset", "pred_superset", "partial_overlap"}
bdf = df[df["error_type"].isin(boundary_types)].dropna(subset=["start_delta", "end_delta"]).copy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col, title in [
    (axes[0], "start_delta", "Start boundary offset (pred_start − gold_start)"),
    (axes[1], "end_delta",   "End boundary offset (pred_end − gold_end)"),
]:
    for err, grp in bdf.groupby("error_type"):
        ax.hist(grp[col], bins=range(-30, 31), alpha=0.6,
                label=ERROR_LABELS[err], color=ERROR_COLORS[err], edgecolor="none")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Character offset")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(fontsize=8)

plt.suptitle("NER — Boundary offsets for near-miss spans")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_boundary_offsets.pdf"), bbox_inches="tight")
plt.show()

print("Start delta stats (chars):")
print(bdf.groupby("error_type")["start_delta"].describe().round(1))
print("\nEnd delta stats (chars):")
print(bdf.groupby("error_type")["end_delta"].describe().round(1))
save_tex(bdf.groupby("error_type")["start_delta"].describe().round(1), "ner_boundary_offsets_start.tex")
save_tex(bdf.groupby("error_type")["end_delta"].describe().round(1),   "ner_boundary_offsets_end.tex")


# %% [markdown]
# ## 7. Text examples
#
# For each error type, show up to **5 representative examples** with the gold span
# marked as `>>>TEXT<<<` and the predicted span (where applicable) shown alongside.
# Format: plain text printed to stdout, plus an HTML table rendered in the notebook.

# %%
def make_html_example(row, gold_doc):
    """Build an HTML row highlighting gold and predicted spans in context."""
    loc  = row["location"] if (row.get("location") and pd.notna(row["location"])) else "abstract"
    text = gold_doc["metadata"].get(loc, "")

    gs = row.get("gold_start")
    ge = row.get("gold_end")
    ps = row.get("pred_start")
    pe = row.get("pred_end")
    # Convert pandas NA / float NaN to None
    gs = None if (gs is None or (isinstance(gs, float) and np.isnan(gs))) else int(gs)
    ge = None if (ge is None or (isinstance(ge, float) and np.isnan(ge))) else int(ge)
    ps = None if (ps is None or (isinstance(ps, float) and np.isnan(ps))) else int(ps)
    pe = None if (pe is None or (isinstance(pe, float) and np.isnan(pe))) else int(pe)

    valid_gold = gs is not None and ge is not None
    valid_pred = ps is not None and pe is not None

    events = []
    if valid_gold:
        events += [(gs, 0, "<span style='background:#ffe082;border:2px solid #f9a825;border-radius:3px' title='GOLD'>"),
                   (ge, 3, "</span>")]
    if valid_pred and (ps, pe) != (gs, ge):
        events += [(ps, 1, "<span style='background:#b3e5fc;border:2px dashed #0288d1;border-radius:3px' title='PRED'>"),
                   (pe, 2, "</span>")]

    events.sort(key=lambda x: (x[0], x[1]))

    anchors = [v for v in [gs, ge, ps, pe] if v is not None]
    if not anchors:
        return f"<tr><td colspan='4'>no span info</td></tr>"
    anchor_s, anchor_e = min(anchors), max(anchors)
    win_s = max(0, anchor_s - 60)
    win_e = min(len(text), anchor_e + 60)

    out = []
    pos = win_s
    for ev_pos, _, tag in events:
        if win_s <= ev_pos <= win_e:
            out.append(text[pos:ev_pos].replace("<", "&lt;").replace(">", "&gt;") + tag)
            pos = ev_pos
    out.append(text[pos:win_e].replace("<", "&lt;").replace(">", "&gt;"))
    html_text = ("…" if win_s > 0 else "") + "".join(out) + ("…" if win_e < len(text) else "")

    gold_str = f"<b>{row['gold_text']}</b> [{row['gold_label']}]" if row.get("gold_text") else "—"
    pred_str = f"<b>{row['pred_text']}</b> [{row['pred_label']}]" if row.get("pred_text") else "—"

    return f"""
    <tr>
      <td style='padding:4px 8px;color:gray;font-size:11px'>{row['pmid']}<br/>{loc}</td>
      <td style='padding:4px 8px'>{gold_str}</td>
      <td style='padding:4px 8px'>{pred_str}</td>
      <td style='padding:4px 8px;font-family:monospace;font-size:12px'>{html_text}</td>
    </tr>"""


N_EXAMPLES = 5
header = """
<table border='1' cellspacing='0' cellpadding='0' style='border-collapse:collapse;width:100%'>
<thead><tr style='background:#f5f5f5'>
  <th style='padding:4px 8px'>PMID / loc</th>
  <th style='padding:4px 8px'>Gold span</th>
  <th style='padding:4px 8px'>Pred span</th>
  <th style='padding:4px 8px'>Context (<span style='background:#ffe082'>gold</span>,
   <span style='background:#b3e5fc'>pred</span>)</th>
</tr></thead><tbody>"""

for err_type in ERROR_ORDER:
    subset = df[df["error_type"] == err_type]
    if subset.empty:
        continue
    sample = subset.sample(min(N_EXAMPLES, len(subset)), random_state=42)

    print(f"\n{'='*70}")
    print(f"Error type: {ERROR_LABELS[err_type]}  (n={len(subset)})")
    print(f"{'='*70}")

    rows_html = []
    for _, row in sample.iterrows():
        pmid = row["pmid"]
        gold_doc = dev_gold[pmid]
        loc  = row["location"] if pd.notna(row.get("location")) else "abstract"
        text = gold_doc["metadata"].get(loc, "")

        # plain-text output
        gt = row.get("gold_text") or "—"
        pt = row.get("pred_text") or "—"
        gl = row.get("gold_label") or "—"
        pl = row.get("pred_label") or "—"
        ctx = row.get("context", "")

        print(f"\n  PMID {pmid}  [{loc}]")
        print(f"  Gold: '{gt}'  ({gl})")
        print(f"  Pred: '{pt}'  ({pl})")
        sd = row.get("start_delta")
        if sd is not None and not (isinstance(sd, float) and np.isnan(sd)):
            print(f"  Δstart={int(sd)}  Δend={int(row['end_delta'])}")
        print(f"  Context: {ctx[:180]}")

        rows_html.append(make_html_example(row, gold_doc))

    html = header + "".join(rows_html) + "</tbody></table>"
    display(HTML(f"<h3>{ERROR_LABELS[err_type]} (n={len(subset)})</h3>" + html))


# %% [markdown]
# ## 8. Misclassification deep-dive
#
# Focus only on **label confusions** (exact or near-miss span, wrong label).
# Show which label pairs are most confused, broken down by error type.

# %%
label_conf_df = df[df["error_type"].isin({"exact_wrong_label", "pred_subset", "pred_superset", "partial_overlap"})].copy()
label_conf_df = label_conf_df.dropna(subset=["gold_label", "pred_label"])
label_conf_df = label_conf_df[label_conf_df["gold_label"] != label_conf_df["pred_label"]]

if not label_conf_df.empty:
    top_pairs = (label_conf_df
                 .groupby(["gold_label", "pred_label"])
                 .size()
                 .reset_index(name="count")
                 .sort_values("count", ascending=False)
                 .head(20))

    print("Top 20 label-confusion pairs:")
    print(top_pairs.to_string(index=False))
    save_tex(top_pairs, "ner_label_confusion_pairs.tex", index=False)

    # Confusion heatmap for mislabelled near-misses only
    cm_mis = pd.DataFrame(0, index=ENTITY_LABELS, columns=ENTITY_LABELS)
    for _, row in label_conf_df.iterrows():
        gl, pl = row["gold_label"], row["pred_label"]
        if gl in ENTITY_LABELS and pl in ENTITY_LABELS:
            cm_mis.loc[gl, pl] += 1

    # Drop all-zero rows/columns for readability
    active = cm_mis.index[cm_mis.sum(axis=1) > 0]
    active_cols = cm_mis.columns[cm_mis.sum() > 0]
    cm_mis_trimmed = cm_mis.loc[active, active_cols]

    if not cm_mis_trimmed.empty:
        annot_mis = cm_mis_trimmed.applymap(lambda v: str(int(v)) if v > 0 else "")
        fig, ax = plt.subplots(figsize=(max(8, len(active_cols)), max(6, len(active))))
        sns.heatmap(cm_mis_trimmed, annot=annot_mis, fmt="s", cmap="Oranges",
                    linewidths=0.4, ax=ax, vmin=0,
                    cbar_kws={"label": "count"})
        ax.set_title(
            "NER — Label confusions on near-miss spans\n"
            "(exact_wrong_label + boundary errors with different labels)",
            fontsize=10,
        )
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Gold label")
        ax.tick_params(axis="x", rotation=90, labelsize=9)
        ax.tick_params(axis="y", rotation=0,  labelsize=9)
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "ner_label_confusion_nearmiss.pdf"), bbox_inches="tight")
        plt.show()


# %% [markdown]
# ## 9. Span length analysis
#
# Are boundary errors correlated with entity length?  Compare span character lengths
# for TPs, near-misses, and completely missed entities.

# %%
len_data = []

for pmid, gold_doc in dev_gold.items():
    gold_entities = gold_doc["entities"]
    pred_entities = ner_ensemble.get(pmid, {}).get("entities", [])

    gold_set = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in gold_entities}
    pred_set = {(e["start_idx"], e["end_idx"], e["location"], e["label"]) for e in pred_entities}
    gold_by_span = {(e["start_idx"], e["end_idx"], e["location"]): e for e in gold_entities}
    pred_by_span = {(e["start_idx"], e["end_idx"], e["location"]): e for e in pred_entities}

    tp_keys = {(s, e, l) for (s, e, l, lab) in gold_set & pred_set}

    for e in gold_entities:
        sk = (e["start_idx"], e["end_idx"], e["location"])
        span_len = e["end_idx"] - e["start_idx"]
        if sk in tp_keys:
            category = "TP"
        elif sk in pred_by_span:
            category = "wrong_label"
        else:
            # check near-miss
            has_near = any(
                span_overlap_type(e["start_idx"], e["end_idx"], pk[0], pk[1]) not in ("none", "exact")
                for pk in pred_by_span if pk[2] == e["location"]
            )
            category = "near_miss" if has_near else "missed"
        len_data.append({"label": e["label"], "span_len": span_len, "category": category})

len_df = pd.DataFrame(len_data)

cat_order  = ["TP", "wrong_label", "near_miss", "missed"]
cat_colors = {"TP": "#4575b4", "wrong_label": "#e6ab02", "near_miss": "#7570b3", "missed": "#e7298a"}
cat_names  = {"TP": "TP (correct)", "wrong_label": "Wrong label", "near_miss": "Near-miss", "missed": "Completely missed"}

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Box plot
data_by_cat = [len_df[len_df["category"] == c]["span_len"].values for c in cat_order]
bp = axes[0].boxplot(data_by_cat, patch_artist=True, notch=False)
for patch, c in zip(bp["boxes"], cat_order):
    patch.set_facecolor(cat_colors[c])
axes[0].set_xticks(range(1, len(cat_order) + 1))
axes[0].set_xticklabels([cat_names[c] for c in cat_order], rotation=20, ha="right")
axes[0].set_ylabel("Span length (chars)")
axes[0].set_title("Span length by outcome category")

# KDE / histogram
for c in cat_order:
    vals = len_df[len_df["category"] == c]["span_len"]
    axes[1].hist(vals, bins=range(0, 80, 3), alpha=0.5,
                 label=cat_names[c], color=cat_colors[c], density=True)
axes[1].set_xlabel("Span length (chars)")
axes[1].set_ylabel("Density")
axes[1].set_title("Span length distribution by outcome")
axes[1].legend(fontsize=8)

plt.suptitle("NER — Span length vs prediction outcome")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_span_length_analysis.pdf"), bbox_inches="tight")
plt.show()

print("Span length summary by category:")
print(len_df.groupby("category")["span_len"].describe().round(1))
save_tex(len_df.groupby("category")["span_len"].describe().round(1), "ner_span_length_stats.tex")


# %% [markdown]
# ## Summary

# %%
print("\n" + "="*60)
print("SUMMARY — NER span misalignment analysis (dev set, 9-ensemble)")
print("="*60)
total_gold = sum(len(v["entities"]) for v in dev_gold.values())
total_pred = sum(len(ner_ensemble.get(p, {}).get("entities", [])) for p in dev_gold)
print(f"Gold entities : {total_gold}")
print(f"Pred entities : {total_pred}")
counts = df["error_type"].value_counts().reindex(ERROR_ORDER).fillna(0).astype(int)
for k in ERROR_ORDER:
    denom = total_pred if k == "spurious" else total_gold
    denom_lbl = "pred" if k == "spurious" else "gold"
    print(f"  {ERROR_LABELS[k]:<42} {counts[k]:>4}  ({100*counts[k]/denom:.1f}% of {denom_lbl})")
print(f"\nFigures saved to: {OUT_DIR}/")
print("  ner_span_error_counts.pdf")
print("  ner_span_error_per_label.pdf")
print("  ner_span_error_per_label_norm.pdf")
print("  ner_near_miss_confusion.pdf")
print("  ner_boundary_offsets.pdf")
print("  ner_label_confusion_nearmiss.pdf")
print("  ner_span_length_analysis.pdf")
