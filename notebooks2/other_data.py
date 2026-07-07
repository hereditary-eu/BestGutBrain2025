# %% [markdown]
# # GutBrainIE — Data Distribution & Coverage Analysis
#
# This notebook examines the GutBrainIE CLEF 2025 datasets across the four training
# quality tiers (platinum, gold, silver, bronze) and the dev set.
#
# **Sections**
# 1. Dataset overview — document, entity and relation counts
# 2. NER entity-count correlation — gold annotation vs. 9-model ensemble
# 3. Entity label distribution — per-tier proportions and pairwise divergence
# 4. Subject–Predicate–Object label coverage — which (subj, pred, obj) label triples
#    appear in training, which are seen in dev gold, and whether the RE model predicts
#    any combinations unseen during training

# %%
import json, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
from sklearn.metrics import r2_score
from scipy.spatial.distance import jensenshannon
from itertools import product

REPO_ROOT = os.path.abspath("..")
OUT_DIR    = os.path.join(REPO_ROOT, "notebooks2", "figures")
TABLES_DIR = os.path.join(REPO_ROOT, "notebooks2", "tables")
os.makedirs(OUT_DIR,    exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

matplotlib.rcParams.update({"font.size": 13})

TRAIN_PLAT_PATH   = os.path.join(REPO_ROOT, "data", "Annotations", "Train", "platinum_quality", "json_format", "train_platinum.json")
TRAIN_GOLD_PATH   = os.path.join(REPO_ROOT, "data", "Annotations", "Train", "gold_quality",     "json_format", "train_gold.json")
TRAIN_SILVER_PATH = os.path.join(REPO_ROOT, "data", "Annotations", "Train", "silver_quality",   "json_format", "train_silver.json")
TRAIN_BRONZE_PATH = os.path.join(REPO_ROOT, "data", "Annotations", "Train", "bronze_quality",   "json_format", "train_bronze.json")
DEV_GOLD_PATH     = os.path.join(REPO_ROOT, "data", "Annotations", "Dev",   "json_format",      "dev.json")
NER_ENS_PATH      = os.path.join(REPO_ROOT, "data_inference_results_new", "entity_ensemble",    "9-entity-ensemble.json")
RE_ENS_PATH       = os.path.join(REPO_ROOT, "data_inference_results_new", "re_622_3ensemble",   "3-ensemble.json")

ENTITY_LABELS = [
    "anatomical location", "animal", "bacteria", "biomedical technique",
    "chemical", "DDF", "dietary supplement", "drug", "food", "gene",
    "human", "microbiome", "statistical technique",
]

SPLIT_LABELS  = ["platinum", "gold", "silver", "bronze", "dev"]
SPLIT_COLORS  = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

def save_tex(df, fname, **kw):
    kw.setdefault("float_format", "%.3f")
    kw.setdefault("na_rep", "—")
    with open(os.path.join(TABLES_DIR, fname), "w") as fh:
        fh.write(df.to_latex(**kw))

# ─── load data ───────────────────────────────────────────────────────────────
with open(TRAIN_PLAT_PATH)   as f: pla_data    = json.load(f)
with open(TRAIN_GOLD_PATH)   as f: gold_data   = json.load(f)
with open(TRAIN_SILVER_PATH) as f: silv_data   = json.load(f)
with open(TRAIN_BRONZE_PATH) as f: brnz_data   = json.load(f)
with open(DEV_GOLD_PATH)     as f: dev_data    = json.load(f)
with open(NER_ENS_PATH)      as f: ner_ens     = json.load(f)
with open(RE_ENS_PATH)       as f: re_ens      = json.load(f)

splits = {
    "platinum": pla_data,
    "gold":     gold_data,
    "silver":   silv_data,
    "bronze":   brnz_data,
    "dev":      dev_data,
}

# %% [markdown]
# ## 1. Dataset Overview
#
# The table below summarises each split: number of documents, total entity mentions,
# total ternary-tag-based relations, and the number of *unique*
# (subject\_label, predicate, object\_label) type-level triples.

# %%
rows = []
for name, data in splits.items():
    docs    = len(data)
    ents    = sum(len(v["entities"]) for v in data.values())
    triples = [r for v in data.values() for r in v.get("ternary_tag_based_relations", [])]
    unique  = len({(r["subject_label"], r["predicate"], r["object_label"]) for r in triples})
    rows.append({"Split": name, "Docs": docs, "Entities": ents,
                 "Triples": len(triples), "Unique SPO types": unique})

overview = pd.DataFrame(rows)
print(overview.to_string(index=False))
save_tex(overview, "data_overview.tex", index=False)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

for ax, col, ylabel in zip(axes,
        ["Docs", "Entities", "Triples"],
        ["Documents", "Entity mentions", "Ternary relations"]):
    bars = ax.bar(overview["Split"], overview[col], color=SPLIT_COLORS, edgecolor="white")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)

fig.suptitle("Dataset size per split", fontsize=15, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "data_overview_counts.pdf"), bbox_inches="tight")
plt.show()
print("[saved] data_overview_counts.pdf")

# %% [markdown]
# ## 2. NER Entity Count: Gold Annotation vs. 9-Model Ensemble
#
# Each point is one dev document. The horizontal axis shows the number of entities
# in the gold annotation; the vertical axis shows the number predicted by the ensemble.
# R² measures how well the ensemble tracks the per-document entity load.

# %%
gold_counts = [len(dev_data[pmid]["entities"]) for pmid in dev_data]
ens_counts  = [len(ner_ens.get(pmid, {}).get("entities", [])) for pmid in dev_data]
r2 = r2_score(gold_counts, ens_counts)

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(gold_counts, ens_counts, alpha=0.7, edgecolors="white", linewidth=0.5,
           color="#1f77b4", s=70, zorder=3)
lim = max(max(gold_counts), max(ens_counts)) + 3
ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="y = x")
ax.set_xlabel("Gold entity count")
ax.set_ylabel("Ensemble predicted count")
ax.set_title(f"NER — Entity count per document\n(R² = {r2:.3f})")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ner_entity_count_r2.pdf"), bbox_inches="tight")
plt.show()
print(f"[saved] ner_entity_count_r2.pdf  (R² = {r2:.4f})")

# %% [markdown]
# ## 3. Entity Label Distribution
#
# ### 3a. Normalised label proportions per split
#
# Each bar represents the fraction of all entity mentions that carry a given label,
# allowing a direct comparison of label mix across quality tiers and the dev set.

# %%
def label_proportions(data):
    counts = Counter(e["label"] for v in data.values() for e in v["entities"])
    total  = sum(counts.values())
    return {lbl: counts.get(lbl, 0) / total for lbl in ENTITY_LABELS}

prop = {name: label_proportions(data) for name, data in splits.items()}

prop_df = pd.DataFrame(prop, index=ENTITY_LABELS)

fig, ax = plt.subplots(figsize=(14, 5))
x    = np.arange(len(ENTITY_LABELS))
w    = 0.15
offsets = np.linspace(-(2 * w), 2 * w, 5)
for i, (name, color) in enumerate(zip(SPLIT_LABELS, SPLIT_COLORS)):
    ax.bar(x + offsets[i], prop_df[name], w * 0.95,
           label=name, color=color, edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(ENTITY_LABELS, rotation=45, ha="right")
ax.set_ylabel("Proportion of entity mentions")
ax.set_title("Entity label distribution across splits")
ax.legend(title="Split", ncol=5, loc="upper right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "entity_label_distribution.pdf"), bbox_inches="tight")
plt.show()
print("[saved] entity_label_distribution.pdf")
save_tex(prop_df.round(4), "entity_label_proportions.tex")

# %% [markdown]
# ### 3b. Pairwise Jensen–Shannon divergence
#
# The Jensen–Shannon divergence (JSD) quantifies how similar the label distributions
# of two splits are. JSD = 0 means identical; JSD = 1 means maximally different.
# Low JSD between dev and the gold/silver/bronze tiers suggests the dev set's entity
# mix is well-represented by those training tiers.

# %%
split_names = list(prop.keys())
n = len(split_names)
jsd_matrix = np.zeros((n, n))
for i, a in enumerate(split_names):
    for j, b in enumerate(split_names):
        va = [prop[a][lbl] for lbl in ENTITY_LABELS]
        vb = [prop[b][lbl] for lbl in ENTITY_LABELS]
        jsd_matrix[i, j] = jensenshannon(va, vb)

jsd_df = pd.DataFrame(jsd_matrix, index=split_names, columns=split_names)
print("Jensen-Shannon divergence matrix:")
print(jsd_df.round(4).to_string())
save_tex(jsd_df, "entity_jsd_matrix.tex")

fig, ax = plt.subplots(figsize=(6, 5))
mask = np.eye(n, dtype=bool)
sns.heatmap(jsd_df, annot=True, fmt=".3f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, mask=mask,
            cbar_kws={"label": "Jensen–Shannon divergence"})
sns.heatmap(jsd_df, annot=True, fmt=".3f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, mask=~mask, cbar=False,
            annot_kws={"color": "white", "weight": "bold"})
ax.set_title("Entity label distribution — pairwise JSD")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "entity_jsd_heatmap.pdf"), bbox_inches="tight")
plt.show()
print("[saved] entity_jsd_heatmap.pdf")

# %% [markdown]
# ## 4. Biomedical Technique Mentions (Dev)
#
# Because "biomedical technique" is a catch-all label, it is useful to inspect the
# actual text spans that appear in the dev set.

# %%
bt_spans = sorted({
    e["text_span"]
    for v in dev_data.values()
    for e in v["entities"]
    if e["label"] == "biomedical technique"
})
bt_df = pd.DataFrame({"text_span": bt_spans})
print(f"Unique 'biomedical technique' spans in dev ({len(bt_spans)}):")
for s in bt_spans:
    print(f"  • {s}")

# %% [markdown]
# ## 5. Subject–Predicate–Object Label Triple Coverage
#
# A *type-level* triple `(subject_label, predicate, object_label)` describes a class
# of relations (e.g. *bacteria → influence → DDF*).  Here we ask:
#
# * **Train coverage**: which type-level triples are attested in each quality tier?
# * **Dev coverage**: does the dev gold use only triples seen in training?
# * **Prediction novelty**: does the RE ensemble predict any triples whose type combination
#   was never seen during training?
#
# We use *all* four training tiers combined as the reference set.

# %%
def triple_set(data):
    return {(r["subject_label"], r["predicate"], r["object_label"])
            for v in data.values()
            for r in v.get("ternary_tag_based_relations", [])}

triples_plat  = triple_set(pla_data)
triples_gold  = triple_set(gold_data)
triples_silv  = triple_set(silv_data)
triples_brnz  = triple_set(brnz_data)
triples_train = triples_plat | triples_gold | triples_silv | triples_brnz
triples_dev   = triple_set(dev_data)
triples_pred  = triple_set(re_ens)

print(f"Unique SPO type-triples")
print(f"  Platinum    : {len(triples_plat):3d}")
print(f"  Gold        : {len(triples_gold):3d}")
print(f"  Silver      : {len(triples_silv):3d}")
print(f"  Bronze      : {len(triples_brnz):3d}")
print(f"  Train (all) : {len(triples_train):3d}")
print(f"  Dev gold    : {len(triples_dev):3d}  (unseen in train: {len(triples_dev - triples_train)})")
print(f"  RE pred     : {len(triples_pred):3d}  (unseen in train: {len(triples_pred - triples_train)})")

# %% [markdown]
# ### 5a. Per-tier coverage of train-union triples
#
# The bar chart below shows how many of the 202 type-level triples attested across all
# training tiers are also seen within each individual tier.

# %%
tier_names   = ["platinum", "gold", "silver", "bronze"]
tier_sets    = [triples_plat, triples_gold, triples_silv, triples_brnz]
tier_colors  = SPLIT_COLORS[:4]

coverage = [len(ts & triples_train) for ts in tier_sets]
pct      = [100 * c / len(triples_train) for c in coverage]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(tier_names, coverage, color=tier_colors, edgecolor="white")
for bar, p in zip(bars, pct):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{int(bar.get_height())}  ({p:.0f}%)", ha="center", va="bottom", fontsize=11)
ax.axhline(len(triples_train), color="black", linestyle="--", linewidth=1,
           label=f"Train-all ({len(triples_train)} unique)")
ax.set_ylim(0, len(triples_train) * 1.15)
ax.set_ylabel("Unique SPO type-triples")
ax.set_title("SPO type-triple coverage per training tier")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "spo_coverage_per_tier.pdf"), bbox_inches="tight")
plt.show()
print("[saved] spo_coverage_per_tier.pdf")

# %% [markdown]
# ### 5b. Train vs dev vs prediction — Venn-style summary
#
# The table below shows the overlap between train, dev gold, and RE ensemble predictions
# at the type-level.  All dev gold triples are covered by training; the RE ensemble,
# however, predicts 8 type-level triples never seen during training.

# %%
seen_in_train   = triples_pred & triples_train
unseen_in_train = triples_pred - triples_train

overlap_rows = [
    {"Set": "Train (all tiers)",          "Unique triples": len(triples_train)},
    {"Set": "Dev gold",                   "Unique triples": len(triples_dev)},
    {"Set": "  — seen in train",          "Unique triples": len(triples_dev & triples_train)},
    {"Set": "  — unseen in train",        "Unique triples": len(triples_dev - triples_train)},
    {"Set": "RE ensemble predictions",    "Unique triples": len(triples_pred)},
    {"Set": "  — seen in train",          "Unique triples": len(seen_in_train)},
    {"Set": "  — unseen in train",        "Unique triples": len(unseen_in_train)},
]
overlap_df = pd.DataFrame(overlap_rows)
print(overlap_df.to_string(index=False))
save_tex(overlap_df, "spo_overlap_summary.tex", index=False)

# %% [markdown]
# ### 5c. Unseen predicted triples
#
# The 8 type-level triples predicted by the RE ensemble that have no training evidence:

# %%
unseen_df = pd.DataFrame(sorted(unseen_in_train),
                         columns=["Subject label", "Predicate", "Object label"])
print(f"\nRE ensemble — {len(unseen_df)} predicted SPO type-triples unseen in training:\n")
print(unseen_df.to_string(index=False))
save_tex(unseen_df, "spo_unseen_predictions.tex", index=False)

# Check also which train triples are absent from dev predictions
train_not_pred = triples_train - triples_pred
print(f"\nTrain triples absent from RE predictions: {len(train_not_pred)}")

# %% [markdown]
# ### 5d. Train-set SPO heatmap per predicate
#
# Each sub-panel shows one predicate. Cells indicate whether the
# (subject\_label, object\_label) pair appears in training (filled = yes).
# Labels on both axes are sorted alphabetically.

# %%
PREDICATES = sorted({r["predicate"]
                     for v in {**pla_data, **gold_data, **silv_data, **brnz_data}.values()
                     for r in v.get("ternary_tag_based_relations", [])})

# build presence matrix per predicate
def make_presence(triple_set_arg, labels, predicates):
    """Returns dict predicate -> (n_labels x n_labels) binary array."""
    presence = {}
    for pred in predicates:
        mat = np.zeros((len(labels), len(labels)), dtype=int)
        for i, subj in enumerate(labels):
            for j, obj in enumerate(labels):
                if (subj, pred, obj) in triple_set_arg:
                    mat[i, j] = 1
        presence[pred] = mat
    return presence

def make_counts(data, labels, predicates):
    """Returns dict predicate -> (n_labels x n_labels) instance-count array."""
    # count all (subj, pred, obj) instances across all documents
    from collections import Counter
    raw = Counter(
        (r["subject_label"], r["predicate"], r["object_label"])
        for doc in data.values()
        for r in doc.get("ternary_tag_based_relations", [])
    )
    counts = {}
    for pred in predicates:
        mat = np.zeros((len(labels), len(labels)), dtype=int)
        for i, subj in enumerate(labels):
            for j, obj in enumerate(labels):
                mat[i, j] = raw.get((subj, pred, obj), 0)
        counts[pred] = mat
    return counts

train_presence = make_presence(triples_train, ENTITY_LABELS, PREDICATES)
dev_presence   = make_presence(triples_dev,   ENTITY_LABELS, PREDICATES)
pred_presence  = make_presence(triples_pred,  ENTITY_LABELS, PREDICATES)
dev_counts_mat  = make_counts(dev_data,  ENTITY_LABELS, PREDICATES)
pred_counts_mat = make_counts(re_ens,    ENTITY_LABELS, PREDICATES)

ncols = 4
nrows = (len(PREDICATES) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.8, nrows * 4.8))
axes = axes.flatten()

short_labels = [lbl.replace("biomedical technique", "biomed. tech.")
                    .replace("statistical technique", "stat. tech.")
                    .replace("dietary supplement", "diet. suppl.")
                    .replace("anatomical location", "anat. loc.")
                for lbl in ENTITY_LABELS]

for ax, pred in zip(axes, PREDICATES):
    train_m = train_presence[pred]
    pred_m  = pred_presence[pred]
    dev_c   = dev_counts_mat[pred]
    pred_c  = pred_counts_mat[pred]

    # Build composite colour map: 0=absent, 1=train, 2=pred unseen in train
    composite = np.zeros_like(train_m)
    composite[train_m == 1] = 1
    composite[(pred_m == 1) & (train_m == 0)] = 2

    cmap = matplotlib.colors.ListedColormap(["#f5f5f5", "#4393c3", "#d6604d"])
    ax.imshow(composite, cmap=cmap, vmin=0, vmax=2, aspect="auto")

    # annotate non-zero cells with "dev_count/pred_count"
    n = len(ENTITY_LABELS)
    for i in range(n):
        for j in range(n):
            dc = int(dev_c[i, j])
            pc = int(pred_c[i, j])
            if dc > 0 or pc > 0 or composite[i, j] > 0:
                cell_val = composite[i, j]
                txt_color = "white" if cell_val > 0 else "#444444"
                ax.text(j, i, f"{dc}/{pc}", ha="center", va="center",
                        fontsize=5.5, color=txt_color, fontweight="bold")

    ax.set_xticks(range(len(ENTITY_LABELS)))
    ax.set_yticks(range(len(ENTITY_LABELS)))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(short_labels, fontsize=7)
    ax.set_xlabel("Object label", fontsize=8)
    ax.set_ylabel("Subject label", fontsize=8)
    ax.set_title(pred, fontsize=10, fontweight="bold")

# hide unused axes
for ax in axes[len(PREDICATES):]:
    ax.set_visible(False)

# legend
legend_patches = [
    mpatches.Patch(color="#4393c3", label="Seen in training"),
    mpatches.Patch(color="#d6604d", label="Predicted, unseen in training"),
    mpatches.Patch(color="#f5f5f5", label="Absent"),
]
fig.legend(handles=legend_patches, loc="lower right",
           bbox_to_anchor=(1.0, 0.01), fontsize=10, frameon=True)

fig.suptitle("SPO type-triple presence per predicate\n"
             "(subject label × object label, train + RE predictions)",
             fontsize=13, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "spo_presence_heatmap.pdf"), bbox_inches="tight")
plt.show()
print("[saved] spo_presence_heatmap.pdf")

# %% [markdown]
# ### 5e. Triple frequency in training: heatmap aggregated over predicates
#
# This single heatmap collapses all predicates and shows how many distinct predicates
# link each (subject\_label, object\_label) pair in the training data.

# %%
pred_count = np.zeros((len(ENTITY_LABELS), len(ENTITY_LABELS)), dtype=int)
for i, subj in enumerate(ENTITY_LABELS):
    for j, obj in enumerate(ENTITY_LABELS):
        pred_count[i, j] = sum(
            1 for pred in PREDICATES if (subj, pred, obj) in triples_train
        )

pred_count_df = pd.DataFrame(pred_count, index=short_labels, columns=short_labels)
save_tex(pred_count_df, "spo_predicate_count_matrix.tex")

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(pred_count_df, annot=True, fmt="d", cmap="Blues",
            linewidths=0.3, linecolor="#dddddd",
            cbar_kws={"label": "Number of distinct predicates"}, ax=ax)
ax.set_xlabel("Object label")
ax.set_ylabel("Subject label")
ax.set_title("SPO label pairs — number of distinct predicates in training")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "spo_predicate_count_heatmap.pdf"), bbox_inches="tight")
plt.show()
print("[saved] spo_predicate_count_heatmap.pdf")

# %% [markdown]
# ### 5f. Dev gold vs RE predictions — per type-triple counts
#
# The table below lists every (subject\_label, predicate, object\_label) type-triple
# that appears at least once in either the dev gold annotations or the RE ensemble
# predictions.  Counts reflect how many individual relation instances of that type
# occur in each source.  Rows are sorted by predicate then subject then object label.

# %%
def triple_counts(data):
    counts = Counter(
        (r["subject_label"], r["predicate"], r["object_label"])
        for v in data.values()
        for r in v.get("ternary_tag_based_relations", [])
    )
    return counts

dev_counts  = triple_counts(dev_data)
pred_counts = triple_counts(re_ens)

all_types = sorted(set(dev_counts) | set(pred_counts),
                   key=lambda t: (t[1], t[0], t[2]))

spo_dev_table = pd.DataFrame(
    [{"Subject label": s, "Predicate": p, "Object label": o,
      "Dev gold": dev_counts.get((s, p, o), 0),
      "RE pred":  pred_counts.get((s, p, o), 0),
      "In train": "yes" if (s, p, o) in triples_train else "no"}
     for s, p, o in all_types]
)

print(f"Type-triples present in dev gold or RE predictions: {len(spo_dev_table)}")
print(spo_dev_table.to_string(index=False))
save_tex(spo_dev_table, "spo_dev_pred_counts.tex", index=False)
