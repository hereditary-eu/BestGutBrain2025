# Trusting Gut Instincts — Fine-Grained Error Analysis & Replication

This repository accompanies the extended paper:

> **Trusting Gut Instincts: A Fine-Grained Error Analysis of Transformer-Based
> Structured Data Extraction from Gut-Brain Axis Publications**
> Lasse Ryge Andersen, Mikkel Hagerup Dolmer, Marius Ihlen Gardshodn,
> Juan Manuel Rodriguez, Daniele Dell'Aglio.
> *Experimental IR Meets Multilinguality, Multimodality, and Interaction.
> Proceedings of the Seventeenth International Conference of the CLEF Association
> (CLEF 2026).*

It is the **extended (Best of Labs) version** of our CLEF 2025 Working Notes paper
describing the **Gut-Instincts** submission to the
[GutBrainIE @ CLEF 2025](https://clef2025.clef-initiative.eu/) shared task, which placed
**1st in Subtask 6.2.2** (Ternary Tag-Based Relation Extraction, micro-F₁ = 0.6866).

> **Note**
> This repository holds the **fine-grained error analysis** and the **independent
> replication of competing systems** presented in the extended paper. The training code
> for the original Gut-Instincts extraction pipeline is **not** included here — it lives
> in the repository linked from the original CLEF 2025 Working Notes paper
> (Andersen et al., 2025; see [References](#references)).

---

## The shared task

[GutBrainIE @ CLEF 2025](https://clef2025.clef-initiative.eu/) is a biomedical
information-extraction task over gut–brain-axis publication abstracts. The analysis in
this repository covers three subtasks:

| Subtask | Name | Target |
|---------|------|--------|
| **6.1** | Named Entity Recognition | `(start_idx, end_idx, location, label)` spans |
| **6.2.2** | Ternary Tag-Based RE | `(entity_label, predicate, entity_label)` triples per document |
| **6.2.3** | Mention-Based RE | `(text_span, predicate, text_span)` triples using real mentions |

**13 entity types:** anatomical location, animal, bacteria, biomedical technique,
chemical, DDF, dietary supplement, drug, food, gene, human, microbiome,
statistical technique.

**17 relation predicates:** administered, affect, change abundance, change effect,
change expression, compared to, impact, influence, interact, is a, is linked to,
located in, part of, produced by, strike, target, used by.

---

## Repository layout

```
.
├── notebooks2/          Canonical error analysis (Gut-Instincts predictions)
├── notebooks/           Earlier analysis (RE ensembles, distribution shift)
├── paper_23/            Replication of CLEANR   (Team ToGS, Graz)
├── paper_27/            Replication of ICUE     (Edinburgh / Zurich / Imperial)
├── paper_33/            Replication of CRF+BERT (Team ataupd2425-pam, Padova)
└── additional_material/ Comparative analysis write-up (comparison.tex, comparison.pdf)
```

Each analysis script writes figures to a sibling `figures/` directory and LaTeX tables to
a sibling `tables/` directory.

---

## Analysis notebooks

The analytical work spans two generations of scripts. All `.py` scripts use `# %%` cell
delimiters (Jupyter-compatible) and reconstruct every path from a `REPO_ROOT` anchor, so
each script must be run **from its containing directory**.

### `notebooks2/` — canonical analysis

| Script | What it reveals |
|--------|-----------------|
| `ner_evaluation.py` | Per-model and ensemble NER F₁ on dev; contribution of each of the 9 models to the majority vote |
| `re_evaluation.py` | Per-model and ensemble RE (6.2.2) F₁; per-predicate P/R/F₁; FN/FP decomposition by predicate |
| `ner_span_analysis.py` | Error taxonomy: label confusion vs. boundary shift vs. missed vs. spurious |
| `other_data.py` | Entity-count R² (gold vs. ensemble), Jensen–Shannon divergence across quality tiers, SPO coverage gaps |
| `ner_re_coverage.py` | Shows 7/230 gold RE triples are unreachable because NER misses a required entity type; the rest are pure RE errors |
| `re_623_analysis.py` | Cartesian-product heuristic for 6.2.3: high recall, collapsed precision |

### `notebooks/` — earlier analysis

| Script | What it reveals |
|--------|-----------------|
| `error_analysis.py` | 3-model vs. 5-model RE ensembles on dev; NER label distributions |
| `distribution_analysis.py` | Dev vs. test prediction shift for RE 6.2.2 (checks for domain drift) |

---

## Replicated competing systems

For the extended paper we independently replicated the three most relevant competing
GutBrainIE systems. Each directory is self-contained: an Apptainer/Singularity definition
(`environment.def`), a driver script (`run.sh`), model outputs (`output/`), and an
`analysis/` folder whose `evaluate_results.py` regenerates the figures and tables.

| Directory | System | Team | Approach | Reference |
|-----------|--------|------|----------|-----------|
| `paper_23/` | **CLEANR** | ToGS, Graz | RAG + GBNF-constrained LLM generation (RE only) | [Kantz et al., 2025](#references) |
| `paper_27/` | **ICUE** | Edinburgh / Zurich / Imperial | BERT NER ensemble + binary RE classifier + generative LLM reasoning | [Lee et al., 2025](#references) |
| `paper_33/` | **CRF+BERT** | ataupd2425-pam, Padova | CRF with hand-engineered features + fine-tuned BiomedBERT for NER and RE | [Pamio & Di Nunzio, 2025](#references) |

For all three systems the authors' original code is included as a git submodule
(`paper_23/CLEANR`, `paper_27/bioasq2025`, `paper_33/ataupd2425-pam`) and driven directly
by thin wrapper scripts in each `src/`. Clone with `--recurse-submodules` to pull the
upstream code.

---

## Reproducing the analysis

Everything runs inside Singularity/Apptainer containers (the two are compatible; the
`paper_*` drivers invoke `apptainer`, the Gut-Instincts notebooks use `singularity`).

**Gut-Instincts error analysis** — uses the project container `gutinstict.sif` and expects
the Gut-Instincts model predictions under `data_inference_results_new/` (NER ensemble +
RE models; not committed to this repository):

```bash
# earlier analysis (notebooks/)
singularity exec gutinstict.sif python3 notebooks/error_analysis.py

# canonical analysis (notebooks2/) — run from inside the directory
cd notebooks2
python3 convert_to_ipynb.py     # regenerate .ipynb from the canonical .py sources
singularity exec ../gutinstict.sif jupyter nbconvert --to notebook --execute re_evaluation.ipynb
```

**Competing-system replications** — build each container once, reproduce the predictions,
then regenerate the analysis:

```bash
cd paper_27                                       # CLEANR: paper_23, CRF+BERT: paper_33
apptainer build environment.sif environment.def   # build the container (one-off)
./run.sh                                           # reproduce predictions into output/
./analyze.sh                                       # regenerate analysis/figures + analysis/tables
```

`run.sh` and `analyze.sh` accept flags to skip stages, choose models, and set epoch counts;
run them with `-h`/`--help` for the options. (For `paper_33`, `run.sh` performs both the
replication and the analysis.)

---

## Data

The dataset should be placed in the root folder with the following structure.

```
data/
├── Annotations/
│   ├── Dev/                 40 gold-annotated documents (dev set)
│   └── Train/               platinum / gold / silver / bronze quality tiers
├── Articles/                source abstracts (csv / json / txt formats)
├── Test_Data/               test split (no gold annotations)
└── metadata/                label sets and distribution files
```

Each annotation JSON document exposes `metadata`, `entities`, `relations`,
`binary_tag_based_relations`, `ternary_tag_based_relations`, and
`ternary_mention_based_relations`. Each entity is
`{start_idx, end_idx, location, text_span, label}`.

---

## Comparative analysis document

`additional_material/` contains a standalone write-up (`comparison.tex`, rendered as
`comparison.pdf`, with `references.bib`) that compares all four systems across NER and
TT-RE — official leaderboard results, independent replication scores, and per-label /
per-predicate error profiles.

---

## Citing

If you use this analysis, please cite the extended paper and the original submission:

```bibtex
@inproceedings{gutinstincts-bestoflabs,
  author    = {Lasse Ryge Andersen and Mikkel Hagerup Dolmer and
               Marius Ihlen Gardshodn and Juan Manuel Rodriguez and
               Daniele Dell'Aglio},
  title     = {Trusting Gut Instincts: A Fine-Grained Error Analysis of
               Transformer-Based Structured Data Extraction from Gut-Brain Axis
               Publications},
  booktitle = {Experimental IR Meets Multilinguality, Multimodality, and Interaction.
               Proceedings of the Seventeenth International Conference of the CLEF
               Association (CLEF 2026)},
  year      = {2026}
}

@inproceedings{gutinstincts-clef25,
  author    = {Lasse Ryge Andersen and Mikkel Hagerup Dolmer and
               Marius Ihlen Gardshodn and Juan Manuel Rodriguez and
               Daniele Dell'Aglio},
  title     = {Trusting Gut Instincts: Transformer-Based Extraction of Structured
               Data from Gut-Brain Axis Publications},
  booktitle = {Working Notes of the Conference and Labs of the Evaluation Forum
               (CLEF 2025), Madrid, Spain},
  series    = {CEUR Workshop Proceedings},
  pages     = {99--119},
  publisher = {CEUR-WS.org},
  year      = {2025},
  url       = {https://ceur-ws.org/Vol-4038/paper_6.pdf}
}
```

---

## References

**Replicated systems**

- **CLEANR** — Benedikt Kantz, Stefan Lengauer, Peter Waldert, Tobias Schreck.
  *Constrained Linked Entity ANnotation using RAG (CLEANR): Task entry of the Graz
  University of Technology, for the BioASQ Task GutBrainIE on Gut-Brain Interplay
  Information Extraction at CLEF 2025 in the team ToGS.* CLEF 2025 Working Notes,
  CEUR-WS.org. <https://ceur-ws.org/Vol-4038/paper_23.pdf>

- **ICUE** — Chaeeun Lee, Simona E. Doneva, Maria Juliana Rodriguez-Cubillos,
  Elisa Castagnari, Antoine D. Lain, Joram M. Posma, T. Ian Simpson.
  *Understanding Gut-Brain Interplay in Scientific Literature: A Hybrid Approach from
  Classification to Generative LLM Reasoning.* CLEF 2025 Working Notes, CEUR-WS.org.
  <https://ceur-ws.org/Vol-4038/paper_27.pdf>

- **CRF+BERT** — Lorenzo Pamio, Giorgio Maria Di Nunzio.
  *Comparing CRF vs BERT Models for Named Entity Recognition and Relation Extraction.*
  CLEF 2025 Working Notes, CEUR-WS.org. <https://ceur-ws.org/Vol-4038/paper_33.pdf>

**Shared task**

- Marco Martinelli, Gianmaria Silvello, Vanessa Bonato, Giorgio Maria Di Nunzio,
  Nicola Ferro, Ornella Irrera, Stefano Marchesin, Laura Menotti, Federica Vezzani.
  *Overview of GutBrainIE@CLEF 2025: Gut-Brain Interplay Information Extraction.*
  CLEF 2025 Working Notes. <https://ceur-ws.org/Vol-4038/paper_5.pdf>

**Original Gut-Instincts submission**

- Lasse Ryge Andersen, Mikkel Hagerup Dolmer, Marius Ihlen Gardshodn,
  Juan Manuel Rodriguez, Daniele Dell'Aglio.
  *Trusting Gut Instincts: Transformer-Based Extraction of Structured Data from
  Gut-Brain Axis Publications.* CLEF 2025 Working Notes, CEUR-WS.org, pp. 99–119.
  <https://ceur-ws.org/Vol-4038/paper_6.pdf>
