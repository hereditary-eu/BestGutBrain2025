"""CRF NER — drives the upstream ataupd2425-pam CRF pipeline (Logic.py).

Faithful to upstream ``main.py``:
  * training set  = gold + platinum + silver (Logic.documents_train / prepare_train)
  * features      = Logic.word2features (12 engineered features, POS via NLTK)
  * model         = sklearn_crfsuite.CRF(lbfgs, all_possible_transitions=True)
  * inference     = Logic.PredictedDocument.predict_entities (Treebank spans)

Upstream ``main.py`` hard-codes c1=c2=1e-6; we expose --c1/--c2 so run.sh can
sweep the regularisation and give the analysis more than one CRF operating point.

Output: output/crf_ner_dev_c1<c1>_c2<c2>.json in GutBrainIE format.
"""
import argparse
import json
import pickle

import sklearn_crfsuite

from _repo import OUTPUT_DIR, DEV_PATH, load_logic

Logic = load_logic()


def train_crf(c1: float, c2: float):
    p = Logic.Parser()
    X, Y = p.prepare_train()  # gold + platinum + silver (repointed in _repo)
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        all_possible_transitions=True,
        verbose=False,
    )
    crf.fit(X, Y)
    return crf


def predict_dev(crf) -> dict:
    p = Logic.Parser()
    p.docs = []                    # Parser.docs is a class attr; reset per run
    p.decode_doc(DEV_PATH)
    out = {}
    for doc in p.docs:
        pd = Logic.PredictedDocument(document=doc)
        pd.predict_entities(crf)
        try:
            entities = pd.out_entities()
        except Exception:
            entities = []           # upstream raises when a doc has no spans
        out[str(doc._id)] = {"entities": entities}
    return out


def main():
    ap = argparse.ArgumentParser(description="Upstream ataupd2425-pam CRF NER")
    ap.add_argument("--c1", type=float, default=1e-6)
    ap.add_argument("--c2", type=float, default=1e-6)
    ap.add_argument("--load", default=None,
                    help="Path to an existing .pkl CRF model (skip training)")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"c1{args.c1}_c2{args.c2}"

    if args.load:
        print(f"[crf] loading model {args.load}")
        with open(args.load, "rb") as f:
            crf = pickle.load(f)
    else:
        print(f"[crf] training on gold+platinum+silver (c1={args.c1}, c2={args.c2})")
        crf = train_crf(args.c1, args.c2)
        model_path = OUTPUT_DIR / f"crf_{tag}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(crf, f)
        print(f"[crf] saved model -> {model_path}")

    preds = predict_dev(crf)
    pred_path = OUTPUT_DIR / f"crf_ner_dev_{tag}.json"
    with open(pred_path, "w") as f:
        json.dump(preds, f)
    n_ent = sum(len(v["entities"]) for v in preds.values())
    print(f"[crf] wrote {pred_path}  ({len(preds)} docs, {n_ent} entities)")


if __name__ == "__main__":
    main()
