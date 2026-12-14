"""Write the labelled sample of Problem 1 (#28) as a table: 172 positives and 192 negatives, one row per article.

Same articles, cross-validation and seed as evaluate.py, so the scores here give the same AUC (0.948 and 0.725)
and the confusion matrices on the meeting page. Columns:

    title, url             English Wikipedia article
    label                  positive (CompBio: in WikiProject Computational Biology) or negative
    group                  quality class for positives; nearby field, random or Lonnie's example for negatives
    bio                    biography (categories such as "Living people" or "1950 births")
    my_score               step-1 classifier, 5-fold cross-validation (seed 2026): probability of CompBio
    my_says_compbio        my_score >= 0.5
    dan_top_cosi           Dan's most likely COSI (model.joblib, through wiki.py, as on the website)
    dan_top_score          its probability (the highest of the 21)
    dan_says_compbio       dan_top_score >= the best cutoff for Dan's model on this sample (about 0.204): the
                           cutoff with the largest sensitivity + specificity (Youden), so Dan's best case

Only Wikipedia titles, links and scores: no article text and no ISMB data.

    python experiments/wikipedia/labelled_list.py --model model.joblib
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402
import wikidata as wd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MY_CUTOFF = 0.5


def group_name(row):
    if row["set"] == "CompBio":
        return f"CompBio, {row['cls']}-class"
    if row["set"] == "Near field":
        return f"Near field: {row['cls']}"
    return row["set"]


def best_cutoff(y, score):
    """Score cutoff with the largest sensitivity + specificity (Youden's J)."""
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[np.argmax(tpr - fpr)])


def labelled_table(sets, A, model, folds=5, seed=wd.SEED):
    L, R = evaluate.labelled_frame(sets, A)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    my = cross_val_predict(wd.step1_classifier(), [wd.classifier_text(r) for r in R], L.y.values, cv=cv,
                           method="predict_proba")[:, 1]
    P = model.predict_proba(wd.model_frame(R))
    classes = [str(c) for c in model.classes_]
    top = P.max(1)
    cut = best_cutoff(L.y.values, top)
    T = pd.DataFrame({
        "title": L.title, "url": L.url,
        "label": np.where(L.y == 1, "positive (CompBio)", "negative"),
        "group": L.apply(group_name, axis=1), "bio": L.bio,
        "my_score": np.round(my, 3), "my_says_compbio": my >= MY_CUTOFF,
        "dan_top_cosi": [classes[i] for i in P.argmax(1)], "dan_top_score": np.round(top, 4),
        "dan_says_compbio": top >= cut})
    return T, cut


def confusion(T, col):
    pos = T.label.str.startswith("positive")
    return {"TP": int((pos & T[col]).sum()), "FN": int((pos & ~T[col]).sum()),
            "FP": int((~pos & T[col]).sum()), "TN": int((~pos & ~T[col]).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "labelled_sample.csv"))
    args = ap.parse_args(argv)
    sets = json.load(open(os.path.join(args.cache, "sets.json")))
    A = wd.read_jsonl(os.path.join(args.cache, "articles.jsonl"))
    T, cut = labelled_table(sets, A, joblib.load(args.model))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    T.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {T.label.value_counts().to_dict()}")
    print("My classifier (>= 0.5):", confusion(T, "my_says_compbio"))
    print(f"Dan's model (top >= {cut:.4f}):", confusion(T, "dan_says_compbio"))


if __name__ == "__main__":
    main()
