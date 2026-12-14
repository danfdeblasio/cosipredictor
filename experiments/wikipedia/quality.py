"""Problem 2 (#29): estimate the WikiProject quality class of an article from its page size.

The classes are ordered Stub = 1, Start = 2, C = 3, B = 4, GA = 5. A linear regression on the logarithm of the page
size in bytes gives a number, and the nearest class is the estimate. It is a suggestion for a person, not a final
class: B and GA are under-predicted.

Reads cats.json, articles.jsonl and hidden.jsonl from --cache: every WikiProject Computational Biology article of
class Stub to GA that was downloaded (the labelled sample and the hidden set). Compares, with 5-fold
cross-validation (seed 2026), the rounded linear regression, a multinomial logistic regression, an ordinal model
and the baseline "always Start". Writes quality.json with the metrics and the confusion matrix of the linear
regression.

    python experiments/wikipedia/quality.py
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wikidata as wd  # noqa: E402

CLASSES = ["Stub", "Start", "C", "B", "GA"]
Q = wd.QUALITY_ORDER  # Stub = 1 ... GA = 5


def features(lengths):
    """Log page size in bytes, as a column; a size of 0 counts as 1 byte."""
    return np.log(np.maximum(np.asarray(lengths, dtype=float), 1.0)).reshape(-1, 1)


def fit_class_model(lengths, classes):
    """Linear regression of the class number (Stub = 1 ... GA = 5) on log page size."""
    return LinearRegression().fit(features(lengths), [Q[c] for c in classes])


def predict_class(model, lengths):
    """Nearest class to the regression output, kept between Stub and GA."""
    return [CLASSES[int(v) - 1] for v in np.clip(np.rint(model.predict(features(lengths))), 1, 5)]


def class_limits(model):
    """Page size in bytes where the estimate moves up one class (Stub->Start, Start->C, C->B, B->GA)."""
    a, b = float(model.coef_[0]), float(model.intercept_)
    return {f"{CLASSES[k - 1]}->{CLASSES[k]}": round(float(np.exp((k + 0.5 - b) / a))) for k in range(1, 5)}


def labelled_articles(cache):
    """(title, page bytes, class) for every downloaded collection article of class Stub to GA."""
    coll = json.load(open(os.path.join(cache, "cats.json")))["collection"]
    recs = {}
    for name in ("articles.jsonl", "hidden.jsonl"):
        for q, r in wd.read_jsonl(os.path.join(cache, name)).items():
            if coll.get(q) in Q and r["status"] == "ok" and r["length"]:
                recs[q] = (float(r["length"]), coll[q])
    return [(t, *recs[t]) for t in sorted(recs)]


def _linear(xa, ya, xb):
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(xa, ya)
    return np.clip(np.rint(m.predict(xb)), 1, 5)


def _multinomial(xa, ya, xb):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return m.fit(xa, ya).predict(xb)


def _ordinal(xa, ya, xb):
    """Frank & Hall: one binary model per threshold, P(class > k); the estimate counts thresholds passed."""
    out = np.ones(len(xb))
    for k in sorted(set(ya))[:-1]:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        out += m.fit(xa, (ya > k).astype(int)).predict_proba(xb)[:, 1] > 0.5
    return out


METHODS = {"Linear regression (rounded)": _linear, "Multinomial logistic": _multinomial,
           "Ordinal (Frank & Hall)": _ordinal}


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"exact": round(float(np.mean(p == y)), 3), "within_one": round(float(np.mean(abs(p - y) <= 1)), 3),
            "mae": round(float(np.mean(abs(p - y))), 3)}


def confusion(y, p):
    """Rows = true class, columns = estimated class, in the order Stub ... GA."""
    return [[int(np.sum((np.asarray(y) == i) & (np.asarray(p) == j))) for j in range(1, 6)] for i in range(1, 6)]


def evaluate(lengths, classes, folds=5, seed=wd.SEED):
    x, y = features(lengths), np.array([Q[c] for c in classes])
    cv = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y))
    res = {"n": len(y), "n_by_class": {c: int(np.sum(y == Q[c])) for c in CLASSES}, "methods": {}}
    for name, f in METHODS.items():
        p = np.zeros(len(y))
        for tr, te in cv:
            p[te] = f(x[tr], y[tr], x[te])
        res["methods"][name] = scores(y, p)
        if name.startswith("Linear"):
            res["confusion"] = confusion(y, p)
            res["recall"] = {c: round(float(np.mean(p[y == Q[c]] == Q[c])), 3) for c in CLASSES}
    res["methods"]["Baseline: always Start"] = scores(y, np.full(len(y), Q["Start"]))
    res["limits_bytes"] = class_limits(fit_class_model(lengths, classes))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    args = ap.parse_args(argv)
    rows = labelled_articles(args.cache)
    res = evaluate([r[1] for r in rows], [r[2] for r in rows])
    with open(os.path.join(args.cache, "quality.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"n = {res['n']} {res['n_by_class']}")
    for name, m in res["methods"].items():
        print(f"{name:30s} exact {m['exact']:.3f}  within one {m['within_one']:.3f}  MAE {m['mae']:.3f}")
    print("Confusion (rows true, columns estimated):", CLASSES)
    for c, row in zip(CLASSES, res["confusion"]):
        print(f"{c:6s}", row)
    print("Class limits in bytes:", res["limits_bytes"])


if __name__ == "__main__":
    main()
