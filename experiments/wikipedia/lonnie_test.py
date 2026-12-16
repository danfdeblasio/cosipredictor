"""First test (November 2026): do the 21 COSI probabilities separate CompBio articles from other articles?

Lonnie's idea: a CompBio article should score high on at least one COSI, so its 21 probabilities vary a lot; an
article that is not CompBio should score low and evenly. This is the test behind the page "Puntajes COSI en
Wikipedia". It uses only the COSI predictor (Dan's model and predict_wikipedia.py logic); the CompBio classifier
did not exist yet.

Steps
1. Articles: data/lonnie_test_articles.csv, 30 articles in three groups of 10.
   - GA (good): 10 of the GA-Class articles of WikiProject Computational Biology;
   - Stub or C: 5 Stub-Class and 5 C-Class articles of the same project;
   both drawn at random with seed 2026 (see draw_articles; --draw repeats the draw, but the categories change
   over time, so the committed list is the one used);
   - Not CompBio: the 10 examples Lonnie gave in the meeting and his email (Frida Kahlo replaced Elon Musk on
   5 December 2026, at his request).
2. Each article is downloaded and mapped to the model's three fields exactly as predict_wikipedia.py does
   (wiki.fetch + wiki.to_fields: title; keywords = short description + categories; abstract = lead section with
   --scope lead, whole article with --scope full). Both scopes are run.
3. The COSI model (--model, a model.joblib trained by train.py) gives the 21 COSI probabilities.
4. Per article: top score (highest probability), variance, standard deviation and range of the 21 probabilities,
   the 21 sorted from highest to lowest (profile) and the three best COSIs.
5. Summary per scope: mean, min and max of top score and variance per group; the highest top score among the
   Not CompBio articles; how many of the 20 CompBio articles score above it; the Pearson correlation between top
   score and variance.

Writes lonnie_test_lead.csv and lonnie_test_full.csv (one row per article: statistics and the 21 probabilities)
and lonnie_test.json (per-article rows and the summary) to --out.

    python experiments/wikipedia/lonnie_test.py --model model.joblib --out reports
"""
import argparse
import json
import os
import random
import sys
import time

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repository root: wiki.py, common.py
sys.path.insert(0, HERE)
import wiki  # noqa: E402
from common import prepare_text  # noqa: E402
import wikidata as wd  # noqa: E402

ARTICLES = os.path.join(HERE, "data", "lonnie_test_articles.csv")
NOT_COMPBIO = ["Mexico City", "Nice", "Edinburgh", "Athens, Ohio", "Frida Kahlo",
               "Airport", "Airplane", "Mother", "Father", "Food"]
DRAW = [("GA (good)", "GA", 10), ("Stub", "Stub", 5), ("C", "C", 5)]
SCOPES = ("lead", "full")


def draw_articles(api=wd.api, seed=wd.SEED):
    """Repeat the random draw: talk pages of each class category, sorted, sampled with one seeded generator."""
    rng = random.Random(seed)
    rows = []
    for group, cls, n in DRAW:
        titles = sorted(wd.talk_to_article(m["title"]) for m in wd.members(wd.collection_category(cls), api=api)
                        if m.get("ns") == 1)
        rows += [(group, t) for t in rng.sample(titles, n)]
    rows += [("Not CompBio", t) for t in NOT_COMPBIO]
    return pd.DataFrame(rows, columns=["group", "article"])


def cosi_probabilities(model, titles, scope, fetch=wiki.fetch, delay=0.2, sleep=time.sleep):
    """(resolved titles, urls, probability matrix) for the articles, as predict_wikipedia.py computes them."""
    names, urls, fields = [], [], []
    for i, t in enumerate(titles):
        if i:
            sleep(delay)
        a = fetch(t, scope)
        names.append(a["title"])
        urls.append(a["url"])
        fields.append(wiki.to_fields(a))
    return names, urls, model.predict_proba(prepare_text(pd.DataFrame(fields)))


def article_stats(P, classes):
    """One dict per row of P: top score, variance, sd, range, sorted profile and the three best COSIs."""
    out = []
    for p in np.asarray(P, float):
        o = np.argsort(-p)
        out.append({"top_cosi": classes[o[0]], "top_score": float(p.max()), "variance": float(p.var()),
                    "sd": float(p.std()), "range": float(p.max() - p.min()),
                    "profile": [float(p[j]) for j in o], "cosis": [classes[j] for j in o[:3]]})
    return out


def summarize(df):
    """Group ranges, the Not CompBio maximum, CompBio articles above it, and corr(top score, variance)."""
    nc, cb = df[df.group == "Not CompBio"], df[df.group != "Not CompBio"]
    grp = df.assign(g=df.group.replace({"Stub": "Stub or C", "C": "Stub or C"}))
    ranges = {g: {k: {"mean": float(d[k].mean()), "min": float(d[k].min()), "max": float(d[k].max())}
                  for k in ("top_score", "variance")} for g, d in grp.groupby("g")}
    top_nc = float(nc.top_score.max())
    return {"groups": ranges, "max_top_not_compbio": top_nc, "max_variance_not_compbio": float(nc.variance.max()),
            "compbio_above": int((cb.top_score > top_nc).sum()), "n_compbio": int(len(cb)),
            "compbio_below": cb[cb.top_score <= top_nc].article.tolist(),
            "corr_top_variance": float(np.corrcoef(df.top_score, df.variance)[0, 1])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--articles", default=ARTICLES)
    ap.add_argument("--draw", action="store_true", help="redo the random draw instead of reading --articles")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    A = draw_articles() if args.draw else pd.read_csv(args.articles)
    model = joblib.load(args.model)
    classes = list(model.classes_)
    res = {"model": os.path.basename(args.model), "date": time.strftime("%Y-%m-%d"), "scopes": {}}
    for scope in SCOPES:
        names, urls, P = cosi_probabilities(model, A.article.tolist(), scope)
        rows = [{"group": g, "article": n, "url": u, **s}
                for g, n, u, s in zip(A.group, names, urls, article_stats(P, classes))]
        df = pd.DataFrame(rows)
        flat = df.drop(columns=["profile", "cosis"]).join(pd.DataFrame(P, columns=[f"p_{c}" for c in classes]))
        flat.to_csv(os.path.join(args.out, f"lonnie_test_{scope}.csv"), index=False)
        s = summarize(df)
        res["scopes"][scope] = {"summary": s, "articles": rows}
        print(f"{scope}: Not CompBio max top {s['max_top_not_compbio']:.3f}, CompBio above {s['compbio_above']}/"
              f"{s['n_compbio']}, corr(top, variance) {s['corr_top_variance']:.2f}; below: {s['compbio_below']}")
    with open(os.path.join(args.out, "lonnie_test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("Wrote", os.path.join(args.out, "lonnie_test.json"))


if __name__ == "__main__":
    main()
