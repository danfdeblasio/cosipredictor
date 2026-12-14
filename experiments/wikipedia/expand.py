"""Problem 1 (#28): search English Wikipedia for more CompBio candidates outside WikiProject Computational Biology.

The search does not download all of Wikipedia (about 7 million articles). It keeps only articles connected to
computational biology in one of two ways:

1. Categories: every article in the seed subcategories of Category:Bioinformatics and
   Category:Computational biology (cats.json "subcats") and in their subcategories, down to MAX_DEPTH levels
   (list=categorymembers).
2. Links: every article that links to at least MIN_LINKS WikiProject articles (prop=linkshere on each collection
   article).

Articles already in the collection or already downloaded, and "List of" pages, are removed. The rest are
downloaded, 20 per request, like fetch.py.

The final step-1 classifier is trained on every downloaded collection article (positives) against the nearby-field,
random and everyday controls and the pool articles hideseek.py used as negatives. It scores every new article.
Each candidate also gets Dan's top COSI and its probability (model.joblib, through wiki.py, as on the website) and
an estimated quality class from quality.py.

Every step is saved in --out and resumes where it stopped. Writes to --out (default cache/wikipedia/expand,
gitignored): deep.json, links.json, new_titles.json, new.jsonl, new_candidates.csv and step1_classifier.joblib.
experiments/wikipedia/models/step1_classifier.joblib is the classifier from the 2026-12-05 run.

    python experiments/wikipedia/expand.py --model model.joblib
"""
import argparse
import json
import os
import sys
import time

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402
import wikidata as wd  # noqa: E402

MAX_DEPTH, MAX_CATS, MIN_LINKS = 3, 4000, 3
LINK_BATCH = 50  # prop=linkshere accepts up to 50 titles per request


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _load(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def _save(path, x):
    with open(path + ".tmp", "w") as f:
        json.dump(x, f)
    os.replace(path + ".tmp", path)


def deep_categories(out, subcats, api=wd.api, max_depth=MAX_DEPTH, max_cats=MAX_CATS):
    """{article title: category it was found in}, walking subcategories breadth-first from the seed subcategories
    (depth 1) down to max_depth. Resumable through out/deep.json."""
    path = os.path.join(out, "deep.json")
    st = _load(path, None) or {"queue": [[c, 1] for c in subcats], "seen": list(subcats), "titles": {}, "done": 0}
    seen = set(st["seen"])
    while st["queue"]:
        c, d = st["queue"].pop(0)
        for m in wd.members(c, api=api, cmtype="page|subcat"):
            if m["ns"] == 0:
                st["titles"].setdefault(m["title"], c)
            elif m["ns"] == 14 and d < max_depth and m["title"] not in seen and len(seen) < max_cats:
                seen.add(m["title"])
                st["queue"].append([m["title"], d + 1])
        st["done"] += 1
        st["seen"] = sorted(seen)
        if st["done"] % 50 == 0:
            _save(path, st)
            log(f"categories done {st['done']}, queued {len(st['queue'])}, titles {len(st['titles'])}")
    _save(path, st)
    log(f"categories finished: {len(seen)} categories, {len(st['titles'])} article titles")
    return st["titles"]


def backlinks(out, targets, api=wd.api):
    """{article title: how many of the targets it links to} (prop=linkshere, no redirects). Resumable through
    out/links.json."""
    path = os.path.join(out, "links.json")
    st = _load(path, {"i": 0, "count": {}})
    while st["i"] < len(targets):
        batch, cont = targets[st["i"]:st["i"] + LINK_BATCH], {}
        while True:
            r = api({"action": "query", "prop": "linkshere", "lhnamespace": "0", "lhlimit": "max",
                     "lhshow": "!redirect", "titles": "|".join(batch), **cont})
            for pg in r.get("query", {}).get("pages", []):
                for link in pg.get("linkshere", []):
                    st["count"][link["title"]] = st["count"].get(link["title"], 0) + 1
            if "continue" not in r:
                break
            cont = dict(r["continue"])
        st["i"] += len(batch)
        _save(path, st)
        log(f"backlinks {st['i']}/{len(targets)}, distinct linking articles {len(st['count'])}")
    return st["count"]


def select_new(deep, links, known, min_links=MIN_LINKS):
    """{title: how it was found} for titles from the categories or linked to >= min_links collection articles,
    without known titles and "List of" pages."""
    new = {t: "deep category" for t in deep if t not in known}
    for t, n in links.items():
        if n >= min_links and t not in known:
            new[t] = new.get(t, "") + ("; " if t in new else "") + f"linked to {n} collection articles"
    return {t: s for t, s in new.items() if not t.startswith("List of")}


def training_sets(coll, sets, articles, pool):
    """Positives: every usable downloaded collection article. Negatives: nearby-field, random and everyday
    controls plus the pool articles hideseek.py used as negatives, if usable and not in the collection."""
    pos = [r for r in articles.values() if wd.usable(r) and r["title"] in coll]
    negt = [t for v in sets["near"].values() for t in v] + sets["random"] + sets["easy"]
    negt += pool.loc[pool.used_as_negative, "title"].tolist()
    neg = [articles[t] for t in dict.fromkeys(negt)
           if t in articles and wd.usable(articles[t]) and articles[t]["title"] not in coll]
    return pos, neg


def train_final(pos, neg):
    clf = wd.step1_classifier()
    return clf.fit([wd.classifier_text(r) for r in pos + neg], [1] * len(pos) + [0] * len(neg))


def fetch_new(path, titles, api=wd.api):
    """Download the titles not yet in path (jsonl), 20 per request; returns every record in path."""
    done = wd.read_jsonl(path)
    todo = [t for t in sorted(titles) if t not in done]
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), wd.BATCH):
            for r in wd.fetch_batch(todo[i:i + wd.BATCH], api=api):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if (i // wd.BATCH) % 25 == 0:
                log(f"fetched {min(i + wd.BATCH, len(todo))}/{len(todo)}")
    return wd.read_jsonl(path)


def candidate_table(new_recs, found_by, clf, cosi_model, class_model):
    P = cosi_model.predict_proba(wd.model_frame(new_recs))
    cl = [str(c) for c in cosi_model.classes_]
    D = pd.DataFrame({
        "title": [r["title"] for r in new_recs], "url": [r["url"] for r in new_recs],
        "description": [r["description"] for r in new_recs],
        "found_by": [found_by.get(r["query"], "") for r in new_recs],
        "score": clf.predict_proba([wd.classifier_text(r) for r in new_recs])[:, 1],
        "est_class": quality.predict_class(class_model, [r["length"] for r in new_recs]),
        "page_bytes": [r["length"] for r in new_recs], "bio": [wd.is_bio(r["categories"]) for r in new_recs],
        "cosi": [cl[i] for i in P.argmax(1)], "cosi_score": P.max(1)})
    return D.sort_values("score", ascending=False, kind="stable")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--out", default=os.path.join(wd.DEFAULT_CACHE, "expand"))
    ap.add_argument("--model", default="model.joblib", help="Dan's COSI model")
    args = ap.parse_args(argv)
    C, O = args.cache, args.out
    os.makedirs(O, exist_ok=True)
    cats = json.load(open(os.path.join(C, "cats.json")))
    coll, sets = cats["collection"], json.load(open(os.path.join(C, "sets.json")))
    articles = {**wd.read_jsonl(os.path.join(C, "articles.jsonl")), **wd.read_jsonl(os.path.join(C, "hidden.jsonl"))}
    known = set(coll) | set(articles) | {r["title"] for r in articles.values()}

    new = select_new(deep_categories(O, cats["subcats"]), backlinks(O, sorted(coll)), known)
    _save(os.path.join(O, "new_titles.json"), new)
    log(f"new titles to fetch: {len(new)}")
    recs = fetch_new(os.path.join(O, "new.jsonl"), new)
    N = [r for r in recs.values() if wd.usable(r) and r["title"] not in coll]
    log(f"usable new articles: {len(N)}")

    pos, neg = training_sets(coll, sets, articles, pd.read_csv(os.path.join(C, "pool_scores.csv")))
    clf = train_final(pos, neg)
    joblib.dump(clf, os.path.join(O, "step1_classifier.joblib"))
    log(f"classifier trained on {len(pos)} CompBio + {len(neg)} other")

    tr = [r for r in pos if coll[r["title"]] in quality.Q and r["length"]]
    class_model = quality.fit_class_model([r["length"] for r in tr], [coll[r["title"]] for r in tr])
    D = candidate_table(N, new, clf, joblib.load(args.model), class_model)
    D.to_csv(os.path.join(O, "new_candidates.csv"), index=False)
    log("done:", {f"score>={t}": int((D.score >= t).sum()) for t in (0.9, 0.8, 0.5)})


if __name__ == "__main__":
    main()
