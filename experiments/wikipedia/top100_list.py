"""The manual review of the classifier's top 100 candidate articles, as one table.

Ranks come from the cross-fitted classifier scores of the candidate pool (cache pool_scores.csv; no candidate was
scored by a model trained on it). Labels:

    ranks 1-50    blind review: shuffled with 49 other candidates, labelled yes / unsure / no by one annotator who
                  saw neither rank nor score (review/review_sheet.csv, review/review_key.csv). Review ids 44, 46, 62,
                  68, 79, 96 and 98 were set by an AI assistant from the annotator's written description, under rules
                  agreed in advance; only id 68 is in the top 50.
    ranks 51-100  an AI assistant proposed each label and the annotator confirmed or changed it (cache review_p3.csv).

Columns added for the review with Nelly:

    est_class     estimated quality class (Stub ... GA) from page size: linear regression on log page bytes, fitted
                  on the downloaded WikiProject articles of class Stub to GA (quality.py, Problem 2)
    person_type   living person ("Living people" category), biography (not living) (births/deaths categories) or
                  not a person
    cosi_top      the COSI the COSI predictor suggests (its most likely of the 21), with cosi_top_score
    human_cosi    the COSI(s) the annotator assigned by hand, main one first (review/human_cosi.csv); empty if not
                  yet assigned. The annotator saw the COSI predictor's top 3 as a reference.
    human_note    the annotator's note from that step (review/human_cosi.csv). A change of label proposed there is
                  written here only: is_compbio keeps the blind-review label, so the review counts do not change.

Only Wikipedia-derived material is written: titles, URLs, Wikipedia short descriptions, scores and labels.

    python experiments/wikipedia/top100_list.py            # writes experiments/wikipedia/data/top100_review.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402
import wikidata as wd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AI_SET_IDS = {44, 46, 62, 68, 79, 96, 98}
BLIND = "blind review by annotator"
BLIND_AI = "blind review; label set by AI from annotator's description"
CONFIRMED = "proposed by AI, confirmed by annotator"


def top100_table(pool, key, sheet, p3, n=100, blind_n=50):
    """One row per top-ranked candidate, with its label and who set it."""
    P = pool.sort_values("score", ascending=False).head(n).reset_index(drop=True)
    P.insert(0, "rank", P.index + 1)
    S = key[["id", "title"]].merge(sheet[["id", "is_compbio (yes/no/unsure)"]], on="id")
    S = S.rename(columns={"id": "review_id", "is_compbio (yes/no/unsure)": "is_compbio"})
    T = P.merge(S, on="title", how="left")
    late = T["rank"] > blind_n
    T.loc[late, "is_compbio"] = T.loc[late, "title"].map(dict(zip(p3.title, p3.is_compbio)))
    T["labelled_by"] = CONFIRMED
    T.loc[~late, "labelled_by"] = BLIND
    T.loc[~late & T.review_id.isin(AI_SET_IDS), "labelled_by"] = BLIND_AI
    if T.is_compbio.isna().any():
        raise ValueError(f"no label for: {T.loc[T.is_compbio.isna(), 'title'].tolist()}")
    T["review_id"] = T.review_id.astype("Int64")
    T = T.rename(columns={"bio": "biography", "cosi": "cosi_top", "cosi_score": "cosi_top_score",
                          "source": "found_in"})
    T["score"] = T.score.round(4)
    T["cosi_top_score"] = T.cosi_top_score.round(3)
    return T[["rank", "title", "url", "description", "score", "is_compbio", "labelled_by", "review_id",
              "biography", "cosi_top", "cosi_top_score", "found_in"]]


def person_type(categories):
    if "Living people" in categories:
        return "living person"
    if wd.is_bio(categories):
        return "biography (not living)"
    return "not a person"


def add_review_columns(T, recs, class_model, human=None, notes=None):
    """Estimated class, person type, human_cosi and human_note (from human / notes: title -> text, empty when
    missing). recs: title -> downloaded record."""
    missing = [t for t in T.title if t not in recs]
    if missing:
        raise ValueError(f"no downloaded record for: {missing}")
    R = [recs[t] for t in T.title]
    T = T.copy()
    T.insert(T.columns.get_loc("score") + 1, "est_class", quality.predict_class(class_model, [r["length"] for r in R]))
    T.insert(T.columns.get_loc("biography") + 1, "person_type", [person_type(r["categories"]) for r in R])
    T.insert(T.columns.get_loc("cosi_top_score") + 1, "human_cosi", [(human or {}).get(t, "") for t in T.title])
    T.insert(T.columns.get_loc("human_cosi") + 1, "human_note", [(notes or {}).get(t, "") for t in T.title])
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "top100_review.csv"))
    args = ap.parse_args(argv)
    rev = os.path.join(HERE, "review")
    T = top100_table(pd.read_csv(os.path.join(args.cache, "pool_scores.csv")),
                     pd.read_csv(os.path.join(rev, "review_key.csv")),
                     pd.read_csv(os.path.join(rev, "review_sheet.csv")),
                     pd.read_csv(os.path.join(args.cache, "review_p3.csv")))
    recs = {}
    for name in ("articles.jsonl", "hidden.jsonl"):
        for r in wd.read_jsonl(os.path.join(args.cache, name)).values():
            recs.setdefault(r["title"], r)
    _, lengths, classes = zip(*quality.labelled_articles(args.cache))
    hp = os.path.join(rev, "human_cosi.csv")
    H = pd.read_csv(hp, keep_default_na=False) if os.path.exists(hp) else pd.DataFrame(columns=["title"])
    human = dict(zip(H.title, H.get("human_cosi", ""))) if len(H) else {}
    notes = dict(zip(H.title, H.get("note", ""))) if len(H) else {}
    T = add_review_columns(T, recs, quality.fit_class_model(lengths, classes), human, notes)
    T.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")
    print(T.is_compbio.value_counts().to_string())
    print(T.labelled_by.value_counts().to_string())
    print(T.est_class.value_counts().to_string())
    print(T.person_type.value_counts().to_string())
    print(f"human_cosi filled: {int((T.human_cosi != '').sum())} of {len(T)}")


if __name__ == "__main__":
    main()
