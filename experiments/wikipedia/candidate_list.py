"""Write the 20,950 candidate articles of the hide-and-seek test (#25) as a table, one row per article.

The candidates are English Wikipedia articles that are not in WikiProject Computational Biology: 749 from the
categories Bioinformatics and Computational biology and their direct subcategories, and 20,201 from the 16
related-field categories and up to 40 subcategories of each. Read from pool_scores.csv, written by hideseek.py, so
the scores are the ones behind the hide-and-seek numbers and Figure S2C. Sorted by my_score, highest first, so
ranks 1-100 are the same as in top100_review.csv. Columns:

    rank                   position by my_score (1 = most likely CompBio)
    title, url             English Wikipedia article
    description            Wikipedia short description
    source                 category it was collected from
    group                  "Bioinformatics/Computational biology" (749) or "related field" (20,201)
    bio                    biography (categories such as "Living people" or "1950 births")
    my_score               step-1 classifier trained with more data (two-fold cross-fitting): probability of
                           CompBio; no candidate was scored by a model that trained on it
    my_says_compbio        my_score >= 0.5
    my_score_labelled_only classifier trained on the labelled sample only (the one in Figure S2C)
    used_as_negative       one of the 3,000 related-field candidates used as negatives in the cross-fitting
    dan_top_cosi           Dan's most likely COSI (model.joblib, through wiki.py, as on the website)
    dan_top_score          its probability (the highest of the 21)

Only Wikipedia titles, links, short descriptions and scores: no article text and no ISMB data.

    python experiments/wikipedia/candidate_list.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wikidata as wd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = "Bioinformatics/Comp. biology categories"
MY_CUTOFF = 0.5


def candidate_table(pool):
    T = pd.DataFrame({
        "title": pool.title, "url": pool.url, "description": pool.description.fillna(""),
        "source": pool.source,
        "group": np.where(pool.source == CORE, "Bioinformatics/Computational biology", "related field"),
        "bio": pool.bio.astype(bool),
        "my_score": pool.score.round(4), "my_says_compbio": pool.score >= MY_CUTOFF,
        "my_score_labelled_only": pool.proto.round(4), "used_as_negative": pool.used_as_negative.astype(bool),
        "dan_top_cosi": pool.cosi, "dan_top_score": pool.cosi_score.round(4)})
    T = T.iloc[np.argsort(-pool.score.values, kind="stable")].reset_index(drop=True)
    T.insert(0, "rank", np.arange(1, len(T) + 1))
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "candidates_20950.csv"))
    args = ap.parse_args(argv)
    T = candidate_table(pd.read_csv(os.path.join(args.cache, "pool_scores.csv")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    T.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(T):,} candidates, {T.group.value_counts().to_dict()}, "
          f"{int(T.bio.sum()):,} biographies, {int(T.my_says_compbio.sum()):,} with my_score >= {MY_CUTOFF}")


if __name__ == "__main__":
    main()
