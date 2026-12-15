"""Write the new articles from the bigger search (#28) that the classifier scores at 0.5 or above, as a table.

expand.py downloaded 474,512 usable new articles (deeper subcategories of Bioinformatics and Computational biology,
and articles linked to at least 3 WikiProject articles) and scored them with the step-1 classifier trained on all the
labelled and WikiProject data (cache expand/new_candidates.csv). This keeps the ones with score >= 0.5 (1,881),
highest first. They are candidates for review, not confirmed computational biology articles. Columns:

    rank                   position by score (1 = most likely CompBio)
    title, url             English Wikipedia article
    description            Wikipedia short description
    score                  step-1 classifier: probability of CompBio
    found_by               how the search reached it (deeper category and/or links to WikiProject articles)
    est_class              estimated quality class from page size (quality.py)
    page_bytes             page size
    bio                    biography (categories such as "Living people" or "1950 births")
    cosi_top               the COSI predictor's most likely COSI, with cosi_top_score

Only Wikipedia titles, links, short descriptions and scores: no article text and no ISMB data.

    python experiments/wikipedia/new_candidates_list.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wikidata as wd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = 0.5


def new_candidates_table(D, cutoff=CUTOFF):
    D = D[D.score >= cutoff]
    D = D.iloc[np.argsort(-D.score.values, kind="stable")].reset_index(drop=True)
    T = pd.DataFrame({"rank": np.arange(1, len(D) + 1), "title": D.title, "url": D.url,
                      "description": D.description.fillna(""), "score": D.score.round(4), "found_by": D.found_by,
                      "est_class": D.est_class, "page_bytes": D.page_bytes, "bio": D.bio.astype(bool),
                      "cosi_top": D.cosi, "cosi_top_score": D.cosi_score.round(3)})
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "new_candidates_score05.csv"))
    args = ap.parse_args(argv)
    D = pd.read_csv(os.path.join(args.cache, "expand", "new_candidates.csv"))
    T = new_candidates_table(D)
    T.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(T):,} of {len(D):,} new articles with score >= {CUTOFF}; "
          f"{int((T.score >= 0.9).sum())} with >= 0.9; {int(T.bio.sum())} biographies")


if __name__ == "__main__":
    main()
