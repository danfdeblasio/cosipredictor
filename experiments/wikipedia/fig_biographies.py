"""Figure S2: biographies under the CompBio classifier, with the COSI top score as a reference.

The COSI predictor was trained on ISMB abstracts, which contain no biographies, so it was not built for them.

A biography is an article in a "Living people" or births/deaths category (wikidata.is_bio).

(A) Labelled sample, the 172 CompBio articles: score of the 25 biographies and the 147 other articles, for the
    CompBio classifier (five-fold cross-validation) and the COSI top score. Two-sided Mann-Whitney U.
(B) Same articles: share found at each method's cutoff (classifier 0.5, fixed; COSI top score 0.204, best J).
    Fisher's exact test, biographies against the rest.
(C) Hide-and-seek: recall in the top 1%, 5% and 10% of the combined ranking (20,950 candidates + 1,338 hidden
    WikiProject articles = 22,288), as in hideseek.py, biographies (266) against other hidden articles (1,072),
    for the classifier trained on the labelled sample only and the COSI top score. Fisher's exact test at the
    top 10%. The median percentiles and the Mann-Whitney U of the percentiles are printed and saved in the json.
(D) Blind review of each method's top 50: biographies and other articles, by the reviewer's label.

Inputs: cache sets.json, articles.jsonl, pool_scores.csv and hidden_ranks.csv (both written by hideseek.py),
review/review_key.csv and review/review_sheet.csv. Writes fig_biographies.png (7 inches wide, no text under 7 pt)
and fig_biographies.json (all statistics) to --out.

    python experiments/wikipedia/fig_biographies.py --model model.joblib --out reports
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402
import fig_cosi_scores as f1  # noqa: E402
import wikidata as wd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FS = 7  # smallest text size, points
METHODS = [("mine", "CompBio classifier", f1.MINE), ("dan", "COSI top score", f1.DAN)]
HIDDEN = {"mine": ("proto_score", "proto"), "dan": ("dan_score", "cosi_score")}  # hidden_ranks / pool_scores
HIDDEN_PCT = {"mine": "proto", "dan": "dan"}
TOPS = (1, 5, 10)
LABELS = [("yes", f1.POS), ("unsure", f1.GREY), ("no", f1.NEG)]
LIGHT = 0.45  # alpha of the "other articles" bars


def mw(a, b):
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {"n_bio": len(a), "n_other": len(b), "median_bio": float(np.median(a)),
            "median_other": float(np.median(b)), "U": float(u), "p": float(p)}


def _fisher(a, n_a, c, n_c):
    odds, p = fisher_exact([[a, n_a - a], [c, n_c - c]])
    return float(odds), float(p)


def found_at_cutoff(score, bio, cut):
    """Share of articles at or above the cutoff, biographies against the rest, with Fisher's exact test."""
    hit = score >= cut
    a, c = int((hit & bio).sum()), int((hit & ~bio).sum())
    n_a, n_c = int(bio.sum()), int((~bio).sum())
    odds, p = _fisher(a, n_a, c, n_c)
    return {"cutoff": float(cut), "bio_found": a, "n_bio": n_a, "other_found": c, "n_other": n_c,
            "share_bio": a / n_a, "share_other": c / n_c, "odds_ratio": odds, "p": p}


def recall_at_top(score_hidden, score_pool, bio, tops=TOPS):
    """Hidden articles in the top pct% of the combined ranking (hidden + pool), biographies against the rest.
    Same ranking as wikidata.rank_metrics: stable sort by score, top k = int(n_total * pct / 100)."""
    s = np.concatenate([score_hidden, score_pool])
    order = np.argsort(-s, kind="stable")
    rank = np.empty(len(s), int)
    rank[order] = np.arange(len(s))
    rh = rank[:len(score_hidden)]
    out = {}
    for pct in tops:
        hit = rh < int(len(s) * pct / 100)
        out[pct] = {"bio_found": int(hit[bio].sum()), "n_bio": int(bio.sum()),
                    "other_found": int(hit[~bio].sum()), "n_other": int((~bio).sum()),
                    "recall_all": float(hit.mean())}
    return out


def blind_counts(key, sheet):
    """Top 50 of each method in the blind review: biographies and others, by label. The one article in both lists
    is counted for both methods."""
    m = key.merge(sheet[["id", "is_compbio (yes/no/unsure)"]], on="id")
    m = m.rename(columns={"is_compbio (yes/no/unsure)": "label"})
    out = {}
    for name, found in (("dan", ("Dan", "Both")), ("mine", ("Wikipedia classifier", "Both"))):
        x = m[m.found_by.isin(found)]
        out[name] = {grp: {lab: int(((x.bio == is_bio) & (x.label == lab)).sum()) for lab, _ in LABELS}
                     for grp, is_bio in (("bio", True), ("other", False))}
    return out


def _ptxt(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"p = {m} × 10$^{{{int(e)}}}$"
    return f"p = {p:.2f}"


def _style(ax):
    f1._style(ax)
    ax.tick_params(labelsize=FS)


def panel_a(ax, P, pbio, cols, stats):
    rng = np.random.default_rng(wd.SEED)
    yt, yl = [], []
    i = 0
    for k, name, c in METHODS:
        for is_bio in (True, False):
            v = P[cols[k]].values[pbio if is_bio else ~pbio]
            yy = i + rng.uniform(-0.28, 0.28, len(v))
            if is_bio:
                ax.scatter(v, yy, s=12, color=c, marker="^", edgecolors=f1.INK, linewidths=0.3, zorder=2)
            else:
                ax.scatter(v, yy, s=4, color=c, alpha=0.5, linewidths=0, zorder=2)
            ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=f1.INK, lw=1.4, zorder=3)
            yt.append(i)
            yl.append(f"{name}\n{'biographies' if is_bio else 'other'} ({len(v)})")
            i += 1
        s = stats[k]
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(1.03, i - 1.5, f"median {s['median_bio']:.3f} vs {s['median_other']:.3f}\n"
                f"U = {s['U']:,.0f}, {_ptxt(s['p'])}", transform=tr, va="center", fontsize=FS, color=f1.INK)
    ax.axhline(1.5, color=f1.GREY, lw=0.5)
    ax.set_yticks(yt, yl, fontsize=FS)
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("COSI top score or classifier probability", fontsize=FS, color=f1.INK)
    ax.set_title("Labelled sample: the 172 CompBio articles\n(two-sided Mann–Whitney U, biographies vs other)",
                 fontsize=FS, color=f1.INK, loc="left")
    _style(ax)


def panel_b(ax, stats):
    for i, (k, name, c) in enumerate(METHODS):
        s = stats[k]
        for j, (share, n, found) in enumerate(((s["share_bio"], s["n_bio"], s["bio_found"]),
                                               (s["share_other"], s["n_other"], s["other_found"]))):
            x = i * 2.9 + j * 1.2
            ax.bar(x, share, width=0.85, color=c, alpha=1.0 if j == 0 else LIGHT, lw=0)
            ax.text(x, share + 0.02, f"{found}/{n}", ha="center", va="bottom", fontsize=FS, color=f1.INK)
        ax.text(i * 2.9 + 0.6, -0.13, f"{name.replace(' ', chr(10), 1)}\n(cutoff {s['cutoff']:.3g})", ha="center",
                va="top", fontsize=FS,
                color=f1.INK, transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1.2, 2.9, 4.1], ["bio.", "other"] * 2, fontsize=FS)
    ax.set_ylim(0, 1.25)  # same top as C
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("share found", fontsize=FS, color=f1.INK)
    fm, fd = stats["mine"], stats["dan"]
    ax.set_title(f"Found at each method's cutoff\nFisher's exact test, bio. vs other:\nclassifier {_ptxt(fm['p'])}; "
                 f"COSI {_ptxt(fd['p'])}", fontsize=FS, color=f1.INK, loc="left")
    _style(ax)


def panel_c(ax, rec, fish):
    ticks, names = [], []
    for i, (k, name, c) in enumerate(METHODS):
        base = i * 7.6
        for j, pct in enumerate(TOPS):
            r = rec[k][pct]
            for g, (found, n) in enumerate(((r["bio_found"], r["n_bio"]), (r["other_found"], r["n_other"]))):
                x = base + j * 2.4 + g * 0.9
                share = found / n
                ax.bar(x, share, width=0.85, color=c, alpha=1.0 if g == 0 else LIGHT, lw=0)
                ax.text(x, share + 0.02, f"{found}/{n:,}", ha="center", va="bottom", rotation=90, fontsize=FS,
                        color=f1.INK)
            ticks.append(base + j * 2.4 + 0.45)
            names.append(f"top {pct}%")
        ax.text(base + 2.4 + 0.45, -0.13, name, ha="center", va="top", fontsize=FS, color=f1.INK,
                transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks, names, fontsize=FS)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("share of hidden articles found", fontsize=FS, color=f1.INK)
    ax.set_title("Hide-and-seek: 1,338 hidden WikiProject articles ranked\namong 22,288 (20,950 candidates + "
                 "hidden)\nFisher's exact test, top 10%, bio. vs other:\n"
                 f"classifier {_ptxt(fish['mine']['p'])}; COSI {_ptxt(fish['dan']['p'])}",
                 fontsize=FS, color=f1.INK, loc="left")
    _style(ax)


def panel_d(ax, blind):
    rows = []
    for k, name, _ in METHODS:
        for grp in ("bio", "other"):
            rows.append((f"{name}, {'biographies' if grp == 'bio' else 'other'}", blind[k][grp]))
    for i, (_, counts) in enumerate(rows):
        left = 0
        for lab, col in LABELS:
            n = counts[lab]
            ax.barh(i, n, left=left, height=0.7, color=col, edgecolor="white", lw=0.6,
                    label=lab if i == 0 else None)
            left += n
        ax.text(left + 0.6, i, str(left), va="center", fontsize=FS, color=f1.INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=FS)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 53)
    ax.set_xlabel("articles in the method's top 50", fontsize=FS, color=f1.INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=FS, frameon=False, title="reviewer's label",
              title_fontsize=FS, alignment="left")
    ax.set_title("Blind review of each method's top 50", fontsize=FS, color=f1.INK, loc="left")
    _style(ax)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=wd.DEFAULT_CACHE)
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)
    sets = json.load(open(os.path.join(args.cache, "sets.json")))
    A = wd.read_jsonl(os.path.join(args.cache, "articles.jsonl"))
    L = evaluate.score_frame(sets, A, joblib.load(args.model))
    y = L.y.values
    P = L[L.y == 1]
    pbio = P.bio.values.astype(bool)
    cols = {"dan": f1.DAN_COL, "mine": f1.MINE_COL}
    cuts = {"dan": f1.youden(y, L[f1.DAN_COL].values)[4], "mine": f1.MINE_CUT}
    H = pd.read_csv(os.path.join(args.cache, "hidden_ranks.csv"))
    pool = pd.read_csv(os.path.join(args.cache, "pool_scores.csv"))
    hbio = H.bio.values.astype(bool)
    rev = os.path.join(HERE, "review")
    blind = blind_counts(pd.read_csv(os.path.join(rev, "review_key.csv")),
                         pd.read_csv(os.path.join(rev, "review_sheet.csv")))

    rec = {k: recall_at_top(H[hc].values, pool[pc].values, hbio) for k, (hc, pc) in HIDDEN.items()}
    fish = {}
    for k in rec:
        r = rec[k][10]
        odds, p = _fisher(r["bio_found"], r["n_bio"], r["other_found"], r["n_other"])
        fish[k] = {"top_pct": 10, "odds_ratio": odds, "p": p}
    stats = {"labelled_scores": {k: mw(P[c].values[pbio], P[c].values[~pbio]) for k, c in cols.items()},
             "labelled_found": {k: found_at_cutoff(P[c].values, pbio, cuts[k]) for k, c in cols.items()},
             "hidden_recall": rec, "hidden_fisher_top10": fish,
             "hidden_percentile": {k: mw(H[c].values[hbio], H[c].values[~hbio]) for k, c in HIDDEN_PCT.items()},
             "blind_top50": blind}

    fig = plt.figure(figsize=(7.0, 8.6), dpi=300)
    g = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.3, 0.55], width_ratios=[0.85, 1.55], left=0.17, right=0.97,
                         top=0.9, bottom=0.06, hspace=0.75, wspace=0.38)
    axa = fig.add_subplot(g[0, :])
    axa.set_position([0.2, axa.get_position().y0, 0.47, axa.get_position().height])
    panel_a(axa, P, pbio, cols, stats["labelled_scores"])
    axb = fig.add_subplot(g[1, 0])
    panel_b(axb, stats["labelled_found"])
    axc = fig.add_subplot(g[1, 1])
    panel_c(axc, rec, fish)
    axd = fig.add_subplot(g[2, :])
    axd.set_position([0.33, axd.get_position().y0, 0.5, axd.get_position().height])
    panel_d(axd, blind)
    bio_m = plt.Line2D([], [], ls="", marker="^", color="white", markeredgecolor=f1.INK, markersize=5,
                       label="biography")
    other_m = plt.Line2D([], [], ls="", marker="o", markersize=3.5, color=f1.INK2, label="other article")
    med = plt.Line2D([], [], color=f1.INK, lw=1.4, label="median")
    mine = plt.Line2D([], [], ls="", marker="s", markersize=5, color=f1.MINE, label="CompBio classifier")
    dan = plt.Line2D([], [], ls="", marker="s", markersize=5, color=f1.DAN, label="COSI top score (reference)")
    dark = plt.Rectangle((0, 0), 1, 1, color=f1.INK2, label="bars: biographies (dark)")
    light = plt.Rectangle((0, 0), 1, 1, color=f1.INK2, alpha=LIGHT, lw=0, label="other articles (light)")
    h = [mine, bio_m, dan, other_m, dark, med, light]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=FS, frameon=False,
               handletextpad=0.3, columnspacing=1.0)

    # panel letters level with the first line of each title, left of everything in the panel
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    # loc="left" titles live in ax._left_title; ax.title is the empty centre title
    tops = {ax: ax._left_title.get_window_extent().y1 for ax in (axa, axb, axc, axd)}
    tops[axb] = tops[axc] = max(tops[axb], tops[axc])  # B and C share a row: same letter height
    for ax, lab in zip((axa, axb, axc, axd), "ABCD"):
        x, y = inv.transform((ax.get_tightbbox().x0 - 6, tops[ax]))
        fig.text(max(x, 0.005), y, lab, fontsize=10, weight="bold", ha="right", va="top")

    os.makedirs(args.out, exist_ok=True)
    fig.savefig(os.path.join(args.out, "fig_biographies.png"))
    with open(os.path.join(args.out, "fig_biographies.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print("Hide-and-seek percentiles, biographies vs other (two-sided Mann-Whitney U):")
    for k, name, _ in METHODS:
        s = stats["hidden_percentile"][k]
        print(f"  {name}: median {s['median_bio']:.3f} vs {s['median_other']:.3f}, U = {s['U']:,.1f}, "
              f"p = {s['p']:.2g}")
    print("Hide-and-seek recall, biographies / other:")
    for k, name, _ in METHODS:
        print(f"  {name}: " + "; ".join(f"top {p}%: {r['bio_found']}/{r['n_bio']} vs {r['other_found']}/"
                                        f"{r['n_other']}" for p, r in rec[k].items())
              + f"; Fisher top 10% p = {fish[k]['p']:.2g}")
    print(f"Wrote {os.path.join(args.out, 'fig_biographies.png')}")


if __name__ == "__main__":
    main()
