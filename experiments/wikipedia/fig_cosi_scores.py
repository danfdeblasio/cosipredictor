"""Figure S1: the CompBio classifier, with the COSI predictor's scores as a reference, and where the cutoff of 0.204
for the COSI top score comes from.

The two tools do different jobs: the COSI predictor assigns ISMB abstracts to the 21 COSI tracks; the CompBio
classifier says whether a Wikipedia article is computational biology. The COSI scores are shown as a reference.

The COSI predictor has no "not computational biology" class, so every score made from its 21 COSI probabilities is
tried as a CompBio score. Each article is given to the predictor as its three fields, as on the website
(wiki.to_fields): title; keywords = short description + categories; text = lead.

    COSI top score         highest of the 21 probabilities, all three fields
    Top score, no title    the same with the title removed
    Top score, lead only   the same from the lead alone (title and keywords removed)
    Sum of 2 / 3 highest   sum of the 2 or 3 highest of the 21 probabilities, all three fields
    Variance, entropy      of the 21 probabilities (all fields); entropy is negated so higher = CompBio
    Logistic regression    on the 21 + 21 probabilities, lead length and a biography flag (5-fold CV)
    CompBio classifier     TF-IDF + logistic regression on title, description and lead (5-fold CV)

Same 364 articles, folds and seed as evaluate.py (score_frame).

(A) One panel per score, ordered by AUC: each mark is an article, CompBio (172) or not (192); triangles are
    biographies; black lines are medians.
(B) Sensitivity, specificity and Youden's J (sensitivity + specificity - 1) at every cutoff on the COSI top score.
    J peaks at 0.204, chosen on this same sample and therefore optimistic for the COSI predictor.
(C) The same for the CompBio classifier at its pre-set cutoff of 0.5.
(D) ROC curves, with the cutoffs of B and C.
(E) COSI top score against the CompBio classifier, with both cutoffs; counts of CompBio articles per quadrant.
(F) Sensitivity, specificity and accuracy of the CompBio classifier at its pre-set cutoff of 0.5 and, as a
    reference, of the COSI top score, the sums of the 2 and 3 highest COSI probabilities and two other COSI-based
    scores, each at its best cutoff (largest J on this sample, so optimistic).
The Mann-Whitney U tests (within the 172 CompBio articles, biographies against the rest, for each method) are
printed and saved in the json, for the figure legend.

Writes fig_cosi_scores.png, fig_cosi_scores.csv (one row per article and score) and fig_cosi_scores.json (AUCs,
cutoffs, biography statistics) to --out.

    python experiments/wikipedia/fig_cosi_scores.py --model model.joblib --out reports
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
import matplotlib.ticker
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402
import wikidata as wd  # noqa: E402

POS, NEG, MINE, DAN, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#b5b5b5", "#191919", "#666666"
SENS, SPEC = INK2, "#ee7fac"  # sensitivity, specificity: not the class colours
# (column, panel title); every column is oriented so that higher = CompBio
SCORES = [("top_all", "COSI top\nscore"),
          ("top_notitle", "Top score,\nno title"),
          ("var_all", "Variance"),
          ("top2_all", "Sum of 2\nhighest"),
          ("neg_ent_all", "Entropy,\nnegated"),
          ("top3_all", "Sum of 3\nhighest"),
          ("lr_cosi", "Logistic\nregression*"),
          ("top_abs", "Top score,\nlead only"),
          ("lr_text", "CompBio\nclassifier")]
DAN_COL, MINE_COL, MINE_CUT = "top_all", "lr_text", 0.5


def youden(y, s):
    """Cutoffs with sensitivity, specificity and J = sens + spec - 1; the cutoff with the largest J."""
    fpr, tpr, thr = roc_curve(y, s)
    keep = np.isfinite(thr)
    thr, sens, spec = thr[keep], tpr[keep], 1 - fpr[keep]
    j = sens + spec - 1
    return thr, sens, spec, j, float(thr[np.argmax(j)])


def at_cutoff(y, s, cut):
    p = s >= cut
    tp, fn, fp, tn = (int(np.sum(a)) for a in (p & (y == 1), ~p & (y == 1), p & (y == 0), ~p & (y == 0)))
    return {"cutoff": cut, "TP": tp, "FN": fn, "FP": fp, "TN": tn, "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp), "accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1)}


def bio_test(L, col):
    """Within the CompBio articles: medians for biographies and the rest, and a two-sided Mann-Whitney U."""
    p = L[L.y == 1]
    b, nb = p.loc[p.bio, col], p.loc[~p.bio, col]
    u, pv = mannwhitneyu(b, nb, alternative="two-sided")
    return {"n_bio": len(b), "n_other": len(nb), "median_bio": float(b.median()), "median_other": float(nb.median()),
            "U": float(u), "p": float(pv)}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=6.5, length=2.5, width=0.6)


def _marks(ax, x, yv, color, bio, size=3):
    ax.scatter(x[~bio], yv[~bio], s=size, color=color, alpha=0.6, linewidths=0)
    ax.scatter(x[bio], yv[bio], s=size * 3.5, color=color, marker="^", edgecolors=INK, linewidths=0.4, zorder=3)


def strip(ax, L, col, title):
    y = L.y.values
    rng = np.random.default_rng(wd.SEED)
    for k, (lab, c) in enumerate([(1, POS), (0, NEG)]):
        m = y == lab
        v = L.loc[m, col].values
        _marks(ax, v, k + rng.uniform(-0.28, 0.28, len(v)), c, L.loc[m, "bio"].values)
        ax.plot([np.median(v)] * 2, [k - 0.38, k + 0.38], color=INK, lw=1.4)
    auc = roc_auc_score(y, L[col])
    ax.set_yticks([0, 1], ["CompBio\n(172)", "Not\nCompBio\n(192)"])
    ax.set_ylim(1.6, -0.6)
    ax.set_title(f"{title}\nAUC {auc:.3f}", fontsize=6.5, color=INK, loc="left")
    # two round ticks, far apart inside the data; one decimal (variance is too small for that)
    v = L[col].values
    for step in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
        t = np.arange(np.ceil(v.min() / step), np.floor(v.max() / step) + 1) * step
        if len(t) >= 2 and t[-1] - t[0] >= 0.6 * (v.max() - v.min()):
            break
    ax.set_xticks([t[0], t[-1]])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g" if col == "var_all" else "%.1f"))
    _style(ax)
    return auc


def cutoff_panel(ax, y, s, cut, name, title, legend=True):
    thr, sens, spec, j, _ = youden(y, s)
    ax.plot(thr, sens, color=SENS, lw=1.3, label="sensitivity")
    ax.plot(thr, spec, color=SPEC, lw=1.3, ls="-.", label="specificity")
    ax.plot(thr, j, color=INK, lw=1.3, ls="--", label="J = sensitivity + specificity - 1")
    m = at_cutoff(y, s, cut)
    ax.axvline(cut, color=GREY, lw=1, ls=":")  # lighter and dotted: not the sensitivity curve
    jc = m["sensitivity"] + m["specificity"] - 1
    ax.scatter([cut] * 3, [m["sensitivity"], m["specificity"], jc], color=[SENS, SPEC, INK], s=14, zorder=3,
               edgecolors="white", linewidths=0.8)
    ax.set_title(f"{title}\nsensitivity {m['sensitivity']:.3f}, specificity {m['specificity']:.3f}, J {jc:.3f}",
                 fontsize=7, color=INK, loc="left")
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.19), ncol=3, handlelength=2.2, fontsize=6.5, frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(f"Cutoff on the {name}", fontsize=7, color=INK)
    _style(ax)
    return m


def scatter_panel(ax, L, dan_cut):
    for lab, c in [(0, NEG), (1, POS)]:
        m = (L.y == lab).values
        _marks(ax, L.loc[m, DAN_COL].values, L.loc[m, MINE_COL].values, c, L.loc[m, "bio"].values, size=5)
    ax.plot([dan_cut, dan_cut], [-0.02, 1.02], color=INK2, lw=1)  # stops short of the count bands
    ax.axhline(MINE_CUT, color=INK2, lw=1)
    P = L[L.y == 1]
    # counts of CompBio articles per quadrant, in the empty bands above and below the data
    for xl, yl, xpos, ypos, ha in [(False, True, 0.01, 1.08, "left"), (True, True, 0.62, 1.08, "center"),
                                   (False, False, 0.01, -0.08, "left"), (True, False, 0.62, -0.08, "center")]:
        q = P[((P[DAN_COL] >= dan_cut) == xl) & ((P[MINE_COL] >= MINE_CUT) == yl)]
        ax.text(xpos, ypos, f"{len(q)} ({int(q.bio.sum())})", ha=ha, va="center", fontsize=7, color=INK)
    ax.set_xlabel(f"COSI top score (line at {dan_cut:.3f})", fontsize=7, color=INK)
    ax.set_ylabel(f"CompBio classifier (line at {MINE_CUT})", fontsize=7, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.14, 1.14)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_box_aspect(1)
    ax.set_title("Each article under both methods\n(CompBio articles per quadrant;\nbiographies in brackets)", fontsize=7.5, color=INK,
                 loc="left")
    _style(ax)


# panel F: (heading, rows); rows are (column, label)
GROUPS = [(None, [(MINE_COL, "CompBio classifier")]),
          ("COSI top score and sums of the highest COSI probabilities",
           [("top_all", "COSI top score"), ("top2_all", "Sum of 2 highest"), ("top3_all", "Sum of 3 highest")]),
          ("Other COSI-based scores",
           [("top_abs", "Top score, lead only"), ("lr_cosi", "Logistic regression*")])]


def best_panel(ax, L):
    """Each COSI-based score at its own best cutoff (largest J), against the classifier at its fixed 0.5."""
    y = L.y.values
    metrics = [("sensitivity", SENS, "o"), ("specificity", SPEC, "D"), ("accuracy", INK, "s")]
    res, ticks, labels, pos = {}, [], [], 0.0
    for g, (head, rows) in enumerate(GROUPS):
        if g:
            ax.axhline(pos - 0.6, color=GREY, lw=0.5)
        if head:
            ax.text(0.125, pos - 0.1, head, fontsize=6.5, color=INK2, style="italic", va="center")
            pos += 0.85
        for col, name in rows:
            cut = MINE_CUT if col == MINE_COL else youden(y, L[col].values)[4]
            m = res[col] = at_cutoff(y, L[col].values, cut)
            m["auc"] = roc_auc_score(y, L[col])
            m["J"] = m["sensitivity"] + m["specificity"] - 1
            vals = [m[k] for k, _, _ in metrics]
            ax.plot([min(vals), max(vals)], [pos, pos], color=GREY, lw=0.8, zorder=1)
            for (k, c, mk), v in zip(metrics, vals):
                ax.scatter([v], [pos], color=c, marker=mk, s=22, zorder=3, edgecolors="white", linewidths=0.5,
                           label=k if not ticks else None)
            ax.text(0.125, pos, f"{m['auc']:.3f}", va="center", fontsize=6.5, color=INK)
            ax.text(0.19, pos, "0.5 fixed" if col == MINE_COL else f"{cut:.3f}", va="center", fontsize=6.5, color=INK)
            ax.text(0.28, pos, f"{m['sensitivity']:.3f} / {m['specificity']:.3f} / {m['accuracy']:.3f}",
                    va="center", fontsize=6.5, color=INK)
            ticks.append(pos)
            labels.append(name)
            pos += 1
        pos += 0.25
    ax.text(0.125, -1.0, "AUC", fontsize=6.5, color=INK2, va="center")
    ax.text(0.19, -1.0, "cutoff", fontsize=6.5, color=INK2, va="center")
    ax.text(0.28, -1.0, "sens. / spec. / acc.", fontsize=6.5, color=INK2, va="center")
    ax.set_yticks(ticks, labels, fontsize=6.5)
    ax.set_ylim(pos - 0.5, -1.4)
    ax.set_xlim(0.12, 1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.spines["bottom"].set_bounds(0.5, 1.0)
    ax.set_xlabel("value at the cutoff", fontsize=7, color=INK)
    ax.set_title("CompBio classifier at its pre-set cutoff of 0.5, and the COSI-based scores as a reference,\n"
                 "each at its best cutoff (chosen on this sample, so optimistic)", fontsize=7.5,
                 color=INK, loc="left", pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(0.45, -0.24), ncol=3, fontsize=6.5, frameon=False)
    _style(ax)
    return res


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

    fig = plt.figure(figsize=(7.2, 11.8), dpi=300)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 3.35], hspace=0.3)
    n = len(SCORES) - 1
    top = outer[0].subgridspec(1, n + 2, width_ratios=[1] * n + [0.35, 1], wspace=0.75)
    aucs = {}
    for k, (col, title) in enumerate(SCORES):
        ax = fig.add_subplot(top[0, k if k < n else n + 1])
        aucs[col] = strip(ax, L, col, title)
        if k > 0:
            ax.set_yticklabels([])
        elif k == 0:
            ax.text(-1.25, 1.28, "A", transform=ax.transAxes, fontsize=10, weight="bold")
            ax.text(0, -0.17, "Sums, variance and entropy: of the 21 COSI probabilities (all three fields).\n*Logistic regression on the "
                    "21 COSI probabilities, lead length and a biography flag (five-fold cross-validation).",
                    transform=ax.transAxes, fontsize=6.5, color=INK2, va="top")
    # grey divider between the COSI-based scores and the classifier
    sep = fig.add_subplot(top[0, n])
    sep.axis("off")
    sep.axvline(0.5, color=GREY, lw=1)
    h = [plt.Line2D([], [], ls="", marker="o", markersize=4, color=POS, label="CompBio (in the WikiProject)"),
         plt.Line2D([], [], ls="", marker="o", markersize=4, color=NEG, label="Not CompBio"),
         plt.Line2D([], [], ls="", marker="^", color="white", markeredgecolor=INK, markersize=5,
                    label="biography (panels A and E)"),
         plt.Line2D([], [], color=INK, lw=1.4, label="median")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, handletextpad=0.3, columnspacing=1.2, fontsize=7, frameon=False)

    low = outer[1].subgridspec(3, 2, height_ratios=[1, 1, 0.95], hspace=0.75, wspace=0.32)
    _, _, _, _, dan_cut = youden(y, L[DAN_COL])
    axb = fig.add_subplot(low[0, 0])
    dan = cutoff_panel(axb, y, L[DAN_COL].values, dan_cut, "COSI top score",
                       f"COSI top score: cutoff {dan_cut:.3f} chosen\nby J on this sample (optimistic)")
    axc = fig.add_subplot(low[0, 1])
    mine = cutoff_panel(axc, y, L[MINE_COL].values, MINE_CUT, "CompBio classifier",
                        "CompBio classifier: cutoff 0.5\nfixed in advance", legend=False)

    axd = fig.add_subplot(low[1, 0])
    axd.set_box_aspect(1)
    grey = []
    for col, _ in SCORES:
        if col not in (DAN_COL, MINE_COL):
            fpr, tpr, _ = roc_curve(y, L[col])
            axd.plot(fpr, tpr, color=GREY, lw=0.8)
            grey.append(col)
    others = [aucs[c] for c, _ in SCORES if c not in (DAN_COL, MINE_COL)]
    axd.annotate(f"grey: other COSI-based scores\n(AUC {min(others):.3f}–{max(others):.3f})", (0.5, 0.3),
                 fontsize=6.5, color=INK2)
    for col, c, m, lab in [(MINE_COL, MINE, mine, "CompBio classifier"), (DAN_COL, DAN, dan, "COSI top score")]:
        fpr, tpr, _ = roc_curve(y, L[col])
        axd.plot(fpr, tpr, color=c, lw=1.4, label=f"{lab}: AUC {aucs[col]:.3f}, point = cutoff {m['cutoff']:.3f}")
        axd.scatter([1 - m["specificity"]], [m["sensitivity"]], color=c, s=22, zorder=3, edgecolors="white",
                    linewidths=0.8)
    axd.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
    axd.set_xticks(np.arange(0, 1.01, 0.2))
    axd.set_xlabel("1 - specificity (false positive rate)", fontsize=7, color=INK)
    axd.set_ylabel("sensitivity (recall)", fontsize=7, color=INK)
    axd.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.19), fontsize=6.5, frameon=False)
    axd.set_title("ROC curves", fontsize=7.5, color=INK, loc="left")
    _style(axd)

    tests = {c: bio_test(L, c) for c in (DAN_COL, MINE_COL)}
    axe = fig.add_subplot(low[1, 1])
    scatter_panel(axe, L, dan_cut)
    axf = fig.add_subplot(low[2, :])
    best = best_panel(axf, L)
    axf.text(-0.2, 1.12, "F", transform=axf.transAxes, fontsize=10, weight="bold")
    for ax, lab in [(axb, "B"), (axc, "C"), (axd, "D"), (axe, "E")]:
        ax.text(-0.16, 1.12, lab, transform=ax.transAxes, fontsize=10, weight="bold")

    os.makedirs(args.out, exist_ok=True)
    png = os.path.join(args.out, "fig_cosi_scores.png")
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    cols = [c for c, _ in SCORES]
    L[["title", "url", "set", "y", "bio"] + cols].round(4).to_csv(os.path.join(args.out, "fig_cosi_scores.csv"),
                                                                  index=False)
    out = {"auc": aucs, "roc_grey": grey, "cosi_best_cutoff": dan, "classifier_cutoff": mine, "biographies": tests,
           "best_cutoffs": best}
    with open(os.path.join(args.out, "fig_cosi_scores.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("Wrote", png)


if __name__ == "__main__":
    main()
