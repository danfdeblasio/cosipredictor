"""Offline tests for experiments/wikipedia (no network: the API is replaced by fakes)."""
import importlib.util
import io
import os
import urllib.error

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIKI_DIR = os.path.join(ROOT, "experiments", "wikipedia")


def _load(name):
    path = os.path.join(WIKI_DIR, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"wikipedia_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def wd():
    return _load("wikidata")


# --- collection listing -------------------------------------------------------

def test_talk_page_maps_to_article(wd):
    assert wd.talk_to_article("Talk:BLAST (biotechnology)") == "BLAST (biotechnology)"
    assert wd.talk_to_article("BLAST (biotechnology)") == "BLAST (biotechnology)"


def test_collection_category_names(wd):
    assert wd.collection_category("GA") == "Category:GA-Class Computational Biology articles"
    assert set(wd.COLLECTION_CLASSES) == {"GA", "B", "C", "Start", "Stub", "List", "Redirect"}


def test_members_follows_continuation(wd):
    calls = []

    def api(params):
        calls.append(dict(params))
        if "cmcontinue" not in params:
            return {"query": {"categorymembers": [{"title": "Talk:A"}]}, "continue": {"cmcontinue": "x"}}
        return {"query": {"categorymembers": [{"title": "Talk:B"}]}}

    titles = [m["title"] for m in wd.members("Category:X", api=api)]
    assert titles == ["Talk:A", "Talk:B"]
    assert calls[1]["cmcontinue"] == "x" and calls[0]["cmtitle"] == "Category:X"


def test_collection_maps_talk_pages_to_classes(wd):
    def api(params):
        cls = params["cmtitle"].split(":", 1)[1].split("-Class")[0]
        return {"query": {"categorymembers": [{"title": f"Talk:{cls} article"}]}}

    coll = wd.collection(api=api)
    assert coll["GA article"] == "GA" and coll["Stub article"] == "Stub"
    assert len(coll) == len(wd.COLLECTION_CLASSES)


# --- biography flag -----------------------------------------------------------

@pytest.mark.parametrize("cats,expected", [
    (["1973 births", "Dutch bioinformaticians"], True),
    (["Living people"], True),
    (["1990s deaths"], True),
    (["University of Cambridge alumni"], True),
    (["Bioinformatics software", "Free software"], False),
    ([], False),
])
def test_is_bio(wd, cats, expected):
    assert wd.is_bio(cats) is expected


# --- API retry ----------------------------------------------------------------

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _http_429(retry_after):
    hdrs = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError("u", 429, "Too Many Requests", hdrs, None)


def test_api_retries_429_honouring_retry_after(wd):
    attempts, sleeps = [], []

    def opener(req, timeout=None):
        attempts.append(req.full_url)
        if len(attempts) == 1:
            raise _http_429("7")
        return _Resp(b'{"query": {"ok": 1}}')

    out = wd.api({"action": "query"}, opener=opener, sleep=sleeps.append)
    assert out == {"query": {"ok": 1}}
    assert sleeps == [7]
    assert "maxlag=5" in attempts[0] and "format=json" in attempts[0]


def test_api_backs_off_without_retry_after(wd):
    sleeps = []
    n = {"i": 0}

    def opener(req, timeout=None):
        n["i"] += 1
        if n["i"] < 3:
            raise _http_429(None)
        return _Resp(b"{}")

    wd.api({}, opener=opener, sleep=sleeps.append)
    assert sleeps == [10, 20]


def test_api_raises_other_http_errors(wd):
    def opener(req, timeout=None):
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        wd.api({}, opener=opener, sleep=lambda s: None)


def test_api_gives_up(wd):
    def opener(req, timeout=None):
        raise _http_429("1")

    with pytest.raises(wd.WikipediaAPIError):
        wd.api({}, opener=opener, sleep=lambda s: None, retries=3)


def test_api_sends_project_user_agent(wd):
    import wiki
    seen = {}

    def opener(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return _Resp(b"{}")

    wd.api({}, opener=opener, sleep=lambda s: None)
    assert seen["ua"] == wiki.USER_AGENT


# --- batched fetch ------------------------------------------------------------

BATCH_RESPONSES = [
    {"query": {
        "normalized": [{"from": "blast", "to": "Blast"}],
        "redirects": [{"from": "Blast", "to": "BLAST (biotechnology)"}],
        "pages": [
            {"title": "BLAST (biotechnology)", "fullurl": "https://en.wikipedia.org/wiki/BLAST_(biotechnology)",
             "description": "Bioinformatics algorithm", "length": 5000, "extract": " BLAST is ... ",
             "categories": [{"title": "Category:Bioinformatics software"}]},
            {"title": "Mercury", "pageprops": {"disambiguation": ""}, "length": 10, "extract": "Mercury may refer to"},
            {"title": "No such page", "missing": True},
        ]},
     "continue": {"clcontinue": "1|x"}},
    {"query": {"pages": [
        {"title": "BLAST (biotechnology)", "categories": [{"title": "Category:Sequence alignment algorithms"}]},
    ]}},
]


def test_fetch_batch_parses_pages(wd):
    sent = []

    def api(params):
        sent.append(dict(params))
        return BATCH_RESPONSES[len(sent) - 1]

    recs = wd.fetch_batch(["blast", "Mercury", "No such page"], api=api)
    by = {r["query"]: r for r in recs}
    assert [r["query"] for r in recs] == ["blast", "Mercury", "No such page"]
    b = by["blast"]
    assert b["title"] == "BLAST (biotechnology)" and b["status"] == "ok"
    assert b["text"] == "BLAST is ..." and b["length"] == 5000
    assert b["categories"] == ["Bioinformatics software", "Sequence alignment algorithms"]
    assert by["Mercury"]["status"] == "disambiguation"
    assert by["No such page"]["status"] == "missing"
    assert sent[0]["titles"] == "blast|Mercury|No such page"
    assert sent[0]["exintro"] == "1" and sent[0]["exlimit"] == "20" and sent[0]["redirects"] == "1"
    assert sent[1]["clcontinue"] == "1|x"


def test_fetch_batch_rejects_more_than_20(wd):
    with pytest.raises(ValueError):
        wd.fetch_batch([f"T{i}" for i in range(21)], api=lambda p: {})


def test_record_fields_match_wiki_to_fields(wd):
    import wiki
    rec = {"query": "x", "title": "T", "url": "", "description": "D", "categories": ["C1", "C2"],
           "text": "Lead.", "length": 1, "status": "ok"}
    expected = wiki.to_fields({"title": "T", "description": "D", "categories": ["C1", "C2"], "text": "Lead."})
    assert wd.record_fields(rec) == expected
    assert wd.record_fields(rec, drop=("title", "keywords")) == {**expected, "title": "", "keywords": ""}


def test_model_frame_uses_prepare_text(wd):
    rec = {"title": "T", "description": "D", "categories": ["C1"], "text": "L"}
    df = wd.model_frame([rec])
    assert list(df.columns)[:3] == ["title", "keywords", "abstract"]
    assert df.loc[0, "keywords"] == "D; C1"


def test_classifier_text(wd):
    assert wd.classifier_text({"title": "T", "description": "D", "text": "L"}) == "T. D. L"


# --- ranking metrics ----------------------------------------------------------

def test_rank_metrics_perfect_and_counts(wd):
    hidden = np.array([0.9, 0.8])
    pool = np.linspace(0.0, 0.5, 198)
    m = wd.rank_metrics(hidden, pool)
    assert m["auc"] == 1.0 and m["n_hidden"] == 2 and m["n_pool"] == 198
    assert m["hidden_in_top100"] == 2
    assert m["recall_top1pct"] == 1.0  # top 2 of 200


def test_rank_metrics_worst_case(wd):
    m = wd.rank_metrics(np.array([0.0]), np.array([0.5, 0.6, 0.7]))
    assert m["auc"] == 0.0 and m["hidden_in_top100"] == 1  # top 100 covers all 4


def test_percentiles(wd):
    p = wd.percentiles(np.array([0.5, 1.0]), np.array([0.1, 0.2, 0.6, 0.7]))
    assert list(p) == [0.5, 1.0]


def test_auc_by_mask(wd):
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.2, 0.5, 0.1])
    assert wd.auc(y, s) == 0.75
    assert wd.auc(y, s, mask=np.array([True, False, True, True])) == 1.0


# --- cross-fitting ------------------------------------------------------------

def test_crossfit_halves_are_disjoint_and_seeded(wd):
    hf, nf = wd.crossfit_halves(n_hidden=11, near_idx=list(range(100)), n_neg=30, seed=2026)
    assert hf[0].isdisjoint(hf[1]) and hf[0] | hf[1] == set(range(11))
    assert nf[0].isdisjoint(nf[1]) and len(nf[0]) == len(nf[1]) == 30
    hf2, nf2 = wd.crossfit_halves(n_hidden=11, near_idx=list(range(100)), n_neg=30, seed=2026)
    assert hf == hf2 and nf == nf2


def test_crossfit_scores_never_use_own_training(wd):
    """Every hidden article is scored by the model trained on the other half."""
    hf, nf = wd.crossfit_halves(n_hidden=10, near_idx=list(range(40)), n_neg=10, seed=1)
    for k in (0, 1):
        train_h, test_h = hf[k], hf[1 - k]
        assert train_h.isdisjoint(test_h)
        test_pool = set(range(40)) - nf[k]
        assert test_pool.isdisjoint(nf[k])


def test_step1_classifier_learns(wd):
    X = ["protein sequence alignment software"] * 6 + ["football club city stadium"] * 6
    y = [1] * 6 + [0] * 6
    m = wd.step1_classifier().fit(X, y)
    p = m.predict_proba(["sequence alignment software", "city football stadium"])[:, 1]
    assert p[0] > 0.5 > p[1]


# --- collect.py ---------------------------------------------------------------

@pytest.fixture(scope="module")
def collect():
    return _load("collect")


def _toy_inputs():
    coll = {f"{c}{i}": c for c in ["GA", "B", "C", "Start", "Stub"] for i in range(50)}
    coll.update({"L1": "List", "R1": "Redirect"})
    candidates = ["GA1", "Cand1", "Cand2", "List of things"]
    near = {"Genetics": [f"Gen{i}" for i in range(20)] + ["B3"], "Statistics": [f"Stat{i}" for i in range(5)]}
    pools = {"Genetics": near["Genetics"] + ["GenSub1"], "Statistics": near["Statistics"]}
    rnd = [f"Rand{i}" for i in range(60)]
    return coll, candidates, near, pools, rnd


def test_build_sets_sizes_and_exclusions(collect):
    coll, candidates, near, pools, rnd = _toy_inputs()
    s = collect.build_sets(coll, candidates, near, pools, rnd)
    assert {k: len(v) for k, v in s["pos"].items()} == {"GA": 12, "B": 40, "C": 40, "Start": 40, "Stub": 40}
    assert len(s["near"]["Genetics"]) == 8 and len(s["near"]["Statistics"]) == 5
    assert "B3" not in s["near"]["Genetics"]  # collection articles are never controls
    assert s["easy"] == collect.wd.LONNIE_EXAMPLES and s["random"] == rnd
    disc = set(s["discovery"])
    negs = {t for v in s["near"].values() for t in v} | set(rnd) | set(s["easy"])
    assert disc.isdisjoint(negs) and disc.isdisjoint(coll)
    assert "List of things" not in disc and {"Cand1", "Cand2", "GenSub1"} <= disc
    assert s["source"]["Cand1"] == collect.wd.BIOINFO_SOURCE and s["source"]["GenSub1"] == "Genetics"


def test_build_sets_is_seeded(collect):
    a = collect.build_sets(*_toy_inputs())
    b = collect.build_sets(*_toy_inputs())
    assert a == b


def test_hidden_list(collect):
    coll, *_ = _toy_inputs()
    pos = {"GA": ["GA0"], "B": ["B0", "B1"]}
    hidden = collect.hidden_list(coll, pos)
    assert "B0" not in hidden and "B2" in hidden and "Stub7" in hidden
    assert not any(coll[t] in ("GA", "List", "Redirect") for t in hidden)
    assert hidden == sorted(hidden) and len(hidden) == 4 * 50 - 2


def test_candidates_from_seed_categories(collect):
    def api(params):
        cat = params["cmtitle"]
        if params.get("cmtype") == "subcat":
            return {"query": {"categorymembers": [{"title": "Category:Sub"}] if cat == "Category:Bioinformatics" else []}}
        names = {"Category:Bioinformatics": ["X", "Y"], "Category:Computational biology": ["Y", "Z"], "Category:Sub": ["W"]}
        return {"query": {"categorymembers": [{"title": t} for t in names.get(cat, [])]}}

    subcats, cands = collect.seed_candidates(api=api)
    assert subcats == ["Category:Sub"] and cands == ["W", "X", "Y", "Z"]


# --- evaluate.py --------------------------------------------------------------

@pytest.fixture(scope="module")
def evaluate():
    return _load("evaluate")


class _FakeCOSI:
    """Stands in for model.joblib: 3 classes, the first one gets more weight when the text says 'protein'."""
    classes_ = np.array(["A", "B", "C"])

    def predict_proba(self, X):
        out = []
        for _, r in X.iterrows():
            text = " ".join(str(v) for v in r.values).lower()
            a = 0.8 if "protein" in text else 0.4
            out.append([a, (1 - a) / 2, (1 - a) / 2])
        return np.array(out)


def _rec(q, text, cats=(), status="ok"):
    return {"query": q, "title": q, "url": f"https://en.wikipedia.org/wiki/{q}", "description": "", "status": status,
            "categories": list(cats), "text": text, "length": len(text) * 3}


def _toy_eval_data():
    pos = {c: [f"{c}{i}" for i in range(4)] for c in ["GA", "B", "C", "Start", "Stub"]}
    sets = {"pos": pos, "near": {"Genetics": [f"N{i}" for i in range(6)]}, "random": [f"R{i}" for i in range(6)],
            "easy": [f"E{i}" for i in range(4)], "discovery": [], "source": {}}
    A = {}
    for cls, ts in pos.items():
        for i, t in enumerate(ts):
            A[t] = _rec(t, "protein sequence alignment " * (2 + i) + cls, ["1950 births"] if t == "B0" else [])
    for t in sets["near"]["Genetics"]:
        A[t] = _rec(t, "gene inheritance trait genetics city")
    for t in sets["random"] + sets["easy"]:
        A[t] = _rec(t, "football city river town")
    A["E3"] = _rec("E3", "", status="missing")
    return sets, A


def test_labelled_frame(evaluate):
    sets, A = _toy_eval_data()
    L, R = evaluate.labelled_frame(sets, A)
    assert len(L) == len(R) == 20 + 6 + 6 + 3  # E3 is missing and dropped
    assert set(L["set"]) == {"CompBio", "Near field", "Random", "Lonnie examples"}
    assert L.y.sum() == 20 and L.loc[L["query"] == "B0", "bio"].item()
    assert L.loc[L["query"] == "GA0", "cls"].item() == "GA"


def test_evaluate_results_shape(evaluate):
    sets, A = _toy_eval_data()
    res = evaluate.evaluate(sets, A, _FakeCOSI(), folds=2)
    methods = {r["method"]: r for r in res["stage1"]}
    assert set(methods) == set(evaluate.METHODS)
    row = methods[evaluate.STEP1]
    assert set(row) >= {"all", "Lonnie examples", "Random", "Near field", "no biographies"}
    assert row["all"] > 0.9
    assert [r["min_chars"] for r in res["length_filter"]] == evaluate.LENGTH_THRESHOLDS
    assert {r["measure"] for r in res["stage2"]} >= {"Whole page size (bytes)", "Top score (Dan's tool)"}
    assert res["n"]["CompBio"] == 20 and res["bio"]["compbio_bio_n"] == 1
    assert res["model_classes"] == 3


def test_evaluate_is_deterministic(evaluate):
    sets, A = _toy_eval_data()
    a = evaluate.evaluate(sets, A, _FakeCOSI(), folds=2)
    b = evaluate.evaluate(sets, A, _FakeCOSI(), folds=2)
    assert a == b


def test_auc_undefined_for_one_class(wd):
    assert wd.auc(np.array([1, 0]), np.array([0.5, 0.2]), mask=np.array([True, False])) is None


# --- hideseek.py --------------------------------------------------------------

@pytest.fixture(scope="module")
def hideseek():
    return _load("hideseek")


def _toy_hide_data():
    sets, A = _toy_eval_data()
    coll = {t: c for c, ts in sets["pos"].items() for t in ts}
    H = {}
    hidden = []
    for i in range(10):
        t = f"H{i}"
        cls = ["Stub", "Start", "C", "B"][i % 4]
        coll[t] = cls
        hidden.append(t)
        H[t] = _rec(t, "protein structure sequence alignment genome " * (1 + i % 3), ["1960 births"] if i == 0 else [])
    disc = []
    for i in range(30):
        t = f"P{i}"
        disc.append(t)
        sets["source"][t] = "Genetics" if i < 24 else wd_source()
        A[t] = _rec(t, "city river football town genetics trait" if i % 5 else "protein city river")
    disc += ["GA0", "H3"]  # a labelled and a hidden article in the pool are dropped from it
    A["H3"] = H["H3"]
    sets["discovery"] = disc
    return sets, A, H, hidden, coll


def wd_source():
    return _load("wikidata").BIOINFO_SOURCE


def test_hideseek_pool_excludes_collection_and_hidden(hideseek):
    sets, A, H, hidden, coll = _toy_hide_data()
    hid, pool = hideseek.hidden_and_pool(sets, A, H, hidden, coll)
    titles = {r["title"] for r in pool}
    assert len(hid) == 10 and len(pool) == 30
    assert "GA0" not in titles and "H3" not in titles


def test_hideseek_results(hideseek):
    sets, A, H, hidden, coll = _toy_hide_data()
    res, scores = hideseek.hideseek(sets, A, H, hidden, coll, _FakeCOSI(), n_neg=10)
    assert set(res["methods"]) == set(hideseek.METHODS) | {hideseek.MORE}
    m = res["methods"][hideseek.PROTO]
    assert m["n_hidden"] == 10 and m["n_pool"] == 30 and m["auc"] > 0.9
    more = res["methods"][hideseek.MORE]
    assert more["n_pool"] == 30 - 10  # each fold scores the pool minus its 10 negatives
    assert [r["cls"] for r in res["by_class"]] == ["Stub", "Start", "C", "B"]  # GA is never hidden
    assert res["bio"]["n"] == 1
    assert len(scores) == 30 and scores["used_as_negative"].sum() == 20
    assert scores["score"].notna().all()
    assert list(scores.columns) == hideseek.POOL_COLUMNS


def test_hideseek_is_deterministic(hideseek):
    a, sa = hideseek.hideseek(*_toy_hide_data(), _FakeCOSI(), n_neg=10)
    b, sb = hideseek.hideseek(*_toy_hide_data(), _FakeCOSI(), n_neg=10)
    assert a == b and sa.equals(sb)


# --- report.py ----------------------------------------------------------------

@pytest.fixture(scope="module")
def report():
    return _load("report")


LABEL = "is_compbio (yes/no/unsure)"


def _toy_review():
    sheet, key = [], []
    for i in range(1, 101):
        tool = "Wikipedia classifier" if i <= 50 else "Dan"
        rank = i if i <= 50 else i - 50
        label = ("yes" if rank != 7 else "unsure") if tool != "Dan" else ("yes" if rank <= 3 else "no")
        sheet.append({"id": str(i), "title": f"T{i}", "url": "", "description": f"secret description {i}",
                      LABEL: label, "quality (Stub/Start/C/B)": "", "comment": ""})
        key.append({"id": str(i), "title": f"T{i}", "found_by": tool,
                    "rank_ours": str(rank if tool != "Dan" else 9999), "rank_dan": str(rank if tool == "Dan" else 9999),
                    "bio": str(tool != "Dan" and rank <= 4), "cosi": "X", "cosi_score": "0.5", "score": "0.9",
                    "source": ""})
    key[0]["found_by"] = "Both"
    key[0]["rank_dan"] = "2"
    return sheet, key


def test_review_counts(report):
    sheet, key = _toy_review()
    r = report.review_counts(sheet, key)
    ours, dan = r["Wikipedia classifier"], r["Dan"]
    assert ours["top50"] == {"yes": 49, "unsure": 1, "no": 0}
    assert ours["bands"]["1-10"] == {"yes": 9, "unsure": 1, "no": 0}
    assert dan["bands"]["1-10"]["yes"] == 4  # article 1 is shared and sits at Dan's rank 2
    assert ours["bio_proposed"] == 4 and ours["bio_yes"] == 4
    assert dan["bio_proposed"] == 1  # the shared article is a biography


def test_build_report_sections_and_privacy(report):
    sheet, key = _toy_review()
    sets, A = _toy_eval_data()
    ev = _load("evaluate").evaluate(sets, A, _FakeCOSI(), folds=2)
    hs, _ = _load("hideseek").hideseek(*_toy_hide_data(), _FakeCOSI(), n_neg=10)
    meta = {"fetch_date": "2026-11-20", "model": "model-16.joblib", "versions": {"Python": "3.12"}}
    md = report.build_report(ev, hs, sheet, key, meta)
    for heading in ["## Step 1", "## Hide-and-seek", "## Blind review", "## Quality", "## Caveats"]:
        assert heading in md
    assert "2026-11-20" in md and "model-16.joblib" in md and "Python 3.12" in md
    assert "44, 46, 62, 68, 79, 96" in md and "21–30" in md
    assert "secret description" not in md  # no article text in the report


# --- quality.py (Problem 2) ---------------------------------------------------

@pytest.fixture(scope="module")
def quality():
    return _load("quality")


def test_quality_predicts_by_page_size(quality):
    lengths = [1000, 1200, 5000, 6000, 20000, 25000, 90000, 100000]
    classes = ["Stub", "Stub", "Start", "Start", "C", "C", "B", "B"]
    m = quality.fit_class_model(lengths, classes)
    assert quality.predict_class(m, [800, 5500, 22000, 95000]) == ["Stub", "Start", "C", "B"]
    assert quality.predict_class(m, [0, 10 ** 9]) == ["Stub", "GA"]  # clipped to the scale


def test_quality_class_limits_are_increasing(quality):
    m = quality.fit_class_model([1000, 5000, 20000, 90000], ["Stub", "Start", "C", "B"])
    limits = list(quality.class_limits(m).values())
    assert list(quality.class_limits(m)) == ["Stub->Start", "Start->C", "C->B", "B->GA"]
    assert limits == sorted(limits)
    assert quality.predict_class(m, [limits[0] - 1, limits[0] + 1]) == ["Stub", "Start"]


def test_quality_scores_and_confusion(quality):
    y, p = [1, 2, 3, 4], [1, 3, 3, 2]
    assert quality.scores(y, p) == {"exact": 0.5, "within_one": 0.75, "mae": 0.75}
    cm = quality.confusion(y, p)
    assert cm[0][0] == 1 and cm[1][2] == 1 and cm[3][1] == 1 and sum(map(sum, cm)) == 4


def test_quality_evaluate_reports_every_method(quality):
    rng = np.random.default_rng(0)
    classes = [c for c in ["Stub", "Start", "C", "B", "GA"] for _ in range(10)]
    lengths = [float(np.exp(6 + 1.5 * quality.Q[c] + rng.normal(0, 0.2))) for c in classes]
    res = quality.evaluate(lengths, classes)
    assert res["n"] == 50 and set(res["n_by_class"].values()) == {10}
    assert "Baseline: always Start" in res["methods"] and len(res["methods"]) == 4
    assert res["methods"]["Linear regression (rounded)"]["exact"] > res["methods"]["Baseline: always Start"]["exact"]
    assert sum(map(sum, res["confusion"])) == 50


# --- expand.py (bigger search) ------------------------------------------------

@pytest.fixture(scope="module")
def expand():
    return _load("expand")


def test_select_new_filters_known_lists_and_rare_links(expand):
    deep = {"Gene X": "Category:A", "Known": "Category:A", "List of tools": "Category:A"}
    links = {"Gene X": 5, "Tool Y": 3, "Rare Z": 2, "Known": 9}
    new = expand.select_new(deep, links, known={"Known"}, min_links=3)
    assert set(new) == {"Gene X", "Tool Y"}
    assert new["Gene X"] == "deep category; linked to 5 collection articles"
    assert new["Tool Y"] == "linked to 3 collection articles"


def test_deep_categories_walks_subcategories_to_max_depth(expand, tmp_path):
    tree = {"Category:S": ["P1", "Category:D2"], "Category:D2": ["P2", "Category:D3"], "Category:D3": ["P3"]}

    def api(params):
        out = [{"ns": 14 if m.startswith("Category:") else 0, "title": m} for m in tree.get(params["cmtitle"], [])]
        return {"query": {"categorymembers": out}}

    (tmp_path / "d2").mkdir()
    (tmp_path / "d3").mkdir()
    assert set(expand.deep_categories(str(tmp_path / "d2"), ["Category:S"], api=api, max_depth=2)) == {"P1", "P2"}
    found = expand.deep_categories(str(tmp_path / "d3"), ["Category:S"], api=api, max_depth=3)
    assert found == {"P1": "Category:S", "P2": "Category:D2", "P3": "Category:D3"}


def test_backlinks_counts_and_follows_continuation(expand, tmp_path):
    def api(params):
        if "lhcontinue" not in params:
            pages = [{"title": "T1", "linkshere": [{"title": "L"}]}, {"title": "T2", "linkshere": [{"title": "L"}]}]
            return {"query": {"pages": pages}, "continue": {"lhcontinue": "k"}}
        return {"query": {"pages": [{"title": "T2", "linkshere": [{"title": "M"}]}]}}

    assert expand.backlinks(str(tmp_path), ["T1", "T2"], api=api) == {"L": 2, "M": 1}
    assert expand.backlinks(str(tmp_path), ["T1", "T2"], api=lambda p: pytest.fail("resumed")) == {"L": 2, "M": 1}


def test_training_sets_use_controls_and_pool_negatives(expand):
    import pandas as pd

    def rec(t):
        return {"title": t, "query": t, "status": "ok", "text": "x " * 50, "description": "", "categories": []}

    articles = {t: rec(t) for t in ["C1", "C2", "N1", "R1", "E1", "P1", "P2"]}
    sets = {"near": {"Genetics": ["N1"]}, "random": ["R1"], "easy": ["E1", "C2"]}
    pool = pd.DataFrame({"title": ["P1", "P2"], "used_as_negative": [True, False]})
    pos, neg = expand.training_sets({"C1": "B", "C2": "C"}, sets, articles, pool)
    assert sorted(r["title"] for r in pos) == ["C1", "C2"]
    assert sorted(r["title"] for r in neg) == ["E1", "N1", "P1", "R1"]


def test_saved_step1_classifier_loads():
    import joblib
    clf = joblib.load(os.path.join(WIKI_DIR, "models", "step1_classifier.joblib"))
    p = clf.predict_proba(["Sequence alignment. Bioinformatics method. Sequence alignment compares DNA and protein "
                           "sequences to find similar regions.", "Mexico City. Capital of Mexico. Mexico City is "
                                                                 "the capital and largest city of Mexico."])[:, 1]
    assert p[0] > 0.5 > p[1]


# --- labelled_list.py (the 172 positives and 192 negatives) --------------------

def test_best_cutoff_and_confusion():
    import pandas as pd
    ll = _load("labelled_list")
    assert ll.best_cutoff([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.9]) == 0.3
    T = pd.DataFrame({"label": ["positive (CompBio)", "negative", "negative"],
                                        "says": [True, True, False]})
    assert ll.confusion(T, "says") == {"TP": 1, "FN": 0, "FP": 1, "TN": 1}


# --- fig_cosi_scores.py --------------------------------------------------------

def test_youden_best_cutoff_and_counts():
    fig = _load("fig_cosi_scores")
    y, s = np.array([0, 0, 0, 1, 1, 1]), np.array([0.1, 0.2, 0.6, 0.5, 0.7, 0.9])
    _, sens, spec, j, best = fig.youden(y, s)
    assert best == 0.5 and np.allclose(j, sens + spec - 1)
    m = fig.at_cutoff(y, s, 0.5)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (3, 0, 1, 2) and m["accuracy"] == 5 / 6


# --- top100_list.py (manual review of the top 100) ---------------------------


def test_top100_table_labels_and_sources():
    import pandas as pd
    tl = _load("top100_list")
    pool = pd.DataFrame({"title": list("abcde"), "url": "u", "description": "", "score": [0.5, 0.9, 0.8, 0.7, 0.1],
                         "bio": False, "cosi": "X", "cosi_score": 0.2, "source": "s"})
    key = pd.DataFrame({"id": [68, 3, 9], "title": ["b", "c", "zz"]})
    sheet = pd.DataFrame({"id": [68, 3, 9], "is_compbio (yes/no/unsure)": ["unsure", "yes", "no"]})
    p3 = pd.DataFrame({"title": ["d", "a"], "is_compbio": ["no", "yes"]})
    T = tl.top100_table(pool, key, sheet, p3, n=4, blind_n=2)
    assert T.title.tolist() == ["b", "c", "d", "a"]
    assert T.is_compbio.tolist() == ["unsure", "yes", "no", "yes"]
    assert T.labelled_by.tolist() == [tl.BLIND_AI, tl.BLIND, tl.CONFIRMED, tl.CONFIRMED]
    with pytest.raises(ValueError):
        tl.top100_table(pool, key, sheet, p3.head(1), n=4, blind_n=2)


def test_top100_review_columns():
    import pandas as pd
    tl = _load("top100_list")
    q = _load("quality")
    model = q.fit_class_model([500, 600, 5000, 6000, 50000, 60000], ["Stub", "Stub", "Start", "Start", "C", "C"])
    T = pd.DataFrame({"title": ["a", "b"], "score": [0.9, 0.8], "biography": [True, False],
                      "cosi_top": "X", "cosi_top_score": 0.3})
    recs = {"a": {"length": 550, "categories": ["Living people"]},
            "b": {"length": 55000, "categories": ["1950 births", "1999 deaths"]}}
    T2 = tl.add_review_columns(T, recs, model)
    assert T2.est_class.tolist() == ["Stub", "C"]
    assert T2.person_type.tolist() == ["living person", "biography (not living)"]
    assert T2.human_cosi.tolist() == ["", ""]
    assert list(T2.columns) == ["title", "score", "est_class", "biography", "person_type", "cosi_top",
                                "cosi_top_score", "human_cosi", "human_note"]
    T3 = tl.add_review_columns(T, recs, model, {"a": "BOSC; VarI"}, {"b": "note"})
    assert T3.human_cosi.tolist() == ["BOSC; VarI", ""] and T3.human_note.tolist() == ["", "note"]
    assert tl.person_type(["Bioinformatics"]) == "not a person"
    with pytest.raises(ValueError):
        tl.add_review_columns(T, {"a": recs["a"]}, model)


def test_new_candidates_table_keeps_score_05():
    import pandas as pd
    nl = _load("new_candidates_list")
    D = pd.DataFrame({"title": list("abc"), "url": "u", "description": [None, "d", "e"], "score": [0.6, 0.4, 0.9],
                      "found_by": "f", "est_class": "Start", "page_bytes": 100, "bio": [False, True, False],
                      "cosi": "X", "cosi_score": 0.2})
    T = nl.new_candidates_table(D)
    assert T.title.tolist() == ["c", "a"] and T["rank"].tolist() == [1, 2]
    assert T.description.tolist() == ["e", ""]


def test_candidate_table_ranks_and_groups():
    import pandas as pd
    cl = _load("candidate_list")
    pool = pd.DataFrame({"title": list("abc"), "url": "u", "description": [None, "d", "e"],
                         "source": [cl.CORE, "Genetics", "Physics"], "bio": [False, True, False],
                         "score": [0.2, 0.9, 0.6], "proto": [0.7, 0.1, 0.5], "cosi": "X", "cosi_score": 0.3,
                         "used_as_negative": [False, False, True]})
    T = cl.candidate_table(pool)
    assert T.title.tolist() == ["b", "c", "a"] and T["rank"].tolist() == [1, 2, 3]
    assert T.my_says_compbio.tolist() == [True, True, False]
    assert T.group.tolist() == ["related field", "related field", "Bioinformatics/Computational biology"]
    assert T.description.tolist() == ["d", "e", ""]


def test_hideseek_return_hidden_ranks():
    hs = _load("hideseek")
    res, scores, ranks = hs.hideseek(*_toy_hide_data(), _FakeCOSI(), n_neg=10, return_hidden=True)
    assert len(ranks) == res["n_hidden"]
    assert list(ranks.columns) == ["title", "cls", "bio", "proto", "more", "dan", "proto_score", "more_score",
                                   "dan_score"]
    assert ranks[["proto", "more", "dan"]].apply(lambda c: c.between(0, 1).all()).all()
    assert int(ranks.bio.sum()) == res["bio"]["n"]


# --- fig_biographies.py (Figure S2) ------------------------------------------


def test_found_at_cutoff_and_blind_counts():
    import pandas as pd
    fb = _load("fig_biographies")
    r = fb.found_at_cutoff(np.array([0.9, 0.1, 0.8, 0.7, 0.2]), np.array([True, True, False, False, False]), 0.5)
    assert (r["bio_found"], r["n_bio"], r["other_found"], r["n_other"]) == (1, 2, 2, 3)
    assert r["share_bio"] == 0.5 and 0 <= r["p"] <= 1
    key = pd.DataFrame({"id": [1, 2, 3], "found_by": ["Dan", "Wikipedia classifier", "Both"],
                        "bio": [False, True, False]})
    sheet = pd.DataFrame({"id": [1, 2, 3], "is_compbio (yes/no/unsure)": ["no", "yes", "unsure"]})
    b = fb.blind_counts(key, sheet)
    assert b["dan"]["other"] == {"yes": 0, "unsure": 1, "no": 1}
    assert b["mine"]["bio"] == {"yes": 1, "unsure": 0, "no": 0}
    assert b["mine"]["other"]["unsure"] == 1


def test_lonnie_test_stats_and_summary():
    import pandas as pd
    lt = _load("lonnie_test")
    P = np.array([[0.7, 0.2, 0.1], [0.34, 0.33, 0.33], [0.3, 0.3, 0.4]])
    s = lt.article_stats(P, ["A", "B", "C"])
    assert [r["top_cosi"] for r in s] == ["A", "A", "C"] and s[0]["cosis"] == ["A", "B", "C"]
    assert s[0]["profile"] == [0.7, 0.2, 0.1] and abs(s[0]["range"] - 0.6) < 1e-12
    df = pd.DataFrame([{"group": g, "article": a, **r} for g, a, r in
                       zip(["GA (good)", "Not CompBio", "Stub"], ["x", "y", "z"], s)])
    out = lt.summarize(df)
    assert out["max_top_not_compbio"] == 0.34 and out["compbio_above"] == 2 and out["compbio_below"] == []
    assert set(out["groups"]) == {"GA (good)", "Not CompBio", "Stub or C"}


def test_lonnie_test_articles_file():
    import pandas as pd
    lt = _load("lonnie_test")
    A = pd.read_csv(lt.ARTICLES)
    assert A.group.value_counts().to_dict() == {"GA (good)": 10, "Not CompBio": 10, "Stub": 5, "C": 5}
    assert A[A.group == "Not CompBio"].article.tolist() == lt.NOT_COMPBIO
