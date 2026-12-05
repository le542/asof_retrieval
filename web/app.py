"""AsOf web app: search a Kalshi question as of a point in time, and compare the retrieval systems.

Usage (from the repo root; needs Java 21 like the rest of pyserini):
    python -m web.app                # http://127.0.0.1:8000
    python -m web.app --port 8080
    python -m web.app --cached       # reuse the saved leaderboard if it's still current (faster restarts)

Pages:
  /             Search. Pick one of the 59 labeled questions (or type your own),
                an as_of time and a system. A comparison card runs all 4 systems:
                for a labeled question it ranks them by NDCG@10; for a typed
                question it shows each system's top 3 (there are no grades to
                score against). Both show how much the systems' top 10s overlap.
  /leaderboard  All systems scored on all 59 questions: overall ranking,
                significance tests, head-to-head records, per-series and
                per-question tables. Computed once at startup by running every
                question through every system, so it always matches the search page.
"""

import argparse
import hashlib
import inspect
import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, render_template, request, url_for

import retrieval.evaluate as evaluate_module
import retrieval.search as search_module
from retrieval.build_index import CORPUS_PATH, EMBEDDINGS_PATH, INDEX_DIR, METADATA_PATH
from retrieval.evaluate import (CUTOFF, QRELS_PATH, QUERIES_PATH, SERIES_ORDER, compare_systems,
                                load_qrels, mean, ndcg_at_k, precision_at_k)
from retrieval.search import _DATE_TOKENS, SYSTEMS, Retriever, clean_query, load_queries, parse_time

LEADERBOARD_CACHE = Path("indexes/leaderboard_cache.json")  # gitignored with the other build artifacts
SNIPPET_CHARS = 320
DEFAULT_AS_OF = "2025-12-31T23:59"
SIGNIFICANCE_TRIALS = 100_000  # same as retrieval.evaluate; ~3s at startup
EPS = 1e-9
SOURCE_NAMES = {
    "bls.gov": "BLS",
    "bea.gov": "BEA",
    "federalreserve.gov": "Federal Reserve",
    "libertystreeteconomics.newyorkfed.org": "NY Fed Liberty Street",
}
SYSTEM_LABELS = {
    "bm25": "BM25 (keyword baseline)",
    "bm25_decay": "BM25 + recency decay",
    "rm3": "BM25 + RM3 query expansion",
    "hybrid": "Hybrid (BM25 + semantic, RRF)",
}

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # template edits show up on the next page load, no restart
_state = {}
_lock = threading.Lock()  # LuceneSearcher is stateful (set_bm25 per search), so serialize searches


# ---------- helpers ----------

def to_input_value(iso):
    """ISO timestamp -> value for <input type=datetime-local>, in UTC."""
    return parse_time(iso).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def fmt_time(iso):
    dt = parse_time(iso)
    return dt.strftime("%Y-%m-%d %H:%M ") + dt.strftime("%z")[:3] + ":" + dt.strftime("%z")[3:]


def fmt_long(dt):
    """e.g. 'April 10, 2025 12:25 UTC'."""
    dt = dt.astimezone(timezone.utc)
    return f"{dt:%B} {dt.day}, {dt:%Y %H:%M} UTC"


def score(ranked, judged):
    """Metrics for one ranked list of doc_ids against one question's grades."""
    top10 = set(ranked[:CUTOFF])
    return {
        "p10": precision_at_k(ranked, judged),
        "ndcg10": ndcg_at_k(ranked, judged),
        "top_found": sum(1 for d, g in judged.items() if g == 2 and d in top10),
        "top": sum(1 for g in judged.values() if g == 2),
    }


def places(values):
    """Competition ranking (1, 2, 2, 4) of values, highest first; ties share a place."""
    return [1 + sum(1 for o in values if o > v + EPS) for v in values]


def best_of(values_by_key):
    top = max(values_by_key.values())
    return [k for k, v in values_by_key.items() if v >= top - EPS]


def search_all(retriever, query, as_of):
    """Each system's top-10 doc_ids. Caller holds _lock."""
    return {s: [h["doc_id"] for h in retriever.search(query, as_of=as_of, system=s, k=CUTOFF)]
            for s in SYSTEMS}


def overlap(tops):
    """Symmetric matrix: overlap[a][b] = docs shared by a's and b's top 10 (None on the diagonal)."""
    return {a: {b: None if a == b else {"shared": len(set(tops[a]) & set(tops[b])),
                                        "of": max(len(tops[a]), len(tops[b]))}
                for b in SYSTEMS}
            for a in SYSTEMS}


def query_parts(query):
    """Split the query into (text, removed) pieces, marking the date words clean_query strips."""
    if not clean_query(query):  # everything would be stripped, so search() keeps the original
        return [(query, False)]
    parts, last = [], 0
    for m in _DATE_TOKENS.finditer(query):
        parts += [(query[last:m.start()], False), (m.group(), True)]
        last = m.end()
    parts.append((query[last:], False))
    return [p for p in parts if p[0]]


# ---------- startup ----------

def build_leaderboard(retriever, queries, qrels):
    """Run all questions through all systems at their own as_of and summarize."""
    per_question = defaultdict(dict)  # system -> qid -> score()
    for q in queries:
        for system, ranked in search_all(retriever, q["query"], q["as_of"]).items():
            per_question[system][q["qid"]] = score(ranked, qrels.get(q["qid"], {}))
    qids = [q["qid"] for q in queries]

    def avg(system, key, ids=qids):
        return mean(per_question[system][i][key] for i in ids)

    order = sorted(SYSTEMS, key=lambda s: -avg(s, "ndcg10"))
    ndcg = {q: {s: per_question[s][q]["ndcg10"] for s in order} for q in qids}
    wins = {s: sum(1 for q in qids if s in best_of(ndcg[q])) for s in order}

    overall = [{"system": s, "ndcg10": avg(s, "ndcg10"), "p10": avg(s, "p10"),
                "top_found": sum(per_question[s][q]["top_found"] for q in qids), "wins": wins[s]}
               for s in order]
    for key, field in (("ndcg", "ndcg10"), ("p10", "p10"), ("top", "top_found"), ("wins", "wins")):
        top = max(r[field] for r in overall)
        for r in overall:
            r.setdefault("best", {})[key] = r[field] >= top - EPS
    for r, place in zip(overall, places([r["ndcg10"] for r in overall])):
        r["place"] = place

    # significance + head-to-head; pairs come out higher-ranked first because `order` is sorted
    metric_input = {s: {q: {"P@10": per_question[s][q]["p10"], "NDCG@10": per_question[s][q]["ndcg10"]}
                        for q in qids} for s in order}
    comparisons = compare_systems(metric_input, qids, SIGNIFICANCE_TRIALS)
    significance = {}
    h2h = {a: {} for a in order}
    for c in comparisons:
        pair = significance.setdefault((c["a"], c["b"]), {"a": c["a"], "b": c["b"]})
        pair[c["metric"]] = {"diff": c["diff"], "p": c["p_rand_holm"]}
        if c["metric"] == "NDCG@10":
            h2h[c["a"]][c["b"]] = {"w": c["wins"], "l": c["losses"], "t": c["ties"]}
            h2h[c["b"]][c["a"]] = {"w": c["losses"], "l": c["wins"], "t": c["ties"]}

    by_series = defaultdict(list)
    for q in queries:
        by_series[q["series"]].append(q["qid"])
    series_names = [s for s in SERIES_ORDER if s in by_series] + sorted(set(by_series) - set(SERIES_ORDER))
    series = []
    for name in series_names + ["All"]:
        ids = qids if name == "All" else by_series[name]
        row = {"name": name, "n": len(ids)}
        for metric, key in (("NDCG@10", "ndcg10"), ("P@10", "p10")):
            values = {s: avg(s, key, ids) for s in order}
            row[metric] = {"scores": values, "best": best_of(values)}
        series.append(row)

    questions = [{"qid": q["qid"], "query": q["query"], "series": q["series"],
                  "scores": ndcg[q["qid"]], "best": best_of(ndcg[q["qid"]])} for q in queries]

    return {
        "n": len(qids), "order": order, "overall": overall, "metrics": ["NDCG@10", "P@10"],
        "top_total": sum(score([], qrels.get(q, {}))["top"] for q in qids),
        "significance": list(significance.values()), "h2h": h2h, "series": series,
        "questions": questions, "per_question": per_question,
    }


def leaderboard_fingerprint():
    """Hash of everything the leaderboard depends on, so a cached copy is only reused while it's current.

    Covers the questions, qrels, doc metadata, the indexes (file sizes and
    modification times; hashing the Lucene files would be slow), the retrieval
    and evaluation code, system settings, and the leaderboard functions in this
    file. Editing templates or routes doesn't invalidate the cache.
    """
    h = hashlib.sha256()
    for path in (QUERIES_PATH, QRELS_PATH, METADATA_PATH, Path(search_module.__file__), Path(evaluate_module.__file__)):
        h.update(path.read_bytes())
    for path in sorted([EMBEDDINGS_PATH, *INDEX_DIR.iterdir()]):
        stat = path.stat()
        h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for fn in (build_leaderboard, score, places, best_of, search_all):
        h.update(inspect.getsource(fn).encode())
    h.update(json.dumps([SYSTEMS, CUTOFF, SIGNIFICANCE_TRIALS], sort_keys=True).encode())
    return h.hexdigest()


def cached_leaderboard(fingerprint):
    """The cached leaderboard if it matches `fingerprint`, else None (with the reason printed)."""
    try:
        cache = json.loads(LEADERBOARD_CACHE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"No leaderboard cache at {LEADERBOARD_CACHE}; computing it.")
        return None
    except (OSError, ValueError) as e:
        print(f"Couldn't read {LEADERBOARD_CACHE} ({e}); recomputing.")
        return None
    if cache.get("fingerprint") != fingerprint:
        print("Leaderboard cache is out of date (questions, labels, index or retrieval code changed); recomputing.")
        return None
    return cache["leaderboard"]


def load_state(use_cache=False):
    """Load the retriever (starts the JVM), static data and the leaderboard once.

    With use_cache, reuse indexes/leaderboard_cache.json when it's still current
    instead of re-running all 59 questions through all 4 systems. The cache is
    rewritten whenever the leaderboard is computed.
    """
    if _state:
        return _state
    queries = load_queries(QUERIES_PATH)
    qrels = load_qrels(QRELS_PATH)
    snippets = {}
    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = " ".join(doc["body"].split())
            snippets[doc["doc_id"]] = text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else "")
    retriever = Retriever()
    fingerprint = leaderboard_fingerprint()
    leaderboard = cached_leaderboard(fingerprint) if use_cache else None
    with _lock:
        if leaderboard is None:
            leaderboard = build_leaderboard(retriever, queries, qrels)
            LEADERBOARD_CACHE.write_text(json.dumps({"fingerprint": fingerprint, "leaderboard": leaderboard}),
                                         encoding="utf-8")
        else:
            print(f"Using cached leaderboard from {LEADERBOARD_CACHE}.")
            # the leaderboard run would have loaded the embedding model; do it now so the first search is fast
            retriever.search("warm up", system="hybrid", k=1)
    _state.update(retriever=retriever, queries=queries, by_qid={q["qid"]: q for q in queries},
                  qrels=qrels, snippets=snippets, leaderboard=leaderboard)
    return _state


# ---------- per-question comparison ----------

def explain_edit(question, query, as_of, judged, published):
    """Why a labeled question's grades may not fit an edited query/as_of, for the "?" tooltip.

    Returns a dict with only the cases that apply: "earlier" (relevant docs not
    yet published), "later" (ungraded docs now eligible), "text" (query reworded).
    The labels were made for the question's original text and as_of: every doc
    published by that as_of was graded, nothing after it was.
    """
    original = parse_time(question["as_of"])
    out = {"original_as_of": fmt_long(original), "relevant": len(judged)}
    if as_of < original:
        out["earlier"] = {"missing": sum(1 for d in judged if published[d] > as_of)}
    elif as_of > original:
        out["later"] = {"ungraded": sum(1 for t in published.values() if original < t <= as_of)}
    if query != question["query"]:
        out["text"] = True
    return out


def p10_max(judged):
    """Best P@10 any ranking can reach: P@10 always divides by 10, so a question with
    fewer than 10 relevant docs can't reach 1.0."""
    return min(sum(1 for g in judged.values() if g > 0), CUTOFF) / CUTOFF


def build_compare(tops, judged, titles, href):
    """Comparison card data: a ranking when there are grades, otherwise each system's top 3."""
    out = {"overlap": overlap(tops)}
    if judged is None:
        out["cards"] = [{"system": s, "href": href(s), "top": [titles[d] for d in tops[s][:3]]}
                        for s in SYSTEMS]
        return out
    rows = [{"system": s, "href": href(s), **score(tops[s], judged)} for s in SYSTEMS]
    rows.sort(key=lambda r: (-r["ndcg10"], -r["p10"]))
    best = max(r["ndcg10"] for r in rows)
    for r, place in zip(rows, places([r["ndcg10"] for r in rows])):
        r["place"], r["best"] = place, r["ndcg10"] >= best - EPS
    out["ranked"] = rows
    out["p10_max"] = p10_max(judged)
    return out


# ---------- routes ----------

@app.route("/")
def index():
    state = load_state()
    args = request.args
    system = args.get("system", "hybrid")
    if system not in SYSTEMS:
        system = "hybrid"
    max_results = len(state["retriever"].metadata)  # every doc in the corpus (131)
    k = min(max(args.get("k", 10, type=int), 1), max_results)
    qid = args.get("qid", "")
    question = state["by_qid"].get(qid)

    # a picked question fills in the text and as_of; the form's JS keeps them in sync
    query = args.get("query", "").strip() or (question["query"] if question else "")
    as_of_input = args.get("as_of", "") or (to_input_value(question["as_of"]) if question else DEFAULT_AS_OF)

    ctx = {
        "page": "search",
        # newest first: later questions have many more relevant docs, so early-2025 ones
        # (1-2 relevant docs, P@10 capped at 0.1-0.2) shouldn't be the first thing people click
        "queries": sorted(state["queries"], key=lambda q: q["as_of"], reverse=True), "systems": SYSTEM_LABELS, "system": system,
        "k": k, "max_results": max_results, "qid": qid if question else "", "query": query, "as_of": as_of_input,
        "question": question, "hits": None, "compare": None, "labels": None, "error": None,
        "missing_query": False,
        "date_pattern": _DATE_TOKENS.pattern,  # the page previews which date words clean_query() drops
    }
    if not query:
        # A bare "/" is the first visit. Any submitted form field means Search was pressed with
        # nothing to search. The page's JS normally catches that first; this covers
        # whitespace-only text and browsers without JS.
        ctx["missing_query"] = bool(args)
        return render_template("index.html", **ctx)

    try:
        as_of = datetime.fromisoformat(as_of_input).replace(tzinfo=timezone.utc)
    except ValueError:
        ctx["error"] = f"Couldn't read the as-of time {as_of_input!r}."
        return render_template("index.html", **ctx)

    retriever = state["retriever"]
    with _lock:
        hits = retriever.search(query, as_of=as_of, system=system, k=k)
        tops = search_all(retriever, query, as_of)
    published = retriever.published
    judged = state["qrels"].get(qid, {}) if question else None

    for hit in hits:
        hit["source_name"] = SOURCE_NAMES.get(hit["source"], hit["source"])
        hit["published_fmt"] = fmt_time(hit["published_at"])
        hit["snippet"] = state["snippets"].get(hit["doc_id"], "")
        hit["grade"] = judged.get(hit["doc_id"], 0) if question else None

    def href(s):
        return url_for("index", qid=ctx["qid"], query=query, as_of=as_of_input, system=s, k=k)

    titles = {d: m["title"] for d, m in retriever.metadata.items()}
    ctx.update(
        hits=hits,
        compare=build_compare(tops, judged, titles, href),
        query_parts=query_parts(query),
        query_has_removed=any(removed for _, removed in query_parts(query)),
        as_of_fmt=as_of.strftime("%Y-%m-%d %H:%M UTC"),
        eligible=sum(1 for t in published.values() if t <= as_of),
        total_docs=len(published),
        leaks=sum(1 for h in hits if published[h["doc_id"]] > as_of),
    )
    if question:
        ranked = [h["doc_id"] for h in hits]
        found = set(ranked)
        ctx["labels"] = {
            "p10": precision_at_k(ranked, judged), "ndcg10": ndcg_at_k(ranked, judged),
            "p10_max": p10_max(judged),
            "relevant": len(judged), "relevant_found": sum(1 for d in judged if d in found),
            "top": sum(1 for g in judged.values() if g == 2),
            "top_found": sum(1 for d, g in judged.items() if g == 2 and d in found),
            "metrics_valid": k >= 10,
            "edited": query != question["query"] or as_of_input != to_input_value(question["as_of"]),
            "explain": explain_edit(question, query, as_of, judged, published),
        }
    return render_template("index.html", **ctx)


@app.route("/leaderboard")
def leaderboard():
    state = load_state()
    lb = state["leaderboard"]
    for q in lb["questions"]:
        q["href"] = url_for("index", qid=q["qid"], system=q["best"][0])
    return render_template("leaderboard.html", page="leaderboard", systems=SYSTEM_LABELS, lb=lb)


def main():
    parser = argparse.ArgumentParser(description="AsOf web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cached", action="store_true",
                        help=f"reuse the leaderboard saved in {LEADERBOARD_CACHE} if nothing it depends on "
                             "has changed, instead of re-scoring all systems (faster restarts)")
    args = parser.parse_args()
    print("Loading index and models (starts the JVM)...")
    load_state(use_cache=args.cached)
    print(f"Ready: http://{args.host}:{args.port}")
    # threaded=False: pyserini's JVM objects stay on the thread that created them
    app.run(host=args.host, port=args.port, threaded=False, debug=False)


if __name__ == "__main__":
    main()
