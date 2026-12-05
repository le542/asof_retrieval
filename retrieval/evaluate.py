"""Score TREC run files against the qrels: P@10 and NDCG@10, overall, per series, with significance tests.

Usage (from the repo root; no Java or API key needed):
    python -m retrieval.evaluate                          # all runs/*.txt -> results/
    python -m retrieval.evaluate --runs runs/bm25.txt runs/hybrid.txt --no-write

Metric definitions (they match trec_eval's P.10 and ndcg_cut.10):
    P@10     relevant (grade >= 1) docs in the top 10, divided by 10 (always 10,
             even when a query has fewer than 10 eligible docs).
    NDCG@10  gain = grade (0/1/2), discount = log2(rank + 1); the ideal ranking
             is built from every judged-relevant doc for the query (the qrels
             already only hold docs published before the query's as_of).
Queries missing from a run score 0. Docs are taken in the run's rank-column
order, i.e. the order the system returned them. trec_eval instead re-sorts by
score and breaks exact ties by doc_id; hybrid's reciprocal rank fusion produces
exact ties (a doc ranked 1st/2nd scores the same as one ranked 2nd/1st), so
trec_eval would score a ranking the system never showed. For runs without tied
scores the two agree exactly.

Significance: every pair of systems is compared per metric with a two-sided
paired randomization test (sign flips of the per-query differences) and a
paired t-test. With 4 systems there are 6 comparisons per metric, so p-values
are also Holm-adjusted within each metric.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from retrieval.search import load_queries

QUERIES_PATH = Path("data/queries.jsonl")
QRELS_PATH = Path("data/qrels.txt")
RUNS_DIR = Path("runs")
RESULTS_DIR = Path("results")
CUTOFF = 10
METRICS = ("P@10", "NDCG@10")
SYSTEM_ORDER = ["bm25", "bm25_decay", "rm3", "hybrid"]  # report order; other runs go after
SERIES_ORDER = ["KXFEDDECISION", "KXCPI", "KXCPIYOY", "KXPCECORE", "KXPAYROLLS", "KXU3", "KXGDP"]


def load_qrels(path=QRELS_PATH):
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qid, doc_id, grade = line.split()
                qrels[qid][doc_id] = int(grade)
    return qrels


def load_run(path):
    """qid -> doc_ids in the run's rank order (what the system actually returned)."""
    hits = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qid, _, doc_id, rank, _, _ = line.split()
                hits[qid].append((int(rank), doc_id))
    return {qid: [d for _, d in sorted(h)] for qid, h in hits.items()}


def precision_at_k(ranked, judged, k=CUTOFF):
    return sum(1 for d in ranked[:k] if judged.get(d, 0) > 0) / k


def ndcg_at_k(ranked, judged, k=CUTOFF):
    dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(judged.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def score_run(run, qrels, qids):
    """qid -> {metric: value} for every query in qids."""
    return {
        qid: {
            "P@10": precision_at_k(run.get(qid, []), qrels.get(qid, {})),
            "NDCG@10": ndcg_at_k(run.get(qid, []), qrels.get(qid, {})),
        }
        for qid in qids
    }


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def randomization_test(a, b, trials=100_000, seed=0):
    """Two-sided paired randomization test on the mean difference (Smucker et al., 2007)."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    if observed < 1e-12:
        return 1.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (trials + 1)


def paired_t_test(a, b):
    from scipy.stats import ttest_rel

    if all(abs(x - y) < 1e-12 for x, y in zip(a, b)):
        return 1.0
    return float(ttest_rel(a, b).pvalue)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare_systems(per_query, qids, trials):
    rows = []
    for metric in METRICS:
        pairs = list(combinations(per_query, 2))
        stats = []
        for sys_a, sys_b in pairs:
            a = [per_query[sys_a][q][metric] for q in qids]
            b = [per_query[sys_b][q][metric] for q in qids]
            stats.append({
                "metric": metric, "a": sys_a, "b": sys_b,
                "mean_a": mean(a), "mean_b": mean(b), "diff": mean(a) - mean(b),
                "wins": sum(x > y + 1e-12 for x, y in zip(a, b)),
                "losses": sum(y > x + 1e-12 for x, y in zip(a, b)),
                "ties": sum(abs(x - y) <= 1e-12 for x, y in zip(a, b)),
                "p_rand": randomization_test(a, b, trials),
                "p_t": paired_t_test(a, b),
            })
        for s, adj in zip(stats, holm([s["p_rand"] for s in stats])):
            s["p_rand_holm"] = adj
        rows.extend(stats)
    return rows


# ---------- reporting ----------

def fmt(x):
    return f"{x:.4f}"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def bold_best(values):
    best = max(values)
    return [f"**{fmt(v)}**" if abs(v - best) < 1e-12 else fmt(v) for v in values]


def build_report(per_query, queries, qrels, comparisons, trials):
    systems = list(per_query)
    qids = [q["qid"] for q in queries]
    by_series = defaultdict(list)
    for q in queries:
        by_series[q["series"]].append(q["qid"])
    series = [s for s in SERIES_ORDER if s in by_series] + sorted(set(by_series) - set(SERIES_ORDER))

    out = ["# Evaluation Results", ""]
    out.append(f"{len(qids)} Kalshi questions, {sum(len(v) for v in qrels.values())} relevant judgments "
               f"(`data/qrels.txt`), runs from `runs/`. Generated by `python -m retrieval.evaluate`; "
               f"metric definitions are in that module's docstring (trec_eval `P.10` / `ndcg_cut.10`, "
               f"scored in each system's own rank order).")
    out += ["", "## Overall", ""]
    cols = {m: bold_best([mean(per_query[s][q][m] for q in qids) for s in systems]) for m in METRICS}
    out.append(md_table(["System", *METRICS], [[s, *(cols[m][i] for m in METRICS)] for i, s in enumerate(systems)]))
    out += ["", "Best per column in bold.", ""]

    for metric in METRICS:
        out += [f"## {metric} by series", ""]
        rows = []
        for name in series:
            vals = bold_best([mean(per_query[s][q][metric] for q in by_series[name]) for s in systems])
            rows.append([name, len(by_series[name]), *vals])
        rows.append(["**All**", len(qids), *bold_best([mean(per_query[s][q][metric] for q in qids) for s in systems])])
        out += [md_table(["Series", "n", *systems], rows), ""]

    out += ["## Significance", "",
            f"Pairwise, two-sided, paired over the {len(qids)} questions. `p (rand)` is a randomization test "
            f"({trials:,} sign-flip trials), `p (Holm)` is that p-value Holm-adjusted across the "
            f"{len(comparisons) // len(METRICS)} pairs of each metric, `p (t)` is a paired t-test. "
            "W/L/T counts questions where A beats, loses to, or ties B.", ""]
    for metric in METRICS:
        rows = [[f"{c['a']} vs {c['b']}", fmt(c["diff"]), f"{c['wins']}/{c['losses']}/{c['ties']}",
                 fmt_p(c["p_rand"]), fmt_p(c["p_rand_holm"]), fmt_p(c["p_t"])]
                for c in comparisons if c["metric"] == metric]
        out += [f"### {metric}", "",
                md_table(["A vs B", "Mean diff (A−B)", "W/L/T", "p (rand)", "p (Holm)", "p (t)"], rows), ""]

    short = [q for q in qids if sum(1 for _ in qrels.get(q, {})) < CUTOFF]
    if short:
        out += ["## Notes", "",
                f"- {len(short)} questions have fewer than {CUTOFF} relevant docs, so their best possible P@10 "
                f"is below 1: " + ", ".join(f"`{q}` ({len(qrels[q])})" for q in short) + ".", ""]
    return "\n".join(out)


def write_per_query(per_query, queries, path):
    systems = list(per_query)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "series", "system", *METRICS])
        for q in queries:
            for s in systems:
                writer.writerow([q["qid"], q["series"], s, *(f"{per_query[s][q['qid']][m]:.4f}" for m in METRICS)])


def main():
    parser = argparse.ArgumentParser(description="P@10 / NDCG@10 evaluation of TREC run files")
    parser.add_argument("--runs", nargs="+", type=Path, help="run files (default: runs/*.txt)")
    parser.add_argument("--qrels", type=Path, default=QRELS_PATH)
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--trials", type=int, default=100_000, help="randomization test trials")
    parser.add_argument("--no-write", action="store_true", help="print the report, don't write files")
    args = parser.parse_args()

    run_paths = args.runs or sorted(RUNS_DIR.glob("*.txt"))
    if not run_paths:
        raise SystemExit(f"no run files in {RUNS_DIR}/; run retrieval.search with --run first")
    rank = {name: i for i, name in enumerate(SYSTEM_ORDER)}
    run_paths = sorted(run_paths, key=lambda p: (rank.get(p.stem, len(rank)), p.stem))

    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels)
    qids = [q["qid"] for q in queries]
    if missing := [q for q in qids if q not in qrels]:
        print(f"warning: {len(missing)} questions have no relevant judgments (score 0): {missing}")

    per_query = {}
    for path in run_paths:
        run = load_run(path)
        if extra := set(run) - set(qids):
            print(f"warning: {path} has {len(extra)} qids not in {args.queries}; ignored")
        per_query[path.stem] = score_run(run, qrels, qids)

    comparisons = compare_systems(per_query, qids, args.trials) if len(per_query) > 1 else []
    report = build_report(per_query, queries, qrels, comparisons, args.trials)
    print(report)
    if not args.no_write:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "evaluation.md").write_text(report + "\n", encoding="utf-8")
        write_per_query(per_query, queries, args.out_dir / "per_query.csv")
        print(f"\nwrote {args.out_dir / 'evaluation.md'} and {args.out_dir / 'per_query.csv'}")


if __name__ == "__main__":
    main()
