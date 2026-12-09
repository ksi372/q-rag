"""
Offline experiments for the Q-RAG report.

Uses the project's own server/qubo.py (build_qubo, solve_annealing, select_chunks)
unchanged. No LLM, no embeddings model, no database: candidate pools are synthetic
but shaped like the live pipeline's (20 candidates, ~250-token chunks, 3000-token
budget, 384-dim embeddings in a narrow cone, near-duplicate clusters).

Usage: python experiments.py <server_dir> <out_json> <which> [instances]
  which = exact | anytime | scaling | rag | ablation | all
"""

import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import qubo  # noqa: E402
from qubo import QuboWeights, build_qubo, pairwise_cosine  # noqa: E402

OUT = sys.argv[2]
WHICH = sys.argv[3]
N_INST = int(sys.argv[4]) if len(sys.argv) > 4 else 60

RED_T = 0.85          # benchmark_qubo.REDUNDANCY_THRESHOLD
COV_Q = 0.6           # benchmark_qubo.COVERAGE_SCORE_QUANTILE
BUDGET = 3000         # benchmark_qubo.TOKEN_BUDGET
POOL = 20             # benchmark_qubo.CANDIDATE_POOL


# ---------------------------------------------------------------------------
# Exact ground state, vectorised (the repo's solve_exact loops in Python)
# ---------------------------------------------------------------------------

def exact_min(Q):
    N = Q.shape[0]
    best_e, best_x = math.inf, None
    block = 1 << min(N, 16)
    bits = np.arange(N)
    for start in range(0, 1 << N, block):
        masks = np.arange(start, min(start + block, 1 << N), dtype=np.int64)
        X = ((masks[:, None] >> bits) & 1).astype(np.float64)
        E = np.einsum("ij,jk,ik->i", X, Q, X)
        k = int(np.argmin(E))
        if E[k] < best_e:
            best_e, best_x = float(E[k]), X[k].copy()
    return best_e, best_x


def random_instance(rng, n, budget, dim=12):
    emb = rng.normal(size=(n, dim)).tolist()
    scores = rng.uniform(0.2, 1.0, size=n).tolist()
    tokens = rng.integers(80, 400, size=n).tolist()
    return scores, tokens, emb


# ---------------------------------------------------------------------------
# Synthetic RAG pool: topics with near-duplicate copies, narrow embedding cone
# ---------------------------------------------------------------------------

def rag_pool(rng, n=POOL, dim=384, common_w=1.10):
    n_topics = int(rng.integers(6, 11))
    # Topic relevance: a few strongly relevant topics, a long tail of weak ones.
    topic_rel = np.sort(rng.beta(2.0, 2.5, size=n_topics))[::-1]
    # Assign candidates to topics; relevant topics get more copies, which is
    # exactly what happens when a fact is restated across a document set.
    weights = topic_rel + 0.15
    weights = weights / weights.sum()
    topic_of = rng.choice(n_topics, size=n, p=weights)
    common = rng.normal(size=dim)
    common /= np.linalg.norm(common)
    topic_vec = rng.normal(size=(n_topics, dim))
    topic_vec /= np.linalg.norm(topic_vec, axis=1, keepdims=True)
    E = np.zeros((n, dim))
    for i in range(n):
        noise = rng.normal(size=dim)
        noise /= np.linalg.norm(noise)
        v = common_w * common + 0.95 * topic_vec[topic_of[i]] + 0.22 * noise
        E[i] = v / np.linalg.norm(v)
    scores = np.clip(topic_rel[topic_of] + rng.normal(0, 0.05, size=n), 0.0, 1.0)
    tokens = rng.integers(150, 261, size=n)
    return {
        "scores": scores.tolist(),
        "tokens": [int(t) for t in tokens],
        "emb": E.tolist(),
        "topic_of": topic_of.tolist(),
        "topic_rel": topic_rel.tolist(),
        "red": pairwise_cosine(E.tolist()),
    }


# ---------- selectors (faithful re-implementations of the app's) ----------

def sel_topk(p, budget):
    order = sorted(range(len(p["scores"])), key=lambda i: p["scores"][i], reverse=True)
    out, used = [], 0
    for i in order:
        if used + p["tokens"][i] > budget:
            continue
        out.append(i)
        used += p["tokens"][i]
    return out


def sel_mmr(p, budget, lam=0.5):
    n = len(p["scores"])
    red = p["red"]
    rem, out, used = list(range(n)), [], 0
    while rem and used < budget:
        best, bv = None, -math.inf
        for i in rem:
            if used + p["tokens"][i] > budget:
                continue
            ms = max((red[i, j] for j in out), default=0.0)
            v = lam * p["scores"][i] - (1 - lam) * ms
            if v > bv:
                best, bv = i, v
        if best is None:
            break
        out.append(best)
        used += p["tokens"][best]
        rem.remove(best)
    return out


def sel_greedy(p, budget, th_hi=0.90, pen_hi=0.90, th_med=0.70, pen_med=0.30, min_rf=0.05):
    s, red, n = p["scores"], p["red"], len(p["scores"])
    avg = sum(s) / n
    eff_min = max(min_rf, avg * 0.5)
    rem, out, used = list(range(n)), [], 0
    while rem:
        best, bv = None, -math.inf
        for i in rem:
            if s[i] < eff_min or used + p["tokens"][i] > budget:
                continue
            v = s[i] * (1.0 - (p["tokens"][i] / budget) * 0.1)
            for j in out:
                if red[i, j] > th_hi:
                    v -= red[i, j] * pen_hi
                elif red[i, j] > th_med:
                    v -= red[i, j] * pen_med
            if v > bv:
                best, bv = i, v
        if best is None or bv < eff_min * 0.5:
            break
        out.append(best)
        rem.remove(best)
        used += p["tokens"][best]
        if len(out) >= 3:
            avg_sel = sum(s[i] for i in out) / len(out)
            rb = max((s[i] for i in rem if s[i] >= eff_min), default=0)
            if rb < avg_sel * 0.8:
                break
    return out


def sel_qubo(p, budget, w=None):
    r = qubo.select_chunks(p["scores"], p["tokens"], p["emb"], budget, w or QuboWeights(),
                           solver="annealing", redundancy_matrix=p["red"])
    return r.selected, r


def metrics(p, sel, budget):
    s, red = p["scores"], p["red"]
    thr = float(np.quantile(s, COV_Q))
    base = sel_topk(p, budget)
    keep = [i for i in base if s[i] >= thr]
    clusters = []
    for i in sorted(keep):
        for c in clusters:
            if any(red[i, j] > RED_T for j in c):
                c.add(i)
                break
        else:
            clusters.append({i})
    chosen = set(sel)
    rp = sum(1 for a in range(len(sel)) for b in range(a + 1, len(sel)) if red[sel[a], sel[b]] > RED_T)
    topics_all = set(p["topic_of"])
    mass_all = sum(p["topic_rel"][t] for t in topics_all)
    topics_sel = {p["topic_of"][i] for i in sel}
    mass_sel = sum(p["topic_rel"][t] for t in topics_sel)
    return {
        "chunks": len(sel),
        "tokens": int(sum(p["tokens"][i] for i in sel)),
        "avg_score": float(np.mean([s[i] for i in sel])) if sel else 0.0,
        "redundant_pairs": rp,
        "info_coverage": (sum(1 for c in clusters if c & chosen) / len(clusters)) if clusters else 1.0,
        "unique_mass": mass_sel / mass_all if mass_all else 0.0,
        "dup_chunks": len(sel) - len(topics_sel),
    }


def agg(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


# ---------------------------------------------------------------------------

results = {}

# Warm-up: the first neal call pays one-off import/JIT costs that would
# otherwise be charged to whichever measurement happens to run first.
_w = rag_pool(np.random.default_rng(0), n=10)
sel_qubo(_w, BUDGET)

if WHICH in ("exact", "all"):
    out = []
    for n in (4, 6, 8, 10, 12, 14):
        rng = np.random.default_rng(100 + n)
        gaps, match, t_sa, t_ex, nvars = [], 0, [], [], 0
        for _ in range(20):
            sc, tk, em = random_instance(rng, n, 1000)
            Q, nc, ns = build_qubo(sc, tk, pairwise_cosine(em), 1000, QuboWeights(k_target=max(2, n // 3)))
            nvars = Q.shape[0]
            t0 = time.perf_counter(); e_ex, _ = exact_min(Q); t_ex.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); an = qubo.solve_annealing(Q, nc, tk, 1000); t_sa.append(time.perf_counter() - t0)
            g = an.energy - e_ex
            gaps.append(g)
            match += abs(g) < 1e-6
        out.append({"n": n, "vars": nvars, "states": 1 << nvars, "match": match, "trials": 20,
                    "max_gap": float(max(gaps)), "t_exact_ms": 1000 * float(np.mean(t_ex)),
                    "t_sa_ms": 1000 * float(np.mean(t_sa))})
        print("exact", out[-1], flush=True)
    results["exact"] = out

if WHICH in ("anytime", "all"):
    rng = np.random.default_rng(7)
    inst = []
    for _ in range(25):
        sc, tk, em = random_instance(rng, 12, 1000)
        Q, nc, ns = build_qubo(sc, tk, pairwise_cosine(em), 1000, QuboWeights(k_target=4))
        inst.append((Q, nc, tk, exact_min(Q)[0]))
    sweeps_rows = []
    for sw in (2, 5, 10, 20, 50, 100, 300, 1200):
        ok, ts, gaps = 0, [], []
        for Q, nc, tk, e0 in inst:
            t0 = time.perf_counter(); a = qubo.solve_annealing(Q, nc, tk, 1000, num_reads=120, num_sweeps=sw); ts.append(time.perf_counter() - t0)
            ok += abs(a.energy - e0) < 1e-6
            gaps.append(a.energy - e0)
        sweeps_rows.append({"sweeps": sw, "success": ok / len(inst), "mean_gap": float(np.mean(gaps)), "t_ms": 1000 * float(np.mean(ts))})
        print("sweeps", sweeps_rows[-1], flush=True)
    reads_rows = []
    for rd in (1, 2, 5, 10, 30, 120):
        ok, ts = 0, []
        for Q, nc, tk, e0 in inst:
            t0 = time.perf_counter(); a = qubo.solve_annealing(Q, nc, tk, 1000, num_reads=rd, num_sweeps=1200); ts.append(time.perf_counter() - t0)
            ok += abs(a.energy - e0) < 1e-6
        reads_rows.append({"reads": rd, "success": ok / len(inst), "t_ms": 1000 * float(np.mean(ts))})
        print("reads", reads_rows[-1], flush=True)
    results["anytime"] = {"sweeps": sweeps_rows, "reads": reads_rows, "instances": len(inst), "vars": int(inst[0][0].shape[0])}

if WHICH in ("scaling", "all"):
    rows = []
    for n in (10, 20, 30, 40, 60, 80):
        rng = np.random.default_rng(300 + n)
        ts, ch, nv = [], [], 0
        for _ in range(5):
            p = rag_pool(rng, n=n)
            t0 = time.perf_counter(); sel, r = sel_qubo(p, BUDGET); ts.append(time.perf_counter() - t0)
            ch.append(len(sel)); nv = r.num_variables
        rows.append({"n": n, "vars": nv, "t_ms": 1000 * float(np.median(ts)), "t_min_ms": 1000 * float(np.min(ts)),
                     "chunks": float(np.mean(ch))})
        print("scaling", rows[-1], flush=True)
    results["scaling"] = rows

CONE = 1.60 if WHICH in ("rag_narrow", "ablation") else 1.10
RKEY = "rag_narrow" if WHICH == "rag_narrow" else "rag"

if WHICH in ("rag", "rag_narrow", "all"):
    per = {m: [] for m in ("topk", "mmr", "greedy", "qubo")}
    times = {m: [] for m in per}
    floors, cone_min = [], []
    for k in range(N_INST):
        p = rag_pool(np.random.default_rng(1000 + k), common_w=CONE)
        off = p["red"][np.triu_indices(POOL, 1)]
        cone_min.append(float(off.min()))
        for m, fn in (("topk", sel_topk), ("mmr", sel_mmr), ("greedy", sel_greedy)):
            t0 = time.perf_counter(); sel = fn(p, BUDGET); times[m].append(time.perf_counter() - t0)
            per[m].append(metrics(p, sel, BUDGET))
        t0 = time.perf_counter(); sel, r = sel_qubo(p, BUDGET); times["qubo"].append(time.perf_counter() - t0)
        per["qubo"].append(metrics(p, sel, BUDGET))
        floors.append(r.diagnostics["redundancy_floor_used"])
        if k % 10 == 0:
            print("rag", k, flush=True)
    results[RKEY] = {
        "cone_common_weight": CONE,
        "mean_pair_sim": float(np.mean([pairwise_cosine(rag_pool(np.random.default_rng(1000 + k), common_w=CONE)["emb"])[np.triu_indices(POOL, 1)].mean() for k in range(10)])),
        "instances": N_INST,
        "summary": {m: agg(v) for m, v in per.items()},
        "time_ms": {m: 1000 * float(np.mean(t)) for m, t in times.items()},
        "floor_mean": float(np.mean(floors)),
        "cone_min_pair_sim": float(np.mean(cone_min)),
        "per_instance": {m: [[r["tokens"], r["info_coverage"], r["unique_mass"]] for r in v] for m, v in per.items()},
    }
    print(json.dumps(results[RKEY]["summary"], indent=1), flush=True)

if WHICH in ("ablation", "all"):
    pools = [rag_pool(np.random.default_rng(5000 + k), common_w=CONE) for k in range(N_INST)]

    def run(w, budget=BUDGET):
        rows, rep = [], 0
        for p in pools:
            sel, r = sel_qubo(p, budget, w)
            rows.append(metrics(p, sel, budget))
            rep += r.diagnostics.get("budget_repairs", 0) > 0
        a = agg(rows)
        a["repaired_frac"] = rep / len(pools)
        return a

    abl = {}
    abl["kappa"] = []
    for beta in (0.45, 6.0):
        for kap in (0.0, 0.1, 0.3, 0.6):
            a = run(QuboWeights(beta=beta, kappa=kap))
            a.update(beta=beta, kappa=kap)
            abl["kappa"].append(a)
            print("kappa", beta, kap, a["chunks"], a["info_coverage"], flush=True)
    abl["floor"] = []
    for name, w in (("fixed 0.55", QuboWeights(redundancy_floor=0.55)),
                    ("fixed 0.85", QuboWeights(redundancy_floor=0.85)),
                    ("calibrated q=0.80", QuboWeights())):
        a = run(w); a["name"] = name; abl["floor"].append(a)
        print("floor", name, a["chunks"], a["info_coverage"], flush=True)
    abl["gamma"] = []
    for g in (0.0, 0.4, 0.8, 1.6, 3.2):
        a = run(QuboWeights(gamma=g)); a["gamma"] = g; abl["gamma"].append(a)
        print("gamma", g, a["redundant_pairs"], a["info_coverage"], flush=True)
    abl["k_target"] = []
    for kt in (3, 4, 5, 6, 8):
        a = run(QuboWeights(k_target=kt)); a["k_target"] = kt; abl["k_target"].append(a)
        print("k", kt, a["tokens"], a["info_coverage"], flush=True)
    abl["penalty"] = []
    for name, w in (("derived", QuboWeights(k_target=6)), ("weak P=0.5", QuboWeights(k_target=6, penalty=0.5))):
        a = run(w, budget=900); a["name"] = name; abl["penalty"].append(a)
        print("penalty", name, a["repaired_frac"], a["tokens"], flush=True)
    results["ablation"] = abl

try:
    prev = json.load(open(OUT))
except Exception:
    prev = {}
prev.update(results)
json.dump(prev, open(OUT, "w"), indent=1)
print("saved", list(results))
