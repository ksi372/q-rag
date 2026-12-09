"""
Fair-baseline experiments for the IEEE Access resubmission (reviewer 1 points 1-4,
reviewer 2 points 3-4).

Same pools as experiments.py (seeds 1000+k, cone weight 1.10 "wide" and 1.60
"narrow", 20 candidates) and the same unchanged server/qubo.py. Adds:

  * matched-COUNT baselines: top-k, MMR and an exact redundancy-aware selector
    restricted to exactly as many passages as the QUBO selector kept;
  * matched-BUDGET baselines: every method given the tokens the QUBO selector
    actually used on that pool, plus a sweep of fixed budgets;
  * budget-aware baselines: greedy by relevance per token (knapsack greedy) and an
    EXACT knapsack with the same redundancy penalty (max relevance - redundancy
    s.t. tokens <= B), solved by enumerating all 2^20 subsets;
  * the QUBO objective solved exactly under a HARD budget, and greedily under the
    same hard budget, to separate the formulation from the solver;
  * repair statistics: how often the post-anneal repair fires, how much it removes,
    and how far the repaired set is from the exact hard-budget optimum;
  * metrics that do not depend on the 0.85 threshold: ground-truth topic coverage,
    plus redundancy / information coverage at 0.80 and 0.90.

Usage: python experiments_baselines.py <server_dir> <out_json> [instances]
"""

import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import qubo  # noqa: E402
from qubo import QuboWeights, build_qubo, resolve_redundancy_floor  # noqa: E402
from experiments_pool import rag_pool  # noqa: E402  (identical to experiments.rag_pool)

OUT = sys.argv[2]
N_INST = int(sys.argv[3]) if len(sys.argv) > 3 else 60
# Optional 4th argument: a fixed redundancy floor instead of the calibrated one.
FIXED_FLOOR = float(sys.argv[4]) if len(sys.argv) > 4 else None

POOL = 20
FULL_BUDGET = 3000
COV_Q = 0.6
THRESHOLDS = (0.80, 0.85, 0.90)
BUDGETS = (600, 900, 1200, 1500, 2000, 3000)
K_LIST = (3, 4, 5, 6, 8)
FAMILIES = (("wide", 1.10), ("narrow", 1.60))
W = QuboWeights(redundancy_floor=FIXED_FLOOR)


# ---------------------------------------------------------------------------
# selectors
# ---------------------------------------------------------------------------

def topk(p, budget, k=None):
    order = sorted(range(POOL), key=lambda i: p["scores"][i], reverse=True)
    out, used = [], 0
    for i in order:
        if k is not None and len(out) >= k:
            break
        if used + p["tokens"][i] > budget:
            continue
        out.append(i)
        used += p["tokens"][i]
    return out


def density(p, budget):
    """Classical knapsack greedy: relevance per token, skip what does not fit."""
    order = sorted(range(POOL), key=lambda i: p["scores"][i] / p["tokens"][i], reverse=True)
    out, used = [], 0
    for i in order:
        if used + p["tokens"][i] > budget:
            continue
        out.append(i)
        used += p["tokens"][i]
    return out


def mmr(p, budget, k=None, lam=0.5):
    red = p["red"]
    rem, out, used = list(range(POOL)), [], 0
    while rem and used < budget and (k is None or len(out) < k):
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


def objective_parts(p):
    """Normalised relevance and gamma-scaled redundancy exactly as build_qubo uses them."""
    s = np.asarray(p["scores"], dtype=np.float64)
    s = (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else np.full_like(s, 0.5)
    floor = resolve_redundancy_floor(p["red"], W)
    span = max(1.0 - floor, 1e-6)
    R = np.zeros((POOL, POOL))
    iu = np.triu_indices(POOL, 1)
    r = p["red"][iu]
    R[iu] = np.where(r > floor, W.gamma * (r - floor) / span, 0.0)
    return s, R, floor


def qubo_greedy(p, budget):
    """Greedy descent on the QUBO's own objective under a hard budget."""
    s, R, _ = objective_parts(p)
    Rs = R + R.T
    t = np.asarray(p["tokens"], dtype=np.float64)
    k = W.k_target
    out, used = [], 0
    cur = 0.0
    while True:
        best, best_e = None, cur
        for i in range(POOL):
            if i in out or used + t[i] > budget:
                continue
            c = len(out)
            de = (-W.alpha * s[i] + W.beta * t[i] / budget + sum(Rs[i, j] for j in out)
                  + W.kappa * ((c + 1 - k) ** 2 - (c - k) ** 2))
            if cur + de < best_e - 1e-12:
                best, best_e = i, cur + de
        if best is None:
            return out
        out.append(best)
        used += t[best]
        cur = best_e


def qubo_anneal(p, budget):
    """The paper's selector, returning the raw sample and the repaired selection."""
    Q, nc, ns = build_qubo(p["scores"], p["tokens"], p["red"], budget, W)
    t0 = time.perf_counter()
    raw = qubo.solve_annealing(Q, nc, p["tokens"], 10 ** 12, scores=p["scores"])
    dt = time.perf_counter() - t0
    x = np.zeros(Q.shape[0])
    x[raw.selected] = 1.0
    sel, tok, repaired = qubo._decode(x, nc, p["tokens"], budget, p["scores"])
    return sorted(raw.selected), sorted(sel), repaired, dt


# ---------------------------------------------------------------------------
# exact enumeration of all 2^20 subsets
# ---------------------------------------------------------------------------

BITS = np.arange(POOL)
BLOCK = 1 << 16


def exact_all(p, budgets, counts):
    """
    One pass over every subset. Returns, per budget, the exact hard-budget optimum
    of the QUBO objective and of the redundancy-penalised knapsack, and per count
    the exact knapsack restricted to exactly that many passages (budget 3000).
    """
    s, R, _ = objective_parts(p)
    t = np.asarray(p["tokens"], dtype=np.float64)
    k = W.k_target
    best = {}
    for start in range(0, 1 << POOL, BLOCK):
        masks = np.arange(start, start + BLOCK, dtype=np.int64)
        X = ((masks[:, None] >> BITS) & 1).astype(np.float64)
        rel = X @ s
        tok = X @ t
        card = X.sum(1)
        red = ((X @ R) * X).sum(1)
        base = -W.alpha * rel + red + W.kappa * (card - k) ** 2
        knap = rel - red
        for B in budgets:
            feas = tok <= B
            e = np.where(feas, base + W.beta * tok / B, np.inf)
            j = int(np.argmin(e))
            key = ("qubo_exact", B)
            if e[j] < best.get(key, (np.inf, 0))[0]:
                best[key] = (float(e[j]), int(masks[j]))
            v = np.where(feas, knap, -np.inf)
            j = int(np.argmax(v))
            key = ("knap_exact", B)
            if -v[j] < best.get(key, (np.inf, 0))[0]:
                best[key] = (float(-v[j]), int(masks[j]))
        for kk in counts:
            v = np.where((card == kk) & (tok <= FULL_BUDGET), knap, -np.inf)
            j = int(np.argmax(v))
            key = ("knap_exact_k", kk)
            if -v[j] < best.get(key, (np.inf, 0))[0]:
                best[key] = (float(-v[j]), int(masks[j]))
    return {key: [i for i in range(POOL) if (m >> i) & 1] for key, (_, m) in best.items()}


def qubo_energy_hard(p, sel, budget):
    s, R, _ = objective_parts(p)
    x = np.zeros(POOL)
    x[sel] = 1.0
    tok = sum(p["tokens"][i] for i in sel)
    return float(-W.alpha * s @ x + W.beta * tok / budget + x @ R @ x + W.kappa * (x.sum() - W.k_target) ** 2)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def clusters_of(p, thr):
    s, red = p["scores"], p["red"]
    q = float(np.quantile(s, COV_Q))
    keep = [i for i in topk(p, FULL_BUDGET) if s[i] >= q]
    cl = []
    for i in sorted(keep):
        for c in cl:
            if any(red[i, j] > thr for j in c):
                c.add(i)
                break
        else:
            cl.append({i})
    return cl


def metrics(p, sel, cl_cache):
    s, red = p["scores"], p["red"]
    chosen = set(sel)
    out = {
        "chunks": len(sel),
        "tokens": int(sum(p["tokens"][i] for i in sel)),
        "avg_score": float(np.mean([s[i] for i in sel])) if sel else 0.0,
    }
    for thr in THRESHOLDS:
        tag = f"{int(round(thr * 100))}"
        out[f"red_pairs_{tag}"] = sum(1 for a in range(len(sel)) for b in range(a + 1, len(sel))
                                      if red[sel[a], sel[b]] > thr)
        cl = cl_cache[thr]
        out[f"ic_{tag}"] = (sum(1 for c in cl if c & chosen) / len(cl)) if cl else 1.0
    # Ground truth, no similarity threshold involved.
    topics_all = set(p["topic_of"])
    mass_all = sum(p["topic_rel"][t] for t in topics_all)
    topics_sel = {p["topic_of"][i] for i in sel}
    out["unique_mass"] = sum(p["topic_rel"][t] for t in topics_sel) / mass_all if mass_all else 0.0
    out["dup_chunks"] = len(sel) - len(topics_sel)
    q = float(np.quantile(s, COV_Q))
    hv = {t for t in topics_all if p["topic_rel"][t] >= q}
    out["hv_topic_recall"] = (len(hv & topics_sel) / len(hv)) if hv else 1.0
    out["mass_per_1k_tokens"] = out["unique_mass"] / max(out["tokens"], 1) * 1000
    return out


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# ---------------------------------------------------------------------------

def run_family(name, cone):
    per = {}            # (setting, method) -> list of metric rows
    times = {}
    repair = {B: [] for B in BUDGETS}

    def add(setting, method, row):
        per.setdefault((setting, method), []).append(row)

    t_fam = time.perf_counter()
    for inst in range(N_INST):
        p = rag_pool(np.random.default_rng(1000 + inst), common_w=cone)
        cl_cache = {thr: clusters_of(p, thr) for thr in THRESHOLDS}

        # QUBO at the full budget: the configuration the paper reports.
        anneal = {}
        for B in BUDGETS:
            anneal[B] = qubo_anneal(p, B)
            times.setdefault("qubo_anneal", []).append(anneal[B][3])
        q_sel = anneal[FULL_BUDGET][1]
        B_m = int(sum(p["tokens"][i] for i in q_sel))
        k_m = len(q_sel)

        t0 = time.perf_counter()
        ex = exact_all(p, list(BUDGETS) + [B_m], list(K_LIST) + [k_m])
        times.setdefault("exact_enum", []).append(time.perf_counter() - t0)

        # ---- matched count (k = what QUBO kept) ----
        add("matched_count", "qubo", metrics(p, q_sel, cl_cache))
        add("matched_count", "topk", metrics(p, topk(p, FULL_BUDGET, k_m), cl_cache))
        add("matched_count", "mmr", metrics(p, mmr(p, FULL_BUDGET, k_m), cl_cache))
        for lam in (0.3, 0.7):
            add("matched_count", f"mmr_l{lam}", metrics(p, mmr(p, FULL_BUDGET, k_m, lam=lam), cl_cache))
        add("matched_count", "knap_exact", metrics(p, ex[("knap_exact_k", k_m)], cl_cache))

        # ---- matched budget (B = tokens QUBO used) ----
        add("matched_budget", "qubo", metrics(p, q_sel, cl_cache))
        add("matched_budget", "topk", metrics(p, topk(p, B_m), cl_cache))
        add("matched_budget", "density", metrics(p, density(p, B_m), cl_cache))
        add("matched_budget", "mmr", metrics(p, mmr(p, B_m), cl_cache))
        for lam in (0.3, 0.7):
            add("matched_budget", f"mmr_l{lam}", metrics(p, mmr(p, B_m, lam=lam), cl_cache))
        add("matched_budget", "knap_exact", metrics(p, ex[("knap_exact", B_m)], cl_cache))

        # ---- fixed counts ----
        for kk in K_LIST:
            add(f"k={kk}", "topk", metrics(p, topk(p, FULL_BUDGET, kk), cl_cache))
            add(f"k={kk}", "mmr", metrics(p, mmr(p, FULL_BUDGET, kk), cl_cache))
            add(f"k={kk}", "knap_exact", metrics(p, ex[("knap_exact_k", kk)], cl_cache))

        # ---- fixed budgets ----
        for B in BUDGETS:
            raw, sel, nrep, _ = anneal[B]
            tag = f"B={B}"
            add(tag, "qubo_anneal", metrics(p, sel, cl_cache))
            add(tag, "qubo_exact_hard", metrics(p, ex[("qubo_exact", B)], cl_cache))
            add(tag, "qubo_greedy", metrics(p, qubo_greedy(p, B), cl_cache))
            add(tag, "topk", metrics(p, topk(p, B), cl_cache))
            add(tag, "density", metrics(p, density(p, B), cl_cache))
            add(tag, "mmr", metrics(p, mmr(p, B), cl_cache))
            add(tag, "knap_exact", metrics(p, ex[("knap_exact", B)], cl_cache))

            raw_tok = sum(p["tokens"][i] for i in raw)
            exact_sel = ex[("qubo_exact", B)]
            e_rep = qubo_energy_hard(p, sel, B)
            e_opt = qubo_energy_hard(p, exact_sel, B)
            union = set(raw) | set(sel)
            repair[B].append({
                "triggered": int(nrep > 0),
                "dropped": nrep,
                "raw_chunks": len(raw),
                "raw_over_tokens": max(0, raw_tok - B),
                "jaccard_raw_vs_final": (len(set(raw) & set(sel)) / len(union)) if union else 1.0,
                "final_equals_exact_hard": int(sorted(sel) == sorted(exact_sel)),
                "energy_gap_vs_exact_hard": e_rep - e_opt,
                "unique_mass_raw": metrics(p, raw, cl_cache)["unique_mass"],
                "unique_mass_final": metrics(p, sel, cl_cache)["unique_mass"],
                "unique_mass_exact_hard": metrics(p, exact_sel, cl_cache)["unique_mass"],
            })

        if inst % 5 == 0:
            el = time.perf_counter() - t_fam
            print(f"{name} {inst + 1}/{N_INST}  {el:.0f}s", flush=True)

    summary = {}
    for (setting, method), rows in per.items():
        summary.setdefault(setting, {})[method] = mean_rows(rows)
    rep_summary = {}
    for B, rows in repair.items():
        r = mean_rows(rows)
        trig = [x for x in rows if x["triggered"]]
        r["n_triggered"] = len(trig)
        r["dropped_when_triggered"] = float(np.mean([x["dropped"] for x in trig])) if trig else 0.0
        r["jaccard_when_triggered"] = float(np.mean([x["jaccard_raw_vs_final"] for x in trig])) if trig else 1.0
        rep_summary[str(B)] = r
    return {
        "cone_common_weight": cone,
        "instances": N_INST,
        "summary": summary,
        "repair": rep_summary,
        "time_ms": {m: 1000 * float(np.mean(v)) for m, v in times.items()},
        "per_instance": {f"{s}|{m}": [[r["tokens"], r["unique_mass"], r["chunks"]] for r in rows]
                         for (s, m), rows in per.items()},
    }


if __name__ == "__main__":
    # Warm-up so neal's one-off import cost is not charged to the first pool.
    _w = rag_pool(np.random.default_rng(0), n=10)
    qubo.select_chunks(_w["scores"], _w["tokens"], _w["emb"], FULL_BUDGET, W,
                       solver="annealing", redundancy_matrix=_w["red"])
    results = {"config": {"weights": W.as_dict(), "budgets": BUDGETS, "k_list": K_LIST,
                          "thresholds": THRESHOLDS, "cov_quantile": COV_Q, "pool": POOL}}
    for name, cone in FAMILIES:
        results[name] = run_family(name, cone)
        json.dump(results, open(OUT, "w"), indent=1)
        print("saved", name, flush=True)
