"""
Public-benchmark check for the resubmission (reviewer 2 point 2; reviewer 1 points 1-2).

HotpotQA distractor dev set: every question comes with 10 Wikipedia paragraphs, of
which 2 are the gold supporting paragraphs and 8 are retrieved distractors. Each
question's 10 paragraphs are one candidate pool. Every selector sees the same pool,
the same relevance scores and the same token budget; we measure whether the gold
evidence survives selection. No LLM is involved, so nothing here is judged.

  relevance  s_i  = cosine(query, paragraph) under BAAI/bge-small-en-v1.5 (the
                    paper's deployed encoder; the RF and LLM reranker are not used)
  redundancy r_ij = cosine(paragraph_i, paragraph_j), same encoder
  tokens     l_i  = bge tokenizer count of "title. text"
  QUBO weights    = the paper's defaults, unchanged (nothing tuned on HotpotQA)

Metrics (all ground truth, no threshold):
  sp_recall      share of the 2 gold paragraphs selected
  both_gold      1 if both gold paragraphs are selected (multi-hop needs both)
  answer_in_ctx  answer string occurs in the selected text (non yes/no answers)

Usage:
  python experiments_hotpotqa.py embed <server_dir> <parquet> <cache.npz> [n_questions] [seed]
  python experiments_hotpotqa.py run   <server_dir> <cache.npz> <out.json>
"""

import json
import math
import re
import sys
import time

import numpy as np

MODE, SERVER = sys.argv[1], sys.argv[2]
sys.path.insert(0, SERVER)
import qubo  # noqa: E402
from qubo import QuboWeights, build_qubo, resolve_redundancy_floor  # noqa: E402

W = QuboWeights()
BUDGETS = (150, 250, 400, 600, 1000)
LAMBDAS = (0.3, 0.5, 0.7)


# ---------------------------------------------------------------------------
# stage 1: sample, embed, count tokens
# ---------------------------------------------------------------------------

def embed_stage(parquet, cache, n_q, seed):
    import pyarrow.parquet as pq
    from fastembed import TextEmbedding

    rows = pq.read_table(parquet).to_pylist()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(rows), size=min(n_q, len(rows)), replace=False))
    rows = [rows[i] for i in idx]

    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", threads=4)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(model.model.tokenizer.to_str())  # private copy for counting
    tok.no_truncation()
    tok.no_padding()

    meta, texts, queries = [], [], []
    for r in rows:
        titles = r["context"]["title"]
        paras = ["".join(s).strip() for s in r["context"]["sentences"]]
        gold = set(r["supporting_facts"]["title"])
        meta.append({"id": r["id"], "question": r["question"], "answer": r["answer"],
                     "type": r["type"], "level": r["level"], "titles": titles,
                     "gold": [i for i, t in enumerate(titles) if t in gold],
                     "paras": paras})
        texts.extend(f"{t}. {p}" for t, p in zip(titles, paras))
        queries.append(r["question"])

    t0 = time.perf_counter()
    P = np.zeros((len(texts), 384), dtype=np.float32)
    for k, v in enumerate(model.passage_embed(texts, batch_size=16)):
        P[k] = v
        if (k + 1) % 1000 == 0:
            print(f"  passages {k + 1}/{len(texts)}  {time.perf_counter() - t0:.0f}s", flush=True)
    Qe = np.array(list(model.query_embed(queries, batch_size=16)), dtype=np.float32)
    n_tok = np.array([len(tok.encode(t, add_special_tokens=False).ids) for t in texts], dtype=np.int32)
    print(f"embedded {len(texts)} paragraphs, {len(queries)} questions in {time.perf_counter() - t0:.0f}s", flush=True)

    sizes = np.array([len(m["titles"]) for m in meta], dtype=np.int32)
    np.savez_compressed(cache, P=P, Q=Qe, tokens=n_tok, sizes=sizes,
                        meta=np.array(json.dumps(meta)), seed=seed)


# ---------------------------------------------------------------------------
# stage 1b (stress test, reported separately): inject restatements
# ---------------------------------------------------------------------------

def inject_stage(parquet, cache_in, cache_out, n_copies, seed):
    """
    Labelled stress test, never a replacement for the unmodified benchmark.
    For every question, n_copies of its 10 paragraphs are chosen uniformly at
    random (seed + question index, so gold paragraphs are restated exactly as
    often as distractors) and a restatement is appended to the pool: the same
    sentences in rotated order (first sentence moved to the end), or an exact
    copy when the paragraph has a single sentence. This imitates a collection
    that repeats facts. Original embeddings are reused; only copies are embedded.
    """
    import pyarrow.parquet as pq
    from fastembed import TextEmbedding
    from tokenizers import Tokenizer

    z = np.load(cache_in)
    meta = json.loads(str(z["meta"]))
    P, Qe, TOK, sizes = z["P"], z["Q"], z["tokens"], z["sizes"]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    by_id = {r["id"]: r for r in pq.read_table(parquet).to_pylist()}

    new_texts, plan = [], []
    for qi, m in enumerate(meta):
        r = by_id[m["id"]]
        sents = [[s.strip() for s in ss] for ss in r["context"]["sentences"]]
        rng = np.random.default_rng(seed + qi)
        picks = sorted(rng.choice(len(m["titles"]), size=min(n_copies, len(m["titles"])),
                                  replace=False).tolist())
        for i in picks:
            ss = sents[i]
            body = " ".join(ss[1:] + ss[:1]) if len(ss) > 1 else " ".join(ss)
            new_texts.append(f"{m['titles'][i]}. {body}")
            plan.append((qi, i, body))

    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", threads=4)
    tok = Tokenizer.from_str(model.model.tokenizer.to_str())
    tok.no_truncation(); tok.no_padding()
    t0 = time.perf_counter()
    C = np.array(list(model.passage_embed(new_texts, batch_size=16)), dtype=np.float32)
    ctok = np.array([len(tok.encode(t, add_special_tokens=False).ids) for t in new_texts], dtype=np.int32)
    print(f"embedded {len(new_texts)} restatements in {time.perf_counter() - t0:.0f}s", flush=True)

    P2, T2, S2 = [], [], []
    k = 0
    for qi, m in enumerate(meta):
        P2.append(P[offs[qi]:offs[qi + 1]]); T2.append(TOK[offs[qi]:offs[qi + 1]])
        m["copy_of"] = [-1] * len(m["titles"])
        while k < len(plan) and plan[k][0] == qi:
            _, i, body = plan[k]
            m["titles"].append(m["titles"][i]); m["paras"].append(body); m["copy_of"].append(i)
            P2.append(C[k:k + 1]); T2.append(ctok[k:k + 1])
            k += 1
        S2.append(len(m["titles"]))
    np.savez_compressed(cache_out, P=np.concatenate(P2), Q=Qe, tokens=np.concatenate(T2),
                        sizes=np.array(S2, dtype=np.int32), meta=np.array(json.dumps(meta)),
                        seed=int(z["seed"]), inject_seed=seed, n_copies=n_copies)


# ---------------------------------------------------------------------------
# selectors (same definitions as experiments_baselines.py, any pool size)
# ---------------------------------------------------------------------------

def topk(p, budget):
    out, used = [], 0
    for i in np.argsort(-p["s_raw"], kind="stable"):
        if used + p["tok"][i] <= budget:
            out.append(int(i)); used += p["tok"][i]
    return out


def density(p, budget):
    out, used = [], 0
    for i in np.argsort(-(p["s_raw"] / p["tok"]), kind="stable"):
        if used + p["tok"][i] <= budget:
            out.append(int(i)); used += p["tok"][i]
    return out


def mmr(p, budget, lam):
    n, red = p["n"], p["red"]
    rem, out, used = list(range(n)), [], 0
    while rem:
        best, bv = None, -math.inf
        for i in rem:
            if used + p["tok"][i] > budget:
                continue
            ms = max((red[i, j] for j in out), default=0.0)
            v = lam * p["s_raw"][i] - (1 - lam) * ms
            if v > bv:
                best, bv = i, v
        if best is None:
            break
        out.append(best); used += p["tok"][best]; rem.remove(best)
    return out


def parts(p):
    s = p["s_raw"]
    s = (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else np.full_like(s, 0.5)
    floor = resolve_redundancy_floor(p["red"], W)
    span = max(1.0 - floor, 1e-6)
    n = p["n"]
    R = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    r = p["red"][iu]
    R[iu] = np.where(r > floor, W.gamma * (r - floor) / span, 0.0)
    return s, R


def qubo_anneal(p, budget):
    Q, nc, _ = build_qubo(p["s_raw"].tolist(), p["tok"].tolist(), p["red"], budget, W)
    t0 = time.perf_counter()
    raw = qubo.solve_annealing(Q, nc, p["tok"].tolist(), 10 ** 12, scores=p["s_raw"].tolist())
    dt = time.perf_counter() - t0
    x = np.zeros(Q.shape[0]); x[raw.selected] = 1.0
    sel, _, rep = qubo._decode(x, nc, p["tok"].tolist(), budget, p["s_raw"].tolist())
    return sorted(sel), rep, dt


def qubo_greedy(p, budget):
    s, R = parts(p)
    Rs = R + R.T
    out, used, cur = [], 0, 0.0
    while True:
        best, best_e = None, cur
        for i in range(p["n"]):
            if i in out or used + p["tok"][i] > budget:
                continue
            c = len(out)
            de = (-W.alpha * s[i] + W.beta * p["tok"][i] / budget + sum(Rs[i, j] for j in out)
                  + W.kappa * ((c + 1 - W.k_target) ** 2 - (c - W.k_target) ** 2))
            if cur + de < best_e - 1e-12:
                best, best_e = i, cur + de
        if best is None:
            return out
        out.append(best); used += p["tok"][best]; cur = best_e


def exact(p, budgets):
    """All 2^n subsets: QUBO objective and redundancy-penalised knapsack, hard budget."""
    s, R = parts(p)
    n = p["n"]
    masks = np.arange(1 << n, dtype=np.int64)
    X = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    rel, tok, card = X @ s, X @ p["tok"], X.sum(1)
    red = ((X @ R) * X).sum(1)
    base = -W.alpha * rel + red + W.kappa * (card - W.k_target) ** 2
    knap = rel - red
    out = {}
    for B in budgets:
        feas = tok <= B
        out[("qubo_exact", B)] = int(masks[np.argmin(np.where(feas, base + W.beta * tok / B, np.inf))])
        out[("knap_exact", B)] = int(masks[np.argmax(np.where(feas, knap, -np.inf))])
    return {k: [i for i in range(n) if (m >> i) & 1] for k, m in out.items()}


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def metrics(p, sel):
    # A gold paragraph counts as found if it or any restatement of it is selected.
    s = set(sel)
    groups = [{g} | {j for j, c in enumerate(p["copy_of"]) if c == g} for g in p["gold"]]
    hit = sum(1 for grp in groups if grp & s)
    out = {"passages": len(sel), "tokens": int(sum(p["tok"][i] for i in sel)),
           "sp_recall": hit / len(groups), "both_gold": float(hit == len(groups)),
           "red_pairs_90": sum(1 for a in range(len(sel)) for b in range(a + 1, len(sel))
                               if p["red"][sel[a], sel[b]] > 0.90),
           "restatement_pairs": sum(1 for j, c in enumerate(p["copy_of"]) if c >= 0 and j in s and c in s)}
    if p["ans_norm"] not in ("yes", "no", ""):
        ctx = " " + norm(" ".join(p["titles"][i] + " " + p["paras"][i] for i in sel)) + " "
        out["answer_in_ctx"] = float(f" {p['ans_norm']} " in ctx)
    return out


def mean_rows(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


# ---------------------------------------------------------------------------
# stage 2: selection
# ---------------------------------------------------------------------------

def run_stage(cache, out_path):
    z = np.load(cache, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    P, Qe, TOK, sizes = z["P"], z["Q"], z["tokens"], z["sizes"]
    offs = np.concatenate([[0], np.cumsum(sizes)])

    per, rep, t_anneal = {}, {B: [] for B in BUDGETS}, []

    def add(setting, method, p, sel):
        per.setdefault((setting, method), []).append((p["type"], metrics(p, sel)))

    t0 = time.perf_counter()
    for qi, m in enumerate(meta):
        E = P[offs[qi]:offs[qi + 1]].astype(np.float64)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        q = Qe[qi].astype(np.float64); q /= np.linalg.norm(q)
        red = np.clip(E @ E.T, 0, 1); np.fill_diagonal(red, 0.0)
        p = {"n": len(m["titles"]), "s_raw": np.clip(E @ q, 0, 1), "red": red,
             "tok": TOK[offs[qi]:offs[qi + 1]].astype(np.int64), "gold": m["gold"],
             "titles": m["titles"], "paras": m["paras"], "type": m["type"],
             "ans_norm": norm(m["answer"]), "copy_of": m.get("copy_of", [-1] * len(m["titles"]))}

        anneal = {}
        for B in BUDGETS:
            anneal[B] = qubo_anneal(p, B)
            t_anneal.append(anneal[B][2])
        q_sel = anneal[max(BUDGETS)][0]
        B_m = int(sum(p["tok"][i] for i in q_sel))
        ex = exact(p, list(BUDGETS) + [B_m])

        # matched budget: everyone gets the tokens QUBO used with the loosest budget
        add("matched_budget", "qubo_anneal", p, q_sel)
        add("matched_budget", "topk", p, topk(p, B_m))
        add("matched_budget", "density", p, density(p, B_m))
        for lam in LAMBDAS:
            add("matched_budget", f"mmr_l{lam}", p, mmr(p, B_m, lam))
        add("matched_budget", "knap_exact", p, ex[("knap_exact", B_m)])
        add("matched_budget", "qubo_exact_hard", p, ex[("qubo_exact", B_m)])

        for B in BUDGETS:
            tag = f"B={B}"
            sel, nrep, _ = anneal[B]
            add(tag, "qubo_anneal", p, sel)
            add(tag, "qubo_exact_hard", p, ex[("qubo_exact", B)])
            add(tag, "qubo_greedy", p, qubo_greedy(p, B))
            add(tag, "knap_exact", p, ex[("knap_exact", B)])
            add(tag, "topk", p, topk(p, B))
            add(tag, "density", p, density(p, B))
            for lam in LAMBDAS:
                add(tag, f"mmr_l{lam}", p, mmr(p, B, lam))
            rep[B].append(nrep)

        if (qi + 1) % 100 == 0:
            print(f"{qi + 1}/{len(meta)}  {time.perf_counter() - t0:.0f}s", flush=True)

    summary = {}
    for (setting, method), rows in per.items():
        d = summary.setdefault(setting, {}).setdefault(method, {})
        d["all"] = mean_rows([r for _, r in rows])
        for ty in ("bridge", "comparison"):
            sub = [r for t, r in rows if t == ty]
            if sub:
                d[ty] = mean_rows(sub)
    para_tok = TOK.astype(float)
    out = {
        "questions": len(meta), "seed": int(z["seed"]),
        "types": {t: sum(1 for m in meta if m["type"] == t) for t in ("bridge", "comparison")},
        "paragraph_tokens": {"mean": float(para_tok.mean()), "median": float(np.median(para_tok)),
                             "p90": float(np.quantile(para_tok, 0.9))},
        "pool_tokens_mean": float(np.mean([TOK[offs[i]:offs[i + 1]].sum() for i in range(len(meta))])),
        "weights": W.as_dict(), "budgets": BUDGETS,
        "summary": summary,
        "repair": {str(B): {"fired": int(sum(1 for r in v if r > 0)), "n": len(v),
                            "dropped_mean_when_fired": float(np.mean([r for r in v if r > 0])) if any(v) else 0.0}
                   for B, v in rep.items()},
        "anneal_ms_mean": 1000 * float(np.mean(t_anneal)),
    }
    json.dump(out, open(out_path, "w"), indent=1)
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    if MODE == "embed":
        embed_stage(sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 1000,
                    int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    elif MODE == "inject":
        # inject <server> <parquet> <cache_in> <cache_out> <n_copies> <seed>
        inject_stage(sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]))
    else:
        # run <server> <cache> <out> [fixed_floor]
        if len(sys.argv) > 5:
            W = QuboWeights(redundancy_floor=float(sys.argv[5]))
        run_stage(sys.argv[3], sys.argv[4])
