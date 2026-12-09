"""Print the fair-baseline results as plain tables. Usage: python summarise_baselines.py results/baselines.json"""
import json
import sys

d = json.load(open(sys.argv[1]))
COLS = [("chunks", "{:5.2f}"), ("tokens", "{:6.0f}"), ("unique_mass", "{:6.3f}"), ("hv_topic_recall", "{:6.3f}"),
        ("dup_chunks", "{:5.2f}"), ("red_pairs_80", "{:5.2f}"), ("red_pairs_85", "{:5.2f}"), ("red_pairs_90", "{:5.2f}"),
        ("ic_80", "{:5.3f}"), ("ic_85", "{:5.3f}"), ("ic_90", "{:5.3f}")]
HDR = "chunks tokens  umass  hvrec   dup  rp80  rp85  rp90  ic80  ic85  ic90"


def table(fam, setting):
    rows = d[fam]["summary"][setting]
    print(f"\n[{fam}] {setting}")
    print(f"  {'method':16s} {HDR}")
    for m, v in sorted(rows.items(), key=lambda kv: -kv[1]["unique_mass"]):
        print(f"  {m:16s} " + " ".join(f.format(v[c]) for c, f in COLS))


for fam in ("wide", "narrow"):
    if fam not in d:
        continue
    for st in ("matched_count", "matched_budget", "B=900", "B=1200", "B=3000", "k=5"):
        table(fam, st)
    print(f"\n[{fam}] repair after annealing, by budget (k_target=5)")
    print("  budget  fired/N  dropped|fired  over-tokens  jaccard|fired  =exact  E-gap   umass raw/final/exact")
    for B, r in d[fam]["repair"].items():
        print(f"  {B:>6s}  {r['n_triggered']:3d}/{d[fam]['instances']}   {r['dropped_when_triggered']:6.2f}"
              f"        {r['raw_over_tokens']:7.1f}     {r['jaccard_when_triggered']:6.3f}"
              f"     {r['final_equals_exact_hard']:5.2f}  {r['energy_gap_vs_exact_hard']:6.3f}"
              f"   {r['unique_mass_raw']:.3f}/{r['unique_mass_final']:.3f}/{r['unique_mass_exact_hard']:.3f}")
    print(f"  time per call (ms): {d[fam]['time_ms']}")
    print("\n  unique mass vs budget (frontier)")
    ms = ["qubo_anneal", "qubo_exact_hard", "qubo_greedy", "knap_exact", "mmr", "density", "topk"]
    print("  B      " + " ".join(f"{m[:12]:>12s}" for m in ms))
    for B in d["config"]["budgets"]:
        s = d[fam]["summary"][f"B={B}"]
        print(f"  {B:5d}  " + " ".join(f"{s[m]['unique_mass']:6.3f}/{s[m]['tokens']:4.0f}" for m in ms))
