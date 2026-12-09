"""Print HotpotQA selection results. Usage: python summarise_hotpotqa.py results/hotpotqa_1000.json"""
import json
import sys

d = json.load(open(sys.argv[1]))
print(f"{d['questions']} questions {d['types']}; paragraph tokens {d['paragraph_tokens']}; "
      f"pool {d['pool_tokens_mean']:.0f} tokens; anneal {d['anneal_ms_mean']:.0f} ms")

ORDER = ["qubo_anneal", "qubo_exact_hard", "qubo_greedy", "knap_exact",
         "mmr_l0.3", "mmr_l0.5", "mmr_l0.7", "density", "topk"]


def table(setting, part="all"):
    rows = d["summary"][setting]
    print(f"\n[{setting}] ({part})")
    print(f"  {'method':16s} pass  tokens  sp_rec  both  ans_in  rp90")
    for m in ORDER:
        if m not in rows or part not in rows[m]:
            continue
        v = rows[m][part]
        print(f"  {m:16s} {v['passages']:4.2f} {v['tokens']:6.0f}  {v['sp_recall']:.3f}  {v['both_gold']:.3f}"
              f"  {v.get('answer_in_ctx', float('nan')):.3f}  {v['red_pairs_90']:.2f}")


table("matched_budget")
table("matched_budget", "bridge")
table("matched_budget", "comparison")
for B in d["budgets"]:
    table(f"B={B}")

print("\nboth-gold rate vs budget (all questions)")
print("  B     " + " ".join(f"{m[:11]:>11s}" for m in ORDER))
for B in d["budgets"]:
    s = d["summary"][f"B={B}"]
    print(f"  {B:5d} " + " ".join(f"{s[m]['all']['both_gold']:11.3f}" for m in ORDER))
print("\nrepair:", d["repair"])
