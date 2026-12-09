"""Why does the redundancy term hurt on HotpotQA? Compare the gold pair's similarity
with the calibrated floor (80th percentile of each pool's pairwise similarities).
Usage: python hotpotqa_floor_diag.py <cache.npz>"""
import json
import sys

import numpy as np

z = np.load(sys.argv[1])
meta = json.loads(str(z["meta"]))
P, sizes = z["P"], z["sizes"]
offs = np.concatenate([[0], np.cumsum(sizes)])
gold_sim, floors, above, max_other, near_dup = [], [], 0, [], 0
for qi, m in enumerate(meta):
    E = P[offs[qi]:offs[qi + 1]].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    R = np.clip(E @ E.T, 0, 1)
    iu = np.triu_indices(len(E), 1)
    off = R[iu]
    fl = float(np.quantile(off[off > 0], 0.80))
    floors.append(fl)
    near_dup += int((off > 0.95).any())
    if len(m["gold"]) == 2:
        a, b = m["gold"]
        gold_sim.append(R[a, b])
        above += R[a, b] > fl
print(f"questions {len(meta)}; pools with any pair > 0.95: {near_dup}")
print(f"calibrated floor: mean {np.mean(floors):.3f}")
print(f"gold-pair similarity: mean {np.mean(gold_sim):.3f}, median {np.median(gold_sim):.3f}")
print(f"gold pair above the calibrated floor (so penalised): {above}/{len(gold_sim)} = {above / len(gold_sim):.1%}")
print(f"gold pair above fixed 0.85: {sum(s > 0.85 for s in gold_sim)}; above 0.90: {sum(s > 0.90 for s in gold_sim)}")
