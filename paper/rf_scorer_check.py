"""
Relevance-scorer check for the resubmission (R1.8, R2.5).

Re-evaluates the Random Forest on the project's own saved training data with
splits that keep every question (and, separately, every source document) on one
side, and compares it with single-feature baselines (cosine similarity alone,
keyword overlap alone). The paper's 72.7% came from a row-level random split.

Usage: python rf_scorer_check.py <rf_training_data.csv | training_data.pkl> <out_json>
"""
import csv
import json
import pickle
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

if sys.argv[1].endswith(".csv"):
    with open(sys.argv[1], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fixed = {"query", "chunk_id", "label"}
    data = [{"query": r["query"], "chunk_id": r["chunk_id"], "label": int(r["label"]),
             "features": {k: float(v) for k, v in r.items() if k not in fixed}} for r in rows]
else:
    data = pickle.load(open(sys.argv[1], "rb"))
names = list(data[0]["features"].keys())
X = np.array([[d["features"][f] for f in names] for d in data])
y = np.array([d["label"] for d in data])
q = np.array([d["query"] for d in data])
doc = np.array([d["chunk_id"].rsplit("_", 1)[0] for d in data])
qid = np.unique(q, return_inverse=True)[1]
did = np.unique(doc, return_inverse=True)[1]

out = {
    "rows": len(y), "questions": int(qid.max() + 1), "documents": int(did.max() + 1),
    "positive_rate": float(y.mean()), "features": names,
    "rows_per_question": dict(Counter(Counter(qid.tolist()).values())),
}


def rf():
    return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42, n_jobs=1)


def single(col):
    j = names.index(col)
    return lambda Xtr, ytr, Xte: LogisticRegression().fit(Xtr[:, [j]], ytr).predict_proba(Xte[:, [j]])[:, 1]


models = {
    "random_forest": lambda Xtr, ytr, Xte: rf().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
    "cosine_only": single("similarity"),
    "keyword_only": single("keyword_overlap"),
    "majority_class": lambda Xtr, ytr, Xte: np.full(len(Xte), ytr.mean()),
}


def evaluate(split_name, splits):
    res = {}
    for m, fn in models.items():
        acc, auc = [], []
        for tr, te in splits:
            p = fn(X[tr], y[tr], X[te])
            acc.append(accuracy_score(y[te], (p >= 0.5).astype(int)) if m != "majority_class"
                       else accuracy_score(y[te], np.full(len(te), int(y[tr].mean() >= 0.5))))
            auc.append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 and m != "majority_class" else 0.5)
        res[m] = {"acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc)),
                  "auc_mean": float(np.mean(auc)), "auc_sd": float(np.std(auc)), "folds": len(splits)}
    out[split_name] = res


# 1. The paper's protocol: one random 80/20 row split, seed 42.
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
evaluate("paper_random_row_split", [(tr, te)])
# 2. Five-fold row-level CV (same leakage, more stable estimate).
evaluate("row_5fold", list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)))
# 3. Grouped by question: no question in both train and test.
evaluate("question_grouped_5fold", list(GroupKFold(5).split(X, y, qid)))
# 4. Grouped by source document.
k = min(5, int(did.max() + 1))
evaluate("document_grouped_5fold", list(GroupKFold(k).split(X, y, did)))

imp = rf().fit(X, y).feature_importances_
out["rf_importance"] = dict(sorted(zip(names, imp.tolist()), key=lambda kv: -kv[1]))
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "features"}, indent=1))
