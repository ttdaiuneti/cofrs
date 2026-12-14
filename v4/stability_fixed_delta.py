"""v4: cross-fold Jaccard stability of COFRS reducts at a FIXED delta = 0.20 (same folds, same search as the
main pipeline's COFRS(0.20) run), to separate the effect of the per-fold choice of delta from that of the data.
Writes ../results_v4/aux_new/stability_fixed_delta.json."""
import json, os
from itertools import combinations
import numpy as np
from sklearn.model_selection import StratifiedKFold
import run_reviewer_experiments as RE
from prototype_medical_compare import preprocess_minmax, compute_sigma_and_range, greedy_reduct_JFRS
out = {}
for name, loader in RE.LOADERS:
    X, y, at = loader(); X = preprocess_minmax(X, at)
    sets = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        s, r = compute_sigma_and_range(Xtr, at)
        red, _ = greedy_reduct_JFRS(Xtr, ytr, s, 0.20, at, mu_mode="gaussian", value_ranges=r, n_jobs=1)
        sets.append(set(int(i) for i in red))
    jac = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(sets, 2)]
    out[name] = {"jaccard": float(np.mean(jac)), "reducts": [sorted(x) for x in sets]}
    print(name, round(out[name]["jaccard"], 2), flush=True)
out["_mean"] = float(np.mean([out[d]["jaccard"] for d in out]))
print("mean", round(out["_mean"], 3))
json.dump(out, open(os.path.join("..", "results_v4", "aux_new", "stability_fixed_delta.json"), "w"), indent=1)
