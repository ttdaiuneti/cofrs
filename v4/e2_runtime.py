"""v4: reduction time of COFRS-min (min aggregation, delta 0.20), greedy search only, as stored in
reviewer_e2_frfs_runtime.json (same definition as rerun_hc/run_hc.py step_perfold: runtime_greedy_only, std ddof=1)."""
import json, time
import numpy as np
from sklearn.model_selection import StratifiedKFold
import run_reviewer_experiments as RE
from prototype_medical_compare import preprocess_minmax, compute_sigma_and_range
from paths import result_file
out = {}
for name, loader in RE.LOADERS:
    X, y, at = loader(); X = preprocess_minmax(X, at)
    rts = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        sigma, ranges = compute_sigma_and_range(Xtr, at)
        b = RE.make_builders(Xtr, at, sigma, ranges)["minFRS"]
        t1 = time.perf_counter(); RE.greedy_reduct(b, ytr, 0.20, Xtr.shape[1]); rts.append(time.perf_counter() - t1)
    out[name] = {"mean": float(np.mean(rts)), "std": float(np.std(rts, ddof=1))}
    print("e2rt", name, out[name], flush=True)
json.dump(out, open(result_file("reviewer_e2_frfs_runtime.json"), "w"), indent=2)
