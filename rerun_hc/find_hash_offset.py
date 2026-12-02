"""m1b_size_matched seeds its random control with RNG_BASE + fold*101 + hash(name) % 1000, and str hash is
randomised per process, so the stored Horse_Colic random control is not reproducible by default.
Find the offset h in 0..999 that reproduces the stored (27-attribute) fold-0 random control, then a
PYTHONHASHSEED whose hash('Horse_Colic') % 1000 == h. Search runs on the ORIGINAL 27-attribute data."""
import os, sys, json, subprocess
os.environ["HC_UNPATCHED"] = "1"; os.environ["HC_OUT_DIR"] = sys.argv[1]
import hc_common as H
import numpy as np
from sklearn.model_selection import StratifiedKFold
from prototype_medical_compare import preprocess_minmax, evaluate
X, y, t = H.M.load_horse_colic(); X = preprocess_minmax(X, t)
old = json.load(open(os.path.join(H.CODE, "results_v2", "m1b_size_matched.json")))["Horse_Colic"]["folds"]
tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
k = old[0]["k"]; target = old[0]["random"]["accuracy"]; hits = []
def rand_ctrl(h, fold, Xtr, Xte, ytr, yte, k):
    rng = np.random.default_rng(20260714 + fold * 101 + h)
    r = [evaluate(Xtr, ytr, Xte, yte, list(rng.choice(X.shape[1], size=k, replace=False)), "knn", 5) for _ in range(30)]
    return {m: float(np.mean([e[m] for e in r])) for m in ("accuracy", "f1", "gmean")}
for h in range(1000):
    if abs(rand_ctrl(h, 0, Xtr, Xte, ytr, yte, k)["accuracy"] - target) < 1e-12: hits.append(h)
print("offsets reproducing stored fold-0 random accuracy:", hits, flush=True)
full = []
for h in hits:
    ok = True
    for fold, (tr_, te_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        r = rand_ctrl(h, fold, X.iloc[tr_], X.iloc[te_], y.iloc[tr_], y.iloc[te_], old[fold]["k"])
        ok &= all(abs(r[m] - old[fold]["random"][m]) < 1e-12 for m in r)
    print("offset", h, "reproduces all 5 folds x 3 metrics:", ok, flush=True)
    if ok: full.append(h)
hits = full
for h in hits:
    for s in range(200000):
        out = subprocess.run([sys.executable, "-c", "print(hash('Horse_Colic')%1000)"], env={**os.environ, "PYTHONHASHSEED": str(s)}, capture_output=True, text=True).stdout.strip()
        if int(out) == h:
            print("offset", h, "-> PYTHONHASHSEED", s, flush=True); break
        if s > 3000: print("no seed <=3000 for", h); break
