#!/usr/bin/env python3
"""baseline_sensitivity.py -- threshold sensitivity of the three crisp baselines (new run, 2026-11-23).

Same protocol as the main pipeline: 11 datasets, outer StratifiedKFold(5, seed 42), min-max preprocessing,
reduct search on the training fold only, kNN(k=5) evaluation on the test fold. For each baseline the
threshold is varied over a grid and NOT tuned:
  Tol-RS_tau : continuous tolerance threshold tau*range   tau in {0.05,0.10(main),0.20,0.30,0.50}
  Zhou-RS    : continuous threshold f*std                  f   in {0.25,0.5(main),1.0,2.0}
  NETR       : radius lambda*range (Wu 2024, forward)      lam in {0.05,0.10,0.15(main),0.20,0.30}
Writes results_new/baseline_sensitivity.json (resumable, per dataset). Does not touch results/."""
import os, sys, json
import numpy as np
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m6_baselines as M6
from prototype_medical_compare import preprocess_minmax, compute_sigma_and_range, evaluate
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_new")
os.makedirs(OUT, exist_ok=True)
OUTF = os.path.join(OUT, "baseline_sensitivity.json")
TAU = [0.05, 0.10, 0.20, 0.30, 0.50]; ZF = [0.25, 0.5, 1.0, 2.0]; LAM = [0.05, 0.10, 0.15, 0.20, 0.30]

def tol_tau_reduct(arr, cols, attr_types, ranges, y, tau):
    n, m = arr.shape; yv = y.values; same = yv[:, None] == yv[None, :]
    A = {}
    for c in range(m):
        col = arr[:, c].astype(float); miss = np.isnan(col); w = miss[:, None] | miss[None, :]
        if attr_types[cols[c]] == "categorical": base = col[:, None] == col[None, :]
        else:
            thr = tau * ranges[c] if ranges[c] > 1e-12 else 0.0
            base = np.abs(col[:, None] - col[None, :]) <= thr
        A[c] = w | base
    def gam(B):
        T = np.ones((n, n), bool)
        for c in B: T &= A[c]
        return float(np.sum(~np.any(T & ~same, axis=1)) / n)
    B = list(range(m)); g = gam(B); imp = True
    while imp and B:
        imp = False
        for a in list(B):
            B2 = [b for b in B if b != a]; g2 = gam(B2)
            if np.isclose(g2, g): B, g, imp = B2, g2, True; break
    return B

def zhou_reduct_f(arr, cols, attr_types, X, y, f):
    n, m = arr.shape; yv = y.values; same = yv[:, None] == yv[None, :]
    A = {}
    for c in range(m):
        col = arr[:, c].astype(float); miss = np.isnan(col); w = miss[:, None] | miss[None, :]
        if attr_types[cols[c]] == "categorical": base = col[:, None] == col[None, :]
        else:
            s = X[cols[c]].astype(float).std(skipna=True); thr = f * (0.0 if np.isnan(s) else float(s))
            base = np.abs(col[:, None] - col[None, :]) <= thr
        A[c] = w | base
    gam = lambda T: float(np.sum(~np.any(T & ~same, axis=1)) / n)
    full = np.ones((n, n), bool)
    for c in range(m): full &= A[c]
    gfull = gam(full); R = []; cur = np.ones((n, n), bool); rem = list(range(m))
    while rem:
        base_ = int(cur.sum()); best, bred = None, -1
        for a in rem:
            red = base_ - int((cur & A[a]).sum())
            if red > bred: bred, best = red, a
        R.append(best); cur &= A[best]; rem.remove(best)
        if gam(cur) >= gfull: break
    return R

def run_dataset(name, X, y, at):
    X = preprocess_minmax(X, at); cols = list(X.columns)
    _, ranges_full = compute_sigma_and_range(X, at)  # NETR in m6_baselines.py uses full-data ranges; kept to reproduce lambda=0.15
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rec = {}
    def put(tag, red, Xtr, ytr, Xte, yte):
        r = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
        d = rec.setdefault(tag, {"size": [], "acc": [], "gmean": []})
        d["size"].append(len(red) if red else Xtr.shape[1]); d["acc"].append(r["accuracy"]); d["gmean"].append(r["gmean"])
    for tr, te in skf.split(X, y):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        arr = Xtr.to_numpy(); sigma, ranges = compute_sigma_and_range(Xtr, at)
        for tau in TAU: put(f"TolTau_{tau}", tol_tau_reduct(arr, cols, at, ranges, ytr, tau), Xtr, ytr, Xte, yte)
        for f in ZF: put(f"Zhou_{f}", zhou_reduct_f(arr, cols, at, Xtr, ytr, f), Xtr, ytr, Xte, yte)
        for lam in LAM:
            M6.LAMBDA = lam; TOL = M6._netr_tol(arr, at, cols, ranges_full)
            red, _ = M6._forward_quickreduct(lambda B: M6._netr_gamma(TOL, B, ytr), Xtr.shape[1])
            put(f"NETR_{lam}", red, Xtr, ytr, Xte, yte)
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in rec.items()}

if __name__ == "__main__":
    out = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    for name, loader in M6.LOADERS:
        if name in out: print("[skip]", name, flush=True); continue
        print("[run]", name, flush=True); X, y, at = loader()
        out[name] = run_dataset(name, X, y, at); json.dump(out, open(OUTF, "w"), indent=1)
    print("DONE", OUTF, flush=True)
