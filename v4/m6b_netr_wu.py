"""NETR baseline implemented as in Wu et al. (2024), Applied Soft Computing 157, 111463.

Relation (their Defs 3 and 5; reading checked against their Example 1, Tables 1-2, delta=0.6,
where it reproduces every tolerance class and ET_B = {{x1,x7},{x2},...,{x6}}):
  NT_B(x) = {y : Euclidean distance over the attributes of B present in both x and y <= delta}
  ET_B(x) = {y : NT_B(y) = NT_B(x)}            (neighbourhood equivalence tolerance)
Dependency: gamma_B = |{x : ET_B(x) within the decision class of x}| / |U|   (Def. 6, Eq. 15)
Search (their Algorithm 1, FSET): forward; each round adds the attribute with the largest
SIG = gamma_{B+a} - gamma_B (ties -> first column) until gamma_B = gamma_C.
Categorical attributes (not covered by Wu et al.): per-attribute distance 0 if equal, else 1.
delta: Wu et al. set it per dataset; here it is chosen on each outer training fold by inner
5-fold CV (max mean G-mean, kNN k=5, ties -> smaller delta), as for the COFRS threshold.
Every grid value is also evaluated on the outer test fold (sensitivity table).

Protocol otherwise identical to m6_baselines.py (same loaders, min-max preprocessing,
outer StratifiedKFold(5, seed 42), kNN k=5). The earlier m6 'NETR' used a per-attribute
radius and no ET step; its results stay unchanged in results/m6_baselines.json.
Output: results_new/m6b_netr_wu.json (per fold: delta*, size, reduct, acc, gmean, f1, time).
"""
import os, json, time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from m6_baselines import LOADERS
from prototype_medical_compare import preprocess_minmax, evaluate

DELTAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_new")
os.makedirs(OUTD, exist_ok=True)
OUTF = os.path.join(OUTD, "m6b_netr_wu.json")
RNG = np.random.default_rng(0)


def sq_dists(arr, cat):
    """Per-attribute squared distances, 0 where either value is missing."""
    out = []
    for c in range(arr.shape[1]):
        col = arr[:, c].astype(float)
        miss = np.isnan(col)[:, None] | np.isnan(col)[None, :]
        if cat[c]:
            d2 = (col[:, None] != col[None, :]).astype(np.float32)
        else:
            d2 = ((col[:, None] - col[None, :]) ** 2).astype(np.float32)
        out.append(np.where(miss, 0.0, d2).astype(np.float32))
    return out


def et_gamma(T, yv, R=None):
    """Objects with identical NT_B rows form one ET class (exact row comparison)."""
    keys = np.packbits(T, axis=1)
    _, gid = np.unique(keys, axis=0, return_inverse=True)
    gid = gid.ravel()
    ok = 0
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        if np.all(yv[idx] == yv[idx[0]]):
            ok += len(idx)
    return ok / len(yv)


def fset(D2s, yv, delta):
    n, m = len(yv), len(D2s)
    R = None
    thr = delta * delta + 1e-9
    full = np.sum(D2s, axis=0)
    gC = et_gamma(full <= thr, yv, R)
    B, acc, gB = [], np.zeros((n, n), dtype=np.float32), 0.0
    remaining = list(range(m))
    while remaining and abs(gB - gC) > 1e-12:
        best = (None, -1.0, None)
        for a in remaining:
            S = acc + D2s[a]
            g = et_gamma(S <= thr, yv, R)
            if g > best[1]:
                best = (a, g, S)
        a, gB, acc = best
        B.append(a); remaining.remove(a)
    return B, gB, gC


def scaled_arr(Xfit, Xapply, cat):
    """v4: min-max of continuous attributes fitted on Xfit (training part only), applied to Xapply."""
    A = Xapply.to_numpy().astype(float).copy(); F = Xfit.to_numpy().astype(float)
    for c in range(A.shape[1]):
        if not cat[c]:
            mn, mx = np.nanmin(F[:, c]) if np.any(~np.isnan(F[:, c])) else np.nan, np.nanmax(F[:, c]) if np.any(~np.isnan(F[:, c])) else np.nan
            if not (np.isnan(mn) or np.isnan(mx) or mx == mn):
                A[:, c] = (A[:, c] - mn) / (mx - mn)
    return A


def inner_delta(Xtr, ytr, cat):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100)
    score = {d: [] for d in DELTAS}
    for tr, va in skf.split(Xtr, ytr):
        D2s = sq_dists(scaled_arr(Xtr.iloc[tr], Xtr.iloc[tr], cat), cat)
        for d in DELTAS:
            red, _, _ = fset(D2s, ytr.iloc[tr].values, d)
            r = evaluate(Xtr.iloc[tr], ytr.iloc[tr], Xtr.iloc[va], ytr.iloc[va], red, classifier="knn", k=5)
            score[d].append(r["gmean"])
    best, bs = DELTAS[0], -1.0
    for d in DELTAS:
        if np.mean(score[d]) > bs:
            best, bs = d, float(np.mean(score[d]))
    return best


def run_dataset(name, X, y, at):
    X = preprocess_minmax(X, at)
    cols = list(X.columns)
    cat = [at[c] == "categorical" for c in cols]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rec = {"tuned": [], **{str(d): [] for d in DELTAS}}
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        t0 = time.perf_counter()
        dstar = inner_delta(Xtr, ytr, cat)
        t_tune = time.perf_counter() - t0
        D2s = sq_dists(scaled_arr(Xtr, Xtr, cat), cat)
        for d in DELTAS:
            t0 = time.perf_counter()
            red, gB, gC = fset(D2s, ytr.values, d)
            dt = time.perf_counter() - t0
            r = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
            row = {"fold": fold, "delta": d, "size": len(red), "reduct": [cols[i] for i in red],
                   "gamma_B": gB, "gamma_C": gC, "acc": r["accuracy"], "gmean": r["gmean"],
                   "f1": r["f1"], "time": dt}
            rec[str(d)].append(row)
            if d == dstar:
                rec["tuned"].append({**row, "time_tune": t_tune})
        print(f"  [{name}] fold {fold} delta*={dstar} |R|={rec['tuned'][-1]['size']} "
              f"acc={rec['tuned'][-1]['acc']:.3f}", flush=True)
    return rec


def main():
    out = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    for name, loader in LOADERS:
        if name in out:
            print(f"[skip] {name}", flush=True); continue
        print(f"[run] {name}", flush=True)
        X, y, at = loader()
        out[name] = run_dataset(name, X, y, at)
        json.dump(out, open(OUTF, "w"), indent=1)
    print("DONE", OUTF, flush=True)


if __name__ == "__main__":
    main()
