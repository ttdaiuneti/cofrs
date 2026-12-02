"""Zhou-RS implemented as Algorithm 1 of Zhou and Bao (2023), Symmetry 15, 674.

Tolerance relation (their Def. 2): objects are related on attribute a if either value is
missing or the values are equal. Zhou and Bao treat categorical data only; for continuous
attributes we use |v_i - v_j| <= 0.5 * std(a) (our extension, as in the earlier runs).
Consistent part U_CD = {x : R_C(x) within the decision class of x} (Def. 3).
Binary similarity matrix (Def. 7): one row per pair (x_i, x_j) with d(x_i) != d(x_j) and at
least one of them consistent; entry 1 iff the pair is related on attribute a.
Algorithm 1: core = attributes that are the only 0 in some row (Thm 1); if U_coreD = U_CD
return the core; else drop core columns, DE = {}; repeat: add the column with the most 1s
(smallest CS = -t/|BSM|; ties -> first column) to DE, delete that column and the rows with 1
in it; stop when no 1 is left; return T = C - DE (Step 6 'test' is recorded, not repaired).

Protocol identical to run_reviewer_experiments.run_e1 (min-max preprocessing, outer
StratifiedKFold(5, seed 42), kNN k=5 / SVM / NB via evaluate). The earlier forward variant
stays unchanged in results/reviewer_e1_zhou.json.
Output: results_new/e1b_zhou_bao.json (same summary layout + per-fold reducts and sizes).
"""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from run_reviewer_experiments import LOADERS, CLASSIFIERS, METRICS, mean_std
from prototype_medical_compare import preprocess_minmax, evaluate

OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_new")
os.makedirs(OUTD, exist_ok=True)
OUTF = os.path.join(OUTD, "e1b_zhou_bao.json")


def attr_sims(arr, is_cat, thr):
    S = []
    for c in range(arr.shape[1]):
        col = arr[:, c].astype(float)
        miss = np.isnan(col)[:, None] | np.isnan(col)[None, :]
        if is_cat[c]:
            eq = col[:, None] == col[None, :]
        else:
            eq = np.abs(col[:, None] - col[None, :]) <= thr[c]
        S.append(miss | eq)
    return S


def consistent(S, attrs, yv):
    n = len(yv)
    R = np.ones((n, n), dtype=bool)
    for a in attrs:
        R &= S[a]
    same = yv[:, None] == yv[None, :]
    return ~np.any(R & ~same, axis=1)


def zhou_bao(S, yv):
    m = len(S)
    C = list(range(m))
    cons = consistent(S, C, yv)
    ii, jj = np.where(np.triu(yv[:, None] != yv[None, :], 1))
    keep = cons[ii] | cons[jj]
    ii, jj = ii[keep], jj[keep]
    BSM = np.stack([S[a][ii, jj] for a in C], axis=1) if len(ii) else np.zeros((0, m), bool)
    zeros = ~BSM
    core = sorted(set(int(np.argmax(r)) for r in zeros[zeros.sum(axis=1) == 1]))
    if np.array_equal(consistent(S, core, yv), cons):
        return core, core, True
    cols = [a for a in C if a not in core]
    M = BSM[:, cols]
    DE = []
    while M.size and M.any():
        t = M.sum(axis=0)
        k = int(np.argmax(t))
        DE.append(cols[k])
        M = np.delete(M[~M[:, k]], k, axis=1)
        cols.pop(k)
    T = [a for a in C if a not in DE]
    return T, core, bool(np.array_equal(consistent(S, T, yv), cons))


def run_dataset(name, X, y, at):
    X = preprocess_minmax(X, at)
    cols = X.columns.tolist()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sizes, rts, folds = [], [], []
    clf_vals = {clf: {m: [] for m in METRICS} for clf in CLASSIFIERS}
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        arr = Xtr.values.astype(float)
        is_cat = [at[c] == "categorical" for c in cols]
        thr = []
        for c in cols:
            s = Xtr[c].astype(float).std(skipna=True)
            thr.append(0.5 * float(s) if (at[c] != "categorical" and not pd.isna(s)) else 0.0)
        t0 = time.perf_counter()
        S = attr_sims(arr, is_cat, thr)
        red, core, is_red = zhou_bao(S, ytr.values)
        rts.append(time.perf_counter() - t0)
        sizes.append(len(red))
        row = {"fold": fold, "size": len(red), "reduct": [cols[i] for i in red],
               "core": [cols[i] for i in core], "preserves_consistent_part": is_red}
        for clf in CLASSIFIERS:
            r = evaluate(Xtr, ytr, Xte, yte, red, classifier=clf, k=5)
            for met in METRICS:
                clf_vals[clf][met].append(r[met])
            row[clf] = {met: r[met] for met in METRICS}
        folds.append(row)
        print(f"  [{name}] fold {fold} |T|={len(red)} core={len(core)} ok={is_red} "
              f"knn={row['knn']['accuracy']:.3f}", flush=True)
    return {"reduct_size": mean_std(sizes), "runtime_seconds": mean_std(rts),
            "classifiers": {clf: {met: mean_std(clf_vals[clf][met]) for met in METRICS}
                            for clf in CLASSIFIERS},
            "folds": folds}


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
