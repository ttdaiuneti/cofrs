"""
M6 (referee point M6): add two *genuine* baselines that the current comparison
lacks, and report them honestly alongside COFRS.

  1. Jensen-Shen FRFS (fuzzy-rough QuickReduct): the CLASSIC fuzzy positive-region
     dependency, gamma_B = |POS_B(D)| / |U|, with the standard min T-norm aggregation
     R_B(x,y) = min_{a in B} mu_a(x,y) and the fuzzy lower approximation
       mu_{R_B down X}(x) = inf_y max(1 - R_B(x,y), X(y)).
     Forward greedy: add the attribute with the largest dependency gain until the
     dependency reaches that of the full attribute set (or no attribute improves it).
     This is NOT the min-aggregation soft-consistency ablation used elsewhere in the
     paper; it uses the fuzzy positive region, exactly as Jensen & Shen define it.

  2. Wu et al. (2024) NETR (Neighbourhood Equivalence Tolerance Relation): a CRISP
     (0/1) tolerance relation for incomplete mixed-data decision systems. Two objects
     are related on attribute a iff EITHER value is missing (wildcard) OR they fall
     within a neighbourhood radius lambda (numeric) / are equal (categorical). The
     crisp positive region drives a forward QuickReduct. This is the closest prior
     method methodologically and uses the wildcard semantics COFRS argues against.

Both are evaluated on the same 11 incomplete UCI datasets, same outer 5-fold
StratifiedKFold(seed 42), same kNN(k=5) as the main pipeline. Results are written to
results/m6_baselines.json and consumed by the manuscript's baseline comparison.
"""
import os, json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.model_selection import StratifiedKFold

from prototype_medical_compare import (
    preprocess_minmax, compute_sigma_and_range, compute_mu, evaluate,
)
from prototype_medical_compare import load_hepatitis, load_horse_colic, load_cleveland
from datasets import (
    load_pima, load_credit, load_automobile, load_mammographic, load_cylinder_bands,
    load_congressional, load_heart_hungarian, load_hypothyroid,
)
from paths import RESULTS

LOADERS = [
    ("Hepatitis", load_hepatitis), ("Horse_Colic", load_horse_colic),
    ("Cleveland", load_cleveland), ("Pima", load_pima), ("Credit", load_credit),
    ("Automobile", load_automobile), ("Mammographic", load_mammographic),
    ("Cylinder_Bands", load_cylinder_bands), ("Congressional", load_congressional),
    ("Heart_Hungarian", load_heart_hungarian), ("Hypothyroid", load_hypothyroid),
]
OUT = os.path.join(RESULTS, "m6_baselines.json")
K_KNN = 5
LAMBDA = 0.15  # NETR neighbourhood radius (fraction of per-attribute range)


# ---------- per-attribute matrices ----------
def _fuzzy_sim(arr, attr_types, cols, sigma, ranges):
    """Per-attribute fuzzy similarity mu_a(x,y) in [0,1] (vectorised); NaN pairs -> 0
    (conservative, matching compute_mu)."""
    n, m = arr.shape
    SIM = {}
    for c in range(m):
        is_cat = attr_types[cols[c]] == "categorical"
        col = arr[:, c].astype(float)
        miss = np.isnan(col)
        both = ~(miss[:, None] | miss[None, :])
        if is_cat:
            M = (col[:, None] == col[None, :]).astype(float)
        else:
            d = np.abs(col[:, None] - col[None, :])
            s = sigma[c]
            M = np.exp(-(d ** 2) / (s ** 2)) if s > 1e-12 else (d == 0).astype(float)
        SIM[c] = np.where(both, np.nan_to_num(M, nan=0.0), 0.0)
    return SIM


def _netr_tol(arr, attr_types, cols, ranges):
    """Per-attribute CRISP tolerance (Wu 2024, vectorised): missing = wildcard (matches
    anything), numeric within lambda*range, categorical equal."""
    n, m = arr.shape
    TOL = {}
    for c in range(m):
        is_cat = attr_types[cols[c]] == "categorical"
        col = arr[:, c].astype(float)
        miss = np.isnan(col)
        wildcard = miss[:, None] | miss[None, :]
        if is_cat:
            base = (col[:, None] == col[None, :])
        else:
            rad = LAMBDA * (ranges[c] if ranges[c] > 1e-12 else 1.0)
            d = np.abs(col[:, None] - col[None, :])
            base = d <= rad
        TOL[c] = wildcard | base
    return TOL


# ---------- dependency measures ----------
def _frfs_gamma(SIM, B, y):
    """Jensen-Shen fuzzy positive-region dependency for attribute subset B."""
    n = len(y)
    if len(B) == 0:
        return 0.0
    R = np.ones((n, n))
    for c in B:
        R = np.minimum(R, SIM[c])          # min T-norm aggregation
    yv = y.values
    same = (yv[:, None] == yv[None, :])
    # mu_{R down [x]_D}(x) = inf_{y not in class(x)} (1 - R(x,y)); = 1 - max_{y!=class} R
    Rmask = np.where(same, -np.inf, R)     # only different-class pairs matter
    sup_diff = Rmask.max(axis=1)
    sup_diff = np.where(np.isneginf(sup_diff), 0.0, sup_diff)  # x alone in its class -> full membership
    pos = 1.0 - sup_diff
    return float(pos.mean())


def _netr_gamma(TOL, B, y):
    """Wu 2024 crisp neighbourhood dependency: fraction of objects whose tolerance
    class lies entirely within one decision class."""
    n = len(y)
    if len(B) == 0:
        return 0.0
    T = np.ones((n, n), dtype=bool)
    for c in B:
        T &= TOL[c]
    yv = y.values
    consistent = 0
    for i in range(n):
        nb = np.where(T[i])[0]
        if len(nb) == 0 or np.all(yv[nb] == yv[i]):
            consistent += 1
    return consistent / n


def _forward_quickreduct(gamma_fn, n_attrs, tol=1e-6):
    """Generic forward QuickReduct: add best-gain attribute until dependency stops
    improving or matches full set."""
    full = gamma_fn(list(range(n_attrs)))
    B, gB = [], 0.0
    remaining = set(range(n_attrs))
    while remaining and gB < full - tol:
        best_a, best_g = None, gB
        for a in remaining:
            g = gamma_fn(B + [a])
            if g > best_g + tol:
                best_g, best_a = g, a
        if best_a is None:
            break
        B.append(best_a); remaining.discard(best_a); gB = best_g
    return B, gB


# ---------- per-dataset driver ----------
def run_dataset(name, X, y, attr_types):
    X = preprocess_minmax(X, attr_types)
    cols = list(X.columns)
    sigma, ranges = compute_sigma_and_range(X, attr_types)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rec = {m: {"size": [], "acc": [], "gmean": [], "f1": []} for m in ["FRFS_JS", "NETR"]}
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        arr = Xtr.to_numpy()
        SIM = _fuzzy_sim(arr, attr_types, cols, sigma, ranges)
        TOL = _netr_tol(arr, attr_types, cols, ranges)
        # Jensen-Shen FRFS
        frfs, _ = _forward_quickreduct(lambda B: _frfs_gamma(SIM, B, ytr), Xtr.shape[1])
        # Wu 2024 NETR
        netr, _ = _forward_quickreduct(lambda B: _netr_gamma(TOL, B, ytr), Xtr.shape[1])
        for tag, red in [("FRFS_JS", frfs), ("NETR", netr)]:
            r = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=K_KNN)
            rec[tag]["size"].append(len(red) if red else Xtr.shape[1])
            rec[tag]["acc"].append(r["accuracy"]); rec[tag]["gmean"].append(r["gmean"]); rec[tag]["f1"].append(r["f1"])
        print(f"  [{name}] fold {fold} FRFS_JS |R|={len(frfs)} "
              f"acc={rec['FRFS_JS']['acc'][-1]:.3f}  NETR |R|={len(netr)} "
              f"acc={rec['NETR']['acc'][-1]:.3f}", flush=True)
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in rec.items()}


def main():
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, loader in LOADERS:
        if name in out:
            print(f"[skip] {name}", flush=True); continue
        print(f"[run] {name}", flush=True)
        X, y, at = loader()
        out[name] = run_dataset(name, X, y, at)
        json.dump(out, open(OUT, "w"), indent=1)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
