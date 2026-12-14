"""Additional experiments.

E1  Additional recent baseline: Zhou (2023) neighborhood/BSM tolerance reduct,
    evaluated on all 11 datasets (KNN/SVM/NB), same 5-fold outer CV (seed 42).

E3  Similarity/aggregation ablation under an identical delta per dataset:
      - COFRS  R_CO        (denominator |A|)
      - Union  R_CO^union  (denominator |present_x ∪ present_y|)
      - minFRS Dubois–Prade (min-aggregation over common present attributes)

E4  Sensitivity of delta: COFRS reduct size + KNN accuracy/G-mean across the
    full delta grid, per dataset and aggregated.

Usage:  python3 run_reviewer_experiments.py [e1|e2|e3|e4|e5|all]

Outputs: reviewer_e1_zhou.json, reviewer_e3_ablation.json, reviewer_e4_delta.json
"""
import json
import sys
import time
import warnings
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

from paths import result_file

from prototype_medical_compare import (
    DELTAS,
    compute_gamma_soft,
    compute_R_J,
    compute_sigma_and_range,
    evaluate,
    preprocess_minmax,
)
from prototype_medical_compare import (
    load_hepatitis, load_horse_colic, load_cleveland,
    greedy_reduct_tolerance, greedy_reduct_FRIC,
)
from datasets import (
    load_pima,
    load_credit,
    load_automobile,
    load_mammographic,
    load_cylinder_bands,
    load_congressional,
    load_heart_hungarian,
    load_hypothyroid,
    load_breast_cancer,
    load_tictactoe,
)

LOADERS = [
    ("Hepatitis", load_hepatitis),
    ("Horse_Colic", load_horse_colic),
    ("Cleveland", load_cleveland),
    ("Pima", load_pima),
    ("Credit", load_credit),
    ("Automobile", load_automobile),
    ("Mammographic", load_mammographic),
    ("Cylinder_Bands", load_cylinder_bands),
    ("Congressional", load_congressional),
    ("Heart_Hungarian", load_heart_hungarian),
    ("Hypothyroid", load_hypothyroid),
]

CLASSIFIERS = ["knn", "svm", "nb"]
METRICS = ["accuracy", "f1", "gmean"]
EPSILON = 0.001


def mean_std(vals: List[float]) -> Dict[str, float]:
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}


def get_chosen_delta(name: str) -> float:
    """Read COFRS-tuned delta from saved main-run JSON; fallback 0.20."""
    try:
        main = json.load(open(result_file("results_final_11datasets.json")))
        for entry in main["results"]:
            if entry["dataset"] == name:
                return float(entry["chosen_delta"])
    except Exception:
        pass
    try:
        r = json.load(open(result_file(f"results_{name.lower()}.json")))
        return float(r.get("chosen_delta", 0.20))
    except Exception:
        return 0.20


# --------------------------------------------------------------------------- #
# Relation builders (vectorised). Each returns an n×n similarity matrix on B.  #
# --------------------------------------------------------------------------- #
def _sim_matrix(arr: np.ndarray, c: int, is_cat: bool, sigma_c: float,
                range_c: float, mu_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sim, both_present) for attribute c."""
    col = arr[:, c]
    ci = col[:, None]
    cj = col[None, :]
    both = (~np.isnan(ci)) & (~np.isnan(cj))
    if is_cat:
        sim = (ci == cj).astype(float)
    else:
        d = np.abs(ci - cj)
        if mu_mode == "linear":
            sim = np.maximum(0.0, 1.0 - d / range_c) if range_c > 1e-12 else (d == 0).astype(float)
        else:
            sim = np.exp(-(d ** 2) / (sigma_c ** 2)) if sigma_c > 1e-12 else (d == 0).astype(float)
    return sim, both


def make_builders(X: pd.DataFrame, attr_types: Dict[str, str],
                  sigma: Dict[int, float], ranges: Dict[int, float],
                  mu_mode: str = "gaussian") -> Dict[str, Callable[[List[int]], np.ndarray]]:
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    n = len(X)
    m_total = X.shape[1]
    is_cat = {c: (attr_types[cols[c]] == "categorical") for c in range(m_total)}

    def build_CO(B: List[int]) -> np.ndarray:
        return compute_R_J(X, B, sigma, attr_types, mu_mode=mu_mode, value_ranges=ranges)

    def build_union(B: List[int]) -> np.ndarray:
        num = np.zeros((n, n))
        uni = np.zeros((n, n))
        for c in B:
            sim, both = _sim_matrix(arr, c, is_cat[c], sigma.get(c, 1.0), ranges.get(c, 1.0), mu_mode)
            ci = arr[:, c][:, None]
            cj = arr[:, c][None, :]
            present_either = (~np.isnan(ci)) | (~np.isnan(cj))
            num += np.where(both, sim, 0.0)
            uni += present_either.astype(float)
        R = np.divide(num, uni, out=np.zeros_like(num), where=uni > 0)
        return R

    # v4: per-attribute similarity cache, filled on first use, as in greedy_reduct_JFRS (Scache),
    # so that COFRS and COFRS-min are timed with the same implementation; the matrices are unchanged.
    min_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def build_min(B: List[int]) -> np.ndarray:
        Rmin = np.ones((n, n))
        cnt = np.zeros((n, n))
        for c in B:
            if c not in min_cache:
                min_cache[c] = _sim_matrix(arr, c, is_cat[c], sigma.get(c, 1.0), ranges.get(c, 1.0), mu_mode)
            sim, both = min_cache[c]
            cnt += both.astype(float)
            Rmin = np.where(both, np.minimum(Rmin, sim), Rmin)
        return np.where(cnt > 0, Rmin, 0.0)

    return {"COFRS": build_CO, "Union": build_union, "minFRS": build_min}


def greedy_reduct(builder: Callable[[List[int]], np.ndarray], y: pd.Series,
                  delta: float, n_attr: int, epsilon: float = EPSILON,
                  tau: float = 0.05) -> Tuple[List[int], float]:
    """Backward elimination against the FIXED full-set reference gamma_A.

    Acceptance rule (matches Algorithm 3 / greedy_reduct_JFRS in
    prototype_medical_compare.py):
      - reference is the fixed gamma_soft(A), not the running best, so the
        cumulative dependency drop is bounded by a single epsilon;
      - best-improvement: remove the attribute whose deletion best preserves
        gamma_soft;
      - degeneracy guard tau: never step into gamma_soft <= tau.
    """
    B = list(range(n_attr))
    gamma_A = compute_gamma_soft(builder(B), y, delta)
    improved = True
    while improved and len(B) > 1:
        improved = False
        best_a, best_g = None, -1.0
        for a in list(B):
            B2 = [b for b in B if b != a]
            g2 = compute_gamma_soft(builder(B2), y, delta)
            if g2 > best_g:
                best_a, best_g = a, g2
        if best_a is not None and best_g >= gamma_A - epsilon and best_g > tau:
            B = [b for b in B if b != best_a]
            improved = True
    return B, float(compute_gamma_soft(builder(B), y, delta))


# --------------------------------------------------------------------------- #
# E1 — Zhou (2023) BSM forward-selection reduct (incremental, vectorised).      #
# --------------------------------------------------------------------------- #
def _attr_sim_bool(arr: np.ndarray, c: int, is_cat: bool, threshold: float) -> np.ndarray:
    """Binary similarity for attribute c: missing on either side => similar."""
    col = arr[:, c]
    ci = col[:, None]
    cj = col[None, :]
    miss = np.isnan(ci) | np.isnan(cj)
    if is_cat:
        diff = (~miss) & (ci != cj)
    else:
        diff = (~miss) & (np.abs(ci - cj) > threshold)
    return ~diff  # True where similar


def zhou_reduct(X: pd.DataFrame, y: pd.Series, attr_types: Dict[str, str]) -> Tuple[List[int], float]:
    """Forward greedy reduct (Zhou 2023) using incremental binary similarity matrices."""
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    n, m = X.shape
    yv = y.values
    is_cat = {c: (attr_types[cols[c]] == "categorical") for c in range(m)}
    thr = {}
    for c in range(m):
        if not is_cat[c]:
            s = X[cols[c]].astype(float).std(skipna=True)
            thr[c] = 0.5 * float(s) if not pd.isna(s) else 0.0
        else:
            thr[c] = 0.0
    attr_bsm = {c: _attr_sim_bool(arr, c, is_cat[c], thr[c]) for c in range(m)}

    def gamma_tol(bsm: np.ndarray) -> float:
        same = (yv[:, None] == yv[None, :])
        impure = np.any(bsm & ~same, axis=1)
        return float(np.sum(~impure) / n)

    full_bsm = np.ones((n, n), dtype=bool)
    for c in range(m):
        full_bsm &= attr_bsm[c]
    gamma_full = gamma_tol(full_bsm)

    R: List[int] = []
    cur = np.ones((n, n), dtype=bool)
    remaining = list(range(m))
    gamma_R = 0.0
    while remaining:
        # significance = reduction in BSM cardinality when adding attr a
        base = int(cur.sum())
        best_a, best_red = None, -1
        for a in remaining:
            red = base - int((cur & attr_bsm[a]).sum())
            if red > best_red:
                best_red, best_a = red, a
        R.append(best_a)
        cur = cur & attr_bsm[best_a]
        remaining.remove(best_a)
        gamma_R = gamma_tol(cur)
        if gamma_R >= gamma_full:
            break
    return R, float(gamma_R)


# --------------------------------------------------------------------------- #
def run_e1() -> Dict:
    out = {}
    for name, loader in LOADERS:
        X, y, attr_types = loader()
        X = preprocess_minmax(X, attr_types)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        red_sizes, rts = [], []
        clf_vals = {clf: {m: [] for m in METRICS} for clf in CLASSIFIERS}
        for tr, te in cv.split(X, y):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            t0 = time.perf_counter()
            red, _ = zhou_reduct(Xtr, ytr, attr_types)
            rts.append(time.perf_counter() - t0)
            red_sizes.append(len(red))
            for clf in CLASSIFIERS:
                m = evaluate(Xtr, ytr, Xte, yte, red, classifier=clf, k=5)
                for met in METRICS:
                    clf_vals[clf][met].append(m[met])
        out[name] = {
            "reduct_size": mean_std(red_sizes),
            "runtime_seconds": mean_std(rts),
            "classifiers": {clf: {met: mean_std(clf_vals[clf][met]) for met in METRICS}
                            for clf in CLASSIFIERS},
        }
        print(f"[E1 Zhou] {name:16} |R|={out[name]['reduct_size']['mean']:.1f}  "
              f"KNN acc={out[name]['classifiers']['knn']['accuracy']['mean']:.4f}  "
              f"t={out[name]['runtime_seconds']['mean']:.2f}s")
    json.dump(out, open(result_file("reviewer_e1_zhou.json"), "w"), indent=2)
    print("Saved: reviewer_e1_zhou.json")
    return out


def run_e3() -> Dict:
    out = {}
    for name, loader in LOADERS:
        X, y, attr_types = loader()
        X = preprocess_minmax(X, attr_types)
        delta = get_chosen_delta(name)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        variants = ["COFRS", "Union", "minFRS"]
        agg = {v: {"reduct_size": [], "accuracy": [], "f1": [], "gmean": [], "gamma": []}
               for v in variants}
        for tr, te in cv.split(X, y):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
            builders = make_builders(Xtr, attr_types, sigma, ranges)
            for v in variants:
                red, g = greedy_reduct(builders[v], ytr, delta, Xtr.shape[1])
                m = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
                agg[v]["reduct_size"].append(len(red))
                agg[v]["gamma"].append(g)
                for met in METRICS:
                    agg[v][met].append(m[met])
        out[name] = {"delta": delta,
                     "variants": {v: {k: mean_std(vals) for k, vals in agg[v].items()}
                                  for v in variants}}
        row = out[name]["variants"]
        print(f"[E3 ablation] {name:16} delta={delta:.2f} | "
              + " | ".join(f"{v}:|R|={row[v]['reduct_size']['mean']:.1f},"
                           f"acc={row[v]['accuracy']['mean']:.3f}" for v in variants))
    json.dump(out, open(result_file("reviewer_e3_ablation.json"), "w"), indent=2)
    print("Saved: reviewer_e3_ablation.json")
    return out


def run_e4() -> Dict:
    out = {}
    for name, loader in LOADERS:
        X, y, attr_types = loader()
        X = preprocess_minmax(X, attr_types)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        curve = {}
        for d in DELTAS:
            sizes, accs, gmeans = [], [], []
            for tr, te in cv.split(X, y):
                Xtr, Xte = X.iloc[tr], X.iloc[te]
                ytr, yte = y.iloc[tr], y.iloc[te]
                sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
                builders = make_builders(Xtr, attr_types, sigma, ranges)
                red, _ = greedy_reduct(builders["COFRS"], ytr, d, Xtr.shape[1])
                m = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
                sizes.append(len(red))
                accs.append(m["accuracy"])
                gmeans.append(m["gmean"])
            curve[f"{d:.2f}"] = {"reduct_size": mean_std(sizes),
                                 "accuracy": mean_std(accs),
                                 "gmean": mean_std(gmeans)}
        out[name] = curve
        summary = " ".join(f"d{d}:|R|={curve[f'{d:.2f}']['reduct_size']['mean']:.1f}"
                           for d in DELTAS)
        print(f"[E4 delta] {name:16} {summary}")
    json.dump(out, open(result_file("reviewer_e4_delta.json"), "w"), indent=2)
    print("Saved: reviewer_e4_delta.json")
    return out


def _tune_delta_variant(X, y, attr_types, builder_name, k_knn=5, inner_seed=100):
    """Inner 5-fold CV: pick delta maximising mean G-mean for a given relation variant."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_seed)
    best_d, best_g = DELTAS[0], -1.0
    for d in DELTAS:
        gs = []
        for itr, iva in inner.split(X, y):
            Xti, Xvi = X.iloc[itr], X.iloc[iva]
            yti, yvi = y.iloc[itr], y.iloc[iva]
            sigma, ranges = compute_sigma_and_range(Xti, attr_types)
            b = make_builders(Xti, attr_types, sigma, ranges)[builder_name]
            red, _ = greedy_reduct(b, yti, d, Xti.shape[1])
            gs.append(evaluate(Xti, yti, Xvi, yvi, red, classifier="knn", k=k_knn)["gmean"])
        if float(np.mean(gs)) > best_g:
            best_d, best_g = d, float(np.mean(gs))
    return float(best_d)


def run_e2(delta_fixed: float = 0.20) -> Dict:
    """E2: classic fuzzy-rough feature selection (FRFS, Jensen-Shen, min-aggregation)
    as an additional standalone baseline on all 11 datasets, at a fixed granulation
    threshold delta=0.20 (min-FRS backward elimination, KNN/SVM/NB)."""
    out = {}
    for name, loader in LOADERS:
        X, y, attr_types = loader()
        X = preprocess_minmax(X, attr_types)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        sizes = []
        clf_vals = {clf: {m: [] for m in METRICS} for clf in CLASSIFIERS}
        for tr, te in cv.split(X, y):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
            b = make_builders(Xtr, attr_types, sigma, ranges)["minFRS"]
            red, _ = greedy_reduct(b, ytr, delta_fixed, Xtr.shape[1])
            sizes.append(len(red))
            for clf in CLASSIFIERS:
                m = evaluate(Xtr, ytr, Xte, yte, red, classifier=clf, k=5)
                for met in METRICS:
                    clf_vals[clf][met].append(m[met])
        out[name] = {
            "reduct_size": mean_std(sizes),
            "delta": delta_fixed,
            "classifiers": {clf: {met: mean_std(clf_vals[clf][met]) for met in METRICS}
                            for clf in CLASSIFIERS},
        }
        print(f"[E2 FRFS] {name:16} |R|={out[name]['reduct_size']['mean']:.1f}  "
              f"KNN acc={out[name]['classifiers']['knn']['accuracy']['mean']:.3f}  "
              f"G={out[name]['classifiers']['knn']['gmean']['mean']:.3f}", flush=True)
    json.dump(out, open(result_file("reviewer_e2_frfs.json"), "w"), indent=2)
    print("Saved: reviewer_e2_frfs.json")
    return out


def inject_mcar(X: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Inject MCAR missingness at the given per-cell rate; keep >=1 value per row."""
    if rate <= 0:
        return X.copy()
    rng = np.random.RandomState(seed)
    arr = X.values.astype(float).copy()
    mask = rng.random(arr.shape) < rate
    for i in range(arr.shape[0]):
        if mask[i].all():
            mask[i, rng.randint(arr.shape[1])] = False
    arr[mask] = np.nan
    out = pd.DataFrame(arr, columns=X.columns, index=X.index)
    out.attrs = dict(X.attrs)
    return out


def run_e5() -> Dict:
    """Robustness to increasing synthetic MCAR missingness on originally complete data."""
    bases = [("Breast_Cancer", load_breast_cancer), ("TicTacToe", load_tictactoe)]
    rates = [0.0, 0.1, 0.2, 0.3, 0.4]
    delta_fixed = 0.20
    out = {}
    for name, loader in bases:
        X0, y, attr_types = loader()
        X0 = preprocess_minmax(X0, attr_types)
        out[name] = {}
        for r in rates:
          acc = {m: {"size": [], "accuracy": [], "gmean": []}
                 for m in ["Tol", "FRIC", "Zhou", "FRFS", "COFRS"]}
          for rep_seed in (range(42, 52) if r > 0 else [42]):  # v4: 10 MCAR draws per rate
            X = inject_mcar(X0, r, seed=rep_seed)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for tr, te in cv.split(X, y):
                Xtr, Xte = X.iloc[tr], X.iloc[te]
                ytr, yte = y.iloc[tr], y.iloc[te]
                sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
                builders = make_builders(Xtr, attr_types, sigma, ranges)
                # Tolerance
                red, _ = greedy_reduct_tolerance(Xtr, ytr, attr_types)
                _record(acc["Tol"], red, Xtr, ytr, Xte, yte)
                # FR-IC
                red, _ = greedy_reduct_FRIC(Xtr, ytr, attr_types, sigma, value_ranges=ranges)
                _record(acc["FRIC"], red, Xtr, ytr, Xte, yte)
                # Zhou
                red, _ = zhou_reduct(Xtr, ytr, attr_types)
                _record(acc["Zhou"], red, Xtr, ytr, Xte, yte)
                # FRFS (min-FRS, fixed delta)
                red, _ = greedy_reduct(builders["minFRS"], ytr, delta_fixed, Xtr.shape[1])
                _record(acc["FRFS"], red, Xtr, ytr, Xte, yte)
                # COFRS (fixed delta)
                red, _ = greedy_reduct(builders["COFRS"], ytr, delta_fixed, Xtr.shape[1])
                _record(acc["COFRS"], red, Xtr, ytr, Xte, yte)
          if True:
            out[name][f"{r:.2f}"] = {
                m: {"size": mean_std(acc[m]["size"]),
                    "accuracy": mean_std(acc[m]["accuracy"]),
                    "gmean": mean_std(acc[m]["gmean"])}
                for m in acc
            }
            row = out[name][f"{r:.2f}"]
            print(f"[E5 {name:13} r={r:.1f}] "
                  + " | ".join(f"{m}:|R|={row[m]['size']['mean']:.1f},"
                               f"acc={row[m]['accuracy']['mean']:.3f}" for m in acc))
    json.dump(out, open(result_file("reviewer_e5_missing.json"), "w"), indent=2)
    print("Saved: reviewer_e5_missing.json")
    return out


def _record(store: Dict, red: List[int], Xtr, ytr, Xte, yte) -> None:
    m = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
    store["size"].append(len(red))
    store["accuracy"].append(m["accuracy"])
    store["gmean"].append(m["gmean"])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if which in ("e1", "all"):
        run_e1()
    if which in ("e2", "all"):
        run_e2()
    if which in ("e3", "all"):
        run_e3()
    if which in ("e4", "all"):
        run_e4()
    if which in ("e5", "all"):
        run_e5()
    print(f"\nDone ({which}) in {time.perf_counter() - t0:.1f}s")
