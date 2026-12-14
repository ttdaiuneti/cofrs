import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import netcache  # noqa: F401  (v4: cached downloads)
from joblib import Parallel, delayed
from scipy.stats import gmean as scipy_gmean
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


HEPATITIS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/hepatitis/hepatitis.data"
HORSE_COLIC_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/horse-colic/horse-colic.data"
CLEVELAND_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

HEPATITIS_COLUMNS = [
    "Class",
    "Age",
    "Sex",
    "Steroid",
    "Antivirals",
    "Fatigue",
    "Malaise",
    "Anorexia",
    "LiverBig",
    "LiverFirm",
    "SpleenPalpable",
    "Spiders",
    "Ascites",
    "Varices",
    "Bilirubin",
    "AlkPhosphate",
    "Sgot",
    "Albumin",
    "ProTime",
    "Histology",
]
HEPATITIS_CONTINUOUS = {"Age", "Bilirubin", "AlkPhosphate", "Sgot", "Albumin", "ProTime"}

DELTAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def build_attr_types_horse(X: pd.DataFrame) -> Dict[str, str]:
    """Infer attribute type for Horse Colic (simple practical heuristic)."""
    out = {}
    for c in X.columns:
        s = X[c].dropna()
        if len(s) == 0:
            out[c] = "categorical"
            continue
        unique = s.nunique()
        # If integer-like and low cardinality, treat as categorical.
        integer_like = np.all(np.isclose(s.values, np.round(s.values)))
        out[c] = "categorical" if (integer_like and unique <= 10) else "continuous"
    return out


def preprocess_minmax(df: pd.DataFrame, attr_types: Dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        a_type = attr_types.get(col, "categorical")
        if a_type == "continuous":
            s = pd.to_numeric(out[col], errors="coerce")
            mn = s.min(skipna=True)
            mx = s.max(skipna=True)
            out[col] = s  # v4: no global scaling; evaluate() fits min-max on the training fold
        else:
            # Label-encode strings to int codes, preserve NaN
            col_vals = out[col].astype(str).where(out[col].notna(), other=np.nan)
            unique_vals = sorted(col_vals.dropna().unique())
            mapping = {v: i for i, v in enumerate(unique_vals)}
            out[col] = out[col].map(lambda x: mapping.get(str(x), np.nan) if pd.notna(x) else np.nan)
    out.attrs["attr_types"] = {c: attr_types.get(c, "categorical") for c in out.columns}
    return out


def dataset_report(name: str, y: pd.Series, X: pd.DataFrame) -> None:
    print("=" * 78)
    print(f"DATASET SUMMARY: {name}")
    print("=" * 78)
    print(f"Samples: {len(X)}")
    print(f"Attributes (excluding class): {X.shape[1]}")
    print("\nMissing rate per attribute (%):")
    for col in X.columns:
        print(f"  - {col:18s}: {X[col].isna().mean() * 100:6.2f}%")
    print("\nClass distribution:")
    vc = y.value_counts().sort_index()
    for cls, cnt in vc.items():
        print(f"  - Class {int(cls)}: {int(cnt)} ({cnt/len(y):.2%})")
    # Imbalance ratio: majority / minority
    if len(vc) >= 2:
        ir = vc.iloc[0] / vc.iloc[-1] if vc.iloc[-1] > 0 else float('inf')
        print(f"Imbalance ratio (IR): {ir:.2f}")
    print("=" * 78)


def compute_tolerance(X: pd.DataFrame, y: pd.Series, B: List[int], attr_types: Dict[str, str]) -> np.ndarray:
    _ = y, attr_types
    n = len(X)
    if len(B) == 0:
        return np.ones((n, n), dtype=bool)
    arr = X.values
    T = np.ones((n, n), dtype=bool)
    for b in B:
        xi = arr[:, b][:, None]
        xj = arr[:, b][None, :]
        T &= ((xi == xj) | pd.isna(xi) | pd.isna(xj))
    return T


def compute_gamma_tolerance(X: pd.DataFrame, y: pd.Series, B: List[int], attr_types: Dict[str, str]) -> float:
    T = compute_tolerance(X, y, B, attr_types)
    yv = y.values
    n = len(yv)
    pos = 0
    for i in range(n):
        g = np.where(T[i])[0]
        if len(np.unique(yv[g])) == 1:
            pos += 1
    return float(pos / n)


def compute_mu(
    x_val: float,
    y_val: float,
    sigma: float,
    attr_type: str,
    mu_mode: str = "gaussian",
    value_range: float = 1.0,
) -> float:
    if pd.isna(x_val) or pd.isna(y_val):
        return 0.0
    if attr_type == "categorical":
        return 1.0 if x_val == y_val else 0.0
    d = abs(float(x_val) - float(y_val))
    if mu_mode == "linear":
        if value_range <= 1e-12:
            return 1.0 if d == 0 else 0.0
        return float(max(0.0, 1.0 - d / value_range))
    if sigma <= 1e-12:
        return 1.0 if d == 0 else 0.0
    return float(np.exp(-(d ** 2) / (sigma ** 2)))


def compute_R_J(
    X: pd.DataFrame,
    B: List[int],
    sigma: Dict[int, float],
    attr_types: Dict[str, str],
    mu_mode: str = "gaussian",
    value_ranges: Dict[int, float] = None,
) -> np.ndarray:
    n = len(X)
    m_total = X.shape[1]
    if value_ranges is None:
        value_ranges = {}
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    R = np.zeros((n, n), dtype=float)
    if len(B) == 0:
        return R
    for c in B:
        col = arr[:, c]
        ci = col[:, None]
        cj = col[None, :]
        missing_mask = (~np.isnan(ci)) & (~np.isnan(cj))
        if attr_types[cols[c]] == "categorical":
            sim = (ci == cj).astype(float)
        else:
            d = np.abs(ci - cj)
            if mu_mode == "linear":
                vr = value_ranges.get(c, 1.0)
                if vr <= 1e-12:
                    sim = (d == 0).astype(float)
                else:
                    sim = np.maximum(0.0, 1.0 - d / vr)
            else:
                s = sigma.get(c, 1.0)
                if s <= 1e-12:
                    sim = (d == 0).astype(float)
                else:
                    sim = np.exp(-(d ** 2) / (s ** 2))
        # NOTE (bugfix): `sim * missing_mask` propagates NaN whenever an attribute is
        # missing for one side of a pair, because 0 * NaN = NaN under IEEE-754 — the
        # boolean mask does not zero out a NaN `sim` the way it zeros out a 0/1 `sim`.
        # np.where forces the excluded contribution to exactly 0, matching the intended
        # "restrict the sum to jointly-observed attributes" semantics of Eq. (rco_b).
        R += np.where(missing_mask, sim, 0.0)
    R /= m_total
    return R


def compute_gamma_soft(R: np.ndarray, y: pd.Series, delta: float) -> float:
    yv = y.values
    n = len(yv)
    total = 0.0
    for i in range(n):
        g = np.where(R[i] >= delta)[0]
        if len(g) == 0:
            continue
        w = R[i, g]
        den = np.sum(w)
        if den <= 1e-12:
            continue
        num = np.sum(w * (yv[g] == yv[i]).astype(float))
        total += num / den
    return float(total / n)


def greedy_reduct_tolerance(X: pd.DataFrame, y: pd.Series, attr_types: Dict[str, str]) -> Tuple[List[int], float]:
    B = list(range(X.shape[1]))
    gamma_best = compute_gamma_tolerance(X, y, B, attr_types)
    improved = True
    while improved and len(B) > 0:
        improved = False
        for a in list(B):
            B2 = [b for b in B if b != a]
            g2 = compute_gamma_tolerance(X, y, B2, attr_types)
            if np.isclose(g2, gamma_best):
                B = B2
                gamma_best = g2
                improved = True
                break
    return B, float(gamma_best)


def greedy_reduct_JFRS(
    X: pd.DataFrame,
    y: pd.Series,
    sigma: Dict[int, float],
    delta: float,
    attr_types: Dict[str, str],
    epsilon: float = 0.001,
    mu_mode: str = "gaussian",
    value_ranges: Dict[int, float] = None,
    n_jobs: int = 1,
    tau: float = 0.05,
    baseline: str = "global",
    strategy: str = "best",
) -> Tuple[List[int], float]:
    """Greedy backward elimination for the COFRS soft dependency degree.

    Acceptance rule. A candidate removal of attribute
    ``a`` yielding subset ``B2`` with soft dependency ``g2`` is accepted iff

        g2 >= gamma_ref - epsilon      (tolerance criterion, Def. 12(i))
        AND g2 > tau                   (degeneracy guard: stay out of the gamma~0 regime)

    * ``baseline="global"`` sets ``gamma_ref = gamma_soft(A)`` fixed for the whole run,
      so the accumulated drop from the full-attribute dependency is bounded by a single
      ``epsilon`` (exactly Def. 12(i)). ``baseline="running"`` reproduces the
      pre-correction behaviour (``gamma_ref`` updated after every removal), which lets
      the drop accumulate to ``k*epsilon`` over ``k`` steps.
    * The ``tau`` guard closes the "gamma=0 escape hatch": once no attribute can be
      removed while keeping ``g2 > tau``, elimination stops, so the search can no longer
      descend below the degeneracy floor ``|B| < delta*|A|`` (where every granule is
      empty and gamma_soft = 0). Set ``tau=0.0`` to disable the guard.
    * ``strategy="best"`` removes the attribute with the largest resulting ``g2``
      (best-improvement, consistent with Def. 12 and the smallest-drop text);
      ``strategy="first"`` reproduces the pre-correction first-improvement (``break``) path.
    """
    m_total = X.shape[1]
    B = list(range(m_total))
    # Precompute each attribute's masked similarity term ONCE, then re-sum over the
    # candidate subset instead of recomputing the (dominant-cost) exp() every call
    # (M2 performance fix). Uses np.where (not `sim * both`) so a missing attribute
    # contributes exactly 0 -- matches the compute_R_J bugfix, since plain
    # multiplication would let 0 * NaN propagate as NaN instead of 0.
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    n = len(X)
    Scache = {}
    for c in range(m_total):
        col = arr[:, c]
        ci = col[:, None]
        cj = col[None, :]
        both = (~np.isnan(ci)) & (~np.isnan(cj))
        if attr_types[cols[c]] == "categorical":
            sim = (ci == cj).astype(float)
        else:
            d = np.abs(ci - cj)
            if mu_mode == "linear":
                vr = (value_ranges or {}).get(c, 1.0)
                sim = (d == 0).astype(float) if vr <= 1e-12 else np.maximum(0.0, 1.0 - d / vr)
            else:
                s = sigma.get(c, 1.0)
                sim = (d == 0).astype(float) if s <= 1e-12 else np.exp(-(d ** 2) / (s ** 2))
        Scache[c] = np.where(both, sim, 0.0)

    def _R(subset):
        R = np.zeros((n, n), dtype=float)
        for c in subset:
            R += Scache[c]
        return R / m_total

    gamma_full = compute_gamma_soft(_R(B), y, delta)
    gamma_best = gamma_full
    improved = True
    while improved and len(B) > 1:
        improved = False
        gamma_ref = gamma_full if baseline == "global" else gamma_best
        if strategy == "best":
            best_a, best_g = None, -1.0
            for a in B:
                g2 = compute_gamma_soft(_R([b for b in B if b != a]), y, delta)
                if g2 > best_g:
                    best_a, best_g = a, g2
            if best_g >= gamma_ref - epsilon and best_g > tau:
                B = [b for b in B if b != best_a]
                gamma_best = best_g
                improved = True
        else:
            for a in list(B):
                g2 = compute_gamma_soft(_R([b for b in B if b != a]), y, delta)
                if g2 >= gamma_ref - epsilon and g2 > tau:
                    B = [b for b in B if b != a]
                    gamma_best = g2
                    improved = True
                    break
    return B, float(gamma_best)


def compute_R_FRIC(
    X: pd.DataFrame,
    y: pd.Series,
    B: List[int],
    attr_types: Dict[str, str],
    sigma: Dict[int, float],
    value_ranges: Dict[int, float] = None,
    tol_frac: float = 0.1,
) -> np.ndarray:
    """FR-IC crisp tolerance relation (He 2022).

    Categorical: 1 if xi==xj OR either is missing, else 0.
    Continuous:  1 if |xi-xj| <= tol_frac * range(attr), else 0.
                 If either value is missing, treat as 1 (tolerance).
    Returns the intersection (product) relation over B attributes.
    """
    _ = y
    n = len(X)
    if len(B) == 0:
        return np.zeros((n, n), dtype=float)
    if value_ranges is None:
        value_ranges = {}
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    R = np.ones((n, n), dtype=float)  # intersection starts at 1
    for k in B:
        col = arr[:, k]
        ci = col[:, None]
        cj = col[None, :]
        missing_mask = np.isnan(ci) | np.isnan(cj)
        if attr_types[cols[k]] == "categorical":
            sim = ((ci == cj) | missing_mask).astype(float)
        else:
            vr = value_ranges.get(k, 1.0)
            threshold = tol_frac * vr if vr > 1e-12 else 0.0
            within = np.abs(ci - cj) <= threshold
            sim = (within | missing_mask).astype(float)
        R *= sim
    return R


def compute_gamma_FRIC(
    X: pd.DataFrame,
    y: pd.Series,
    B: List[int],
    attr_types: Dict[str, str],
    sigma: Dict[int, float],
    value_ranges: Dict[int, float] = None,
) -> float:
    """FR-IC dependency degree (He 2022) — fully vectorised.

    R is crisp (0/1). u is in the lower approximation of its class iff
    every v with R(u,v)=1 shares the same label as u.
    Equivalently: u is NOT in lower approx iff there exists v s.t.
      R(u,v)=1  AND  y(v) != y(u)
    gamma = |{u : u in lower approx}| / n
    """
    R = compute_R_FRIC(X, y, B, attr_types, sigma, value_ranges=value_ranges)
    yv = y.values.astype(np.int32)           # (n,)
    # same_class[i,j] = 1 if y[i]==y[j], broadcast O(n²) but fully NumPy
    same_class = (yv[:, None] == yv[None, :])  # (n,n) bool
    # impure[i] = any neighbour with different label
    # R is float 1.0/0.0 — cast to bool
    R_bool = R.astype(bool)                    # (n,n)
    impure = np.any(R_bool & ~same_class, axis=1)  # (n,) bool
    return float(np.sum(~impure) / len(yv))


def greedy_reduct_FRIC(
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict[str, str],
    sigma: Dict[int, float],
    value_ranges: Dict[int, float] = None,
    n_jobs: int = 1,
) -> Tuple[List[int], float]:
    B = list(range(X.shape[1]))
    gamma_best = compute_gamma_FRIC(X, y, B, attr_types, sigma, value_ranges=value_ranges)
    improved = True
    while improved and len(B) > 0:
        improved = False
        if n_jobs > 1 and len(B) > 1:
            def _eval_fric(a):
                B2 = [b for b in B if b != a]
                return a, compute_gamma_FRIC(X, y, B2, attr_types, sigma,
                                             value_ranges=value_ranges)
            scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_eval_fric)(a) for a in B
            )
            # Pick first attribute whose removal keeps gamma unchanged
            for a, g2 in scores:
                if np.isclose(g2, gamma_best):
                    B = [b for b in B if b != a]
                    gamma_best = g2
                    improved = True
                    break
        else:
            for a in list(B):
                B2 = [b for b in B if b != a]
                g2 = compute_gamma_FRIC(X, y, B2, attr_types, sigma,
                                        value_ranges=value_ranges)
                if np.isclose(g2, gamma_best):
                    B = B2
                    gamma_best = g2
                    improved = True
                    break
    return B, float(gamma_best)


def compute_thresholds_Zhou(
    X: pd.DataFrame, attr_types: Dict[str, str]
) -> Dict[int, float]:
    """Zhou 2023: threshold for continuous attr = std(attr) * 0.5."""
    thresholds = {}
    for i, col in enumerate(X.columns):
        if attr_types[col] == "continuous":
            s = X[col].astype(float)
            std = s.std(skipna=True)
            thresholds[i] = float(std) * 0.5 if not pd.isna(std) else 0.0
        else:
            thresholds[i] = 0.0  # unused for categorical
    return thresholds


def compute_BSM(
    X: pd.DataFrame,
    B: List[int],
    attr_types: Dict[str, str],
    thresholds: Dict[int, float],
) -> np.ndarray:
    """Binary Similarity Matrix for Zhou 2023.

    BSM[i][j] = 1 if x_i similar x_j on B.
    Similar on attr a:
      - missing (NaN) on either side → similar
      - categorical: exact equality
      - continuous: |vi - vj| <= threshold_a
    """
    n = len(X)
    if len(B) == 0:
        return np.ones((n, n), dtype=int)
    arr = X.values
    BSM = np.ones((n, n), dtype=int)
    for a in B:
        col = arr[:, a]
        ci = col[:, None]
        cj = col[None, :]
        # missing on either side → keep similar (skip)
        missing_mask = pd.isna(ci) | pd.isna(cj)
        if attr_types[X.columns[a]] == "continuous":
            th = thresholds.get(a, 0.0)
            diff_mask = (~missing_mask) & (np.abs(ci - cj) > th)
        else:
            diff_mask = (~missing_mask) & (ci != cj)
        BSM[diff_mask] = 0
    return BSM


def attr_significance_Zhou(
    X: pd.DataFrame,
    a: int,
    R: List[int],
    attr_types: Dict[str, str],
    thresholds: Dict[int, float],
) -> int:
    """Forward significance: change in BSM when adding attr a to R."""
    BSM_R = compute_BSM(X, R, attr_types, thresholds)
    BSM_Ra = compute_BSM(X, R + [a], attr_types, thresholds)
    return int(np.sum(BSM_Ra) - np.sum(BSM_R))


def greedy_reduct_Zhou(
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict[str, str],
) -> Tuple[List[int], float]:
    """Forward greedy reduct following Zhou 2023 (BSM-based)."""
    thresholds = compute_thresholds_Zhou(X, attr_types)
    all_attrs = list(range(X.shape[1]))
    gamma_full = compute_gamma_tolerance(X, y, all_attrs, attr_types)

    R: List[int] = []
    remaining = list(all_attrs)

    while remaining:
        best_a = max(
            remaining,
            key=lambda a: attr_significance_Zhou(X, a, R, attr_types, thresholds),
        )
        R.append(best_a)
        remaining.remove(best_a)
        gamma_R = compute_gamma_tolerance(X, y, R, attr_types)
        if gamma_R >= gamma_full:
            break

    return R, float(gamma_R)


def _classification_metrics(y_train: np.ndarray, y_test: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    acc = accuracy_score(y_test, pred)
    if len(np.unique(y_train)) == 2:
        minority = sorted(np.unique(y_train))[0]
        f1 = f1_score(y_test, pred, pos_label=minority)
    else:
        f1 = f1_score(y_test, pred, average="macro")
    labels = np.unique(y_train)
    recalls = recall_score(y_test, pred, average=None, labels=labels, zero_division=0)
    gmean = float(scipy_gmean(np.maximum(recalls, 1e-12)))
    return {"accuracy": float(acc), "f1": float(f1), "gmean": gmean}


def evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reduct: List[int],
    classifier: str = "knn",
    k: int = 5,
) -> Dict[str, float]:
    """Evaluate precomputed reduct with KNN, RBF-SVM, or Gaussian Naive Bayes."""
    if len(reduct) == 0:
        reduct = list(range(X_train.shape[1]))
    types = X_train.attrs.get("attr_types")
    assert types is not None, "v4: attribute types missing on X_train (attrs lost)"
    cols = [X_train.columns[i] for i in reduct]
    num = [c for c in cols if types.get(c) == "continuous"]
    cat = [c for c in cols if types.get(c) != "continuous"]
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    parts = []
    if num:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), num))
    if cat:
        parts.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                           OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat))
    ct = ColumnTransformer(parts)
    Xtr_imp = ct.fit_transform(X_train[cols])
    Xte_imp = ct.transform(X_test[cols])

    clf_name = classifier.lower()
    if clf_name == "knn":
        clf = KNeighborsClassifier(n_neighbors=k)
    elif clf_name == "svm":
        clf = SVC(kernel="rbf", gamma="scale")
    elif clf_name in ("nb", "naive_bayes"):
        clf = GaussianNB()
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    clf.fit(Xtr_imp, y_train.values)
    pred = clf.predict(Xte_imp)
    return _classification_metrics(y_train.values, y_test.values, pred)


def evaluate_knn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reduct: List[int],
    k: int = 3,
) -> Dict[str, float]:
    return evaluate(X_train, y_train, X_test, y_test, reduct, classifier="knn", k=k)


def compute_sigma_and_range(X: pd.DataFrame, attr_types: Dict[str, str]) -> Tuple[Dict[int, float], Dict[int, float]]:
    sigma, ranges = {}, {}
    for i, col in enumerate(X.columns):
        if attr_types[col] == "continuous":
            s = X[col].astype(float)
            std = s.std(skipna=True)
            sigma[i] = float(std) if not pd.isna(std) else 1.0
            mn, mx = s.min(skipna=True), s.max(skipna=True)
            ranges[i] = float(mx - mn) if not (pd.isna(mn) or pd.isna(mx)) else 1.0
        else:
            sigma[i] = 1.0
            ranges[i] = 1.0
    return sigma, ranges


def mean_std(vals: List[float]) -> Dict[str, float]:
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}


def summarize_folds(
    folds: List[Dict],
    gamma_key: str,
    include_runtime: bool = False,
) -> Dict[str, Dict[str, float]]:
    out = {
        "gamma": mean_std([f[gamma_key] for f in folds]),
        "reduct_size": mean_std([len(f["reduct_indices"]) for f in folds]),
        "accuracy": mean_std([f["accuracy"] for f in folds]),
        "f1": mean_std([f["f1"] for f in folds]),
        "gmean": mean_std([f["gmean"] for f in folds]),
    }
    if include_runtime and folds and "runtime_seconds" in folds[0]:
        out["runtime_seconds"] = mean_std([f["runtime_seconds"] for f in folds])
    return out


def consensus_and_stability(folds: List[Dict]) -> Tuple[List[int], float]:
    reducts = [tuple(f["reduct_indices"]) for f in folds]
    inter = set(reducts[0]) if reducts else set()
    for r in reducts[1:]:
        inter &= set(r)
    stab = Counter(reducts).most_common(1)[0][1] / len(reducts)
    return sorted(inter), float(stab)


def run_single_dataset(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict[str, str],
    output_json: str,
    k_knn: int = 5,
    include_zhou: bool = True,
) -> Dict:
    X = preprocess_minmax(X, attr_types)
    dataset_report(dataset_name, y, X)
    sigma_all, ranges_all = compute_sigma_and_range(X, attr_types)

    # Delta search on full dataset.
    delta_search = []
    best_delta, best_gamma = DELTAS[0], -1.0
    for d in DELTAS:
        red, g = greedy_reduct_JFRS(X, y, sigma_all, d, attr_types, mu_mode="gaussian", value_ranges=ranges_all)
        delta_search.append(
            {
                "delta": float(d),
                "gamma_soft": float(g),
                "reduct_indices": [int(i) for i in red],
                "reduct_names": [X.columns[i] for i in red],
                "reduct_size": len(red),
            }
        )
        if g > best_gamma:
            best_delta, best_gamma = d, g

    # Compare Gaussian vs Linear using best delta.
    mu_comparison = {}
    for mu in ["gaussian", "linear"]:
        red, g = greedy_reduct_JFRS(X, y, sigma_all, best_delta, attr_types, mu_mode=mu, value_ranges=ranges_all)
        cv_mu = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs = []
        for tr, te in cv_mu.split(X, y):
            metrics = evaluate_knn(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], red, k=3)
            accs.append(metrics["accuracy"])
        mu_comparison[mu] = {
            "gamma_soft": float(g),
            "reduct_size": len(red),
            "reduct_indices": [int(i) for i in red],
            "reduct_names": [X.columns[i] for i in red],
            "accuracy": float(np.mean(accs)),
        }
    best_mu = max(mu_comparison, key=lambda m: (mu_comparison[m]["gamma_soft"], mu_comparison[m]["accuracy"]))

    # 5-fold main CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tol_folds, fric_folds, zhou_folds, jfrs_folds = [], [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        sigma_tr, range_tr = compute_sigma_and_range(Xtr, attr_types)

        tol_red, tol_g = greedy_reduct_tolerance(Xtr, ytr, attr_types)
        tol_m = evaluate_knn(Xtr, ytr, Xte, yte, tol_red, k=k_knn)
        tol_folds.append(
            {
                "fold": fold,
                "reduct_indices": [int(i) for i in tol_red],
                "reduct_names": [X.columns[i] for i in tol_red],
                "gamma": float(tol_g),
                **tol_m,
            }
        )

        fric_red, fric_g = greedy_reduct_FRIC(Xtr, ytr, attr_types, sigma_tr)
        fric_m = evaluate_knn(Xtr, ytr, Xte, yte, fric_red, k=k_knn)
        fric_folds.append(
            {
                "fold": fold,
                "reduct_indices": [int(i) for i in fric_red],
                "reduct_names": [X.columns[i] for i in fric_red],
                "gamma_fric": float(fric_g),
                **fric_m,
            }
        )

        if include_zhou:
            zhou_red, zhou_g = greedy_reduct_Zhou(Xtr, ytr, attr_types)
            zhou_m = evaluate_knn(Xtr, ytr, Xte, yte, zhou_red, k=k_knn)
            zhou_folds.append(
                {
                    "fold": fold,
                    "reduct_indices": [int(i) for i in zhou_red],
                    "reduct_names": [X.columns[i] for i in zhou_red],
                    "gamma_zhou": float(zhou_g),
                    **zhou_m,
                }
            )

        j_red, j_g = greedy_reduct_JFRS(
            Xtr, ytr, sigma_tr, best_delta, attr_types, mu_mode=best_mu, value_ranges=range_tr
        )
        j_m = evaluate_knn(Xtr, ytr, Xte, yte, j_red, k=k_knn)
        jfrs_folds.append(
            {
                "fold": fold,
                "reduct_indices": [int(i) for i in j_red],
                "reduct_names": [X.columns[i] for i in j_red],
                "gamma_soft": float(j_g),
                **j_m,
            }
        )

    tol_cons, tol_stab = consensus_and_stability(tol_folds)
    fric_cons, fric_stab = consensus_and_stability(fric_folds)
    j_cons, j_stab = consensus_and_stability(jfrs_folds)
    tol_mean = summarize_folds(tol_folds, gamma_key="gamma")
    fric_mean = summarize_folds(fric_folds, gamma_key="gamma_fric")
    j_mean = summarize_folds(jfrs_folds, gamma_key="gamma_soft")

    if include_zhou:
        zhou_cons, zhou_stab = consensus_and_stability(zhou_folds)
        zhou_mean = summarize_folds(zhou_folds, gamma_key="gamma_zhou")

    print(f"\n[{dataset_name}] best_delta={best_delta:.2f}, best_mu={best_mu}")
    print("-" * 90)
    print(f"{'Model':<12} | {'γ':>10} | {'Reduct':>6} | {'Acc':>7} | {'F1':>7} | {'Gmean':>7}")
    print("-" * 90)
    print(
        f"{'Tolerance':<12} | {tol_mean['gamma']['mean']:>10.4f} | "
        f"{tol_mean['reduct_size']['mean']:>6.1f} | "
        f"{tol_mean['accuracy']['mean']:>7.4f} | "
        f"{tol_mean['f1']['mean']:>7.4f} | "
        f"{tol_mean['gmean']['mean']:>7.4f}"
    )
    print(
        f"{'FR-IC':<12} | {fric_mean['gamma']['mean']:>10.4f} | "
        f"{fric_mean['reduct_size']['mean']:>6.1f} | "
        f"{fric_mean['accuracy']['mean']:>7.4f} | "
        f"{fric_mean['f1']['mean']:>7.4f} | "
        f"{fric_mean['gmean']['mean']:>7.4f}"
    )
    if include_zhou:
        print(
            f"{'Zhou 2023':<12} | {zhou_mean['gamma']['mean']:>10.4f} | "
            f"{zhou_mean['reduct_size']['mean']:>6.1f} | "
            f"{zhou_mean['accuracy']['mean']:>7.4f} | "
            f"{zhou_mean['f1']['mean']:>7.4f} | "
            f"{zhou_mean['gmean']['mean']:>7.4f}"
        )
    print(
        f"{'JFRS':<12} | {j_mean['gamma']['mean']:>10.4f} | "
        f"{j_mean['reduct_size']['mean']:>6.1f} | "
        f"{j_mean['accuracy']['mean']:>7.4f} | "
        f"{j_mean['f1']['mean']:>7.4f} | "
        f"{j_mean['gmean']['mean']:>7.4f}"
    )
    print("-" * 90)
    reduct_msg = f"Fold1 reducts | Tol: {tol_folds[0]['reduct_names']} | FR-IC: {fric_folds[0]['reduct_names']}"
    if include_zhou:
        reduct_msg += f" | Zhou: {zhou_folds[0]['reduct_names']}"
    reduct_msg += f" | JFRS: {jfrs_folds[0]['reduct_names']}"
    print(reduct_msg)

    result = {
        "dataset": dataset_name,
        "attribute_names": X.columns.tolist(),
        "attribute_types": attr_types,
        "tolerance": {
            "folds": tol_folds,
            "consensus_reduct_indices": tol_cons,
            "consensus_reduct_names": [X.columns[i] for i in tol_cons],
            "reduct_stability": tol_stab,
            "mean": tol_mean,
        },
        "FRIC": {
            "folds": fric_folds,
            "consensus_reduct_indices": fric_cons,
            "consensus_reduct_names": [X.columns[i] for i in fric_cons],
            "reduct_stability": fric_stab,
            "mean": fric_mean,
        },
        "JFRS": {
            "delta_search": delta_search,
            "best_delta": float(best_delta),
            "best_mu": best_mu,
            "mu_comparison": mu_comparison,
            "folds": jfrs_folds,
            "consensus_reduct_indices": j_cons,
            "consensus_reduct_names": [X.columns[i] for i in j_cons],
            "reduct_stability": j_stab,
            "mean": j_mean,
        },
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved: {output_json}")
    return result


def load_hepatitis() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    df = pd.read_csv(HEPATITIS_URL, header=None, names=HEPATITIS_COLUMNS, na_values="?")
    df = df.apply(pd.to_numeric, errors="coerce")
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])
    attr_types = {c: ("continuous" if c in HEPATITIS_CONTINUOUS else "categorical") for c in X.columns}
    return X, y, attr_types


def load_horse_colic() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    # UCI horse-colic.data has 28 columns; outcome is column index 22 (1/2/3).
    df = pd.read_csv(HORSE_COLIC_URL, header=None, sep=r"\s+", na_values="?", engine="python")
    df = df.apply(pd.to_numeric, errors="coerce")
    df.columns = [f"Attr{i}" for i in range(1, df.shape[1] + 1)]
    target_col = "Attr23"  # zero-based col 22
    df = df.dropna(subset=[target_col]).copy()
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    X = X.drop(columns=["Attr3", "Attr24", "Attr25", "Attr26", "Attr27"])  # v4 (= results_v3 data)
    assert X.shape[1] == 22
    attr_types = build_attr_types_horse(X)
    return X, y, attr_types


def load_cleveland() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    """Load Cleveland Heart Disease dataset (UCI)."""
    col_names = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "target",
    ]
    df = pd.read_csv(CLEVELAND_URL, header=None, names=col_names, na_values="?")
    df = df.apply(pd.to_numeric, errors="coerce")
    # Binary: 0 = no disease, 1 = disease (original 1,2,3,4 → 1)
    df["target"] = (df["target"] > 0).astype(int)
    y = df["target"].astype(int)
    X = df.drop(columns=["target"])
    attr_types = {
        "age": "continuous",
        "sex": "categorical",
        "cp": "categorical",
        "trestbps": "continuous",
        "chol": "continuous",
        "fbs": "categorical",
        "restecg": "categorical",
        "thalach": "continuous",
        "exang": "categorical",
        "oldpeak": "continuous",
        "slope": "categorical",
        "ca": "continuous",
        "thal": "categorical",
    }
    return X, y, attr_types


def main() -> None:
    Path(".").mkdir(exist_ok=True)

    Xh, yh, th = load_hepatitis()
    run_single_dataset("Hepatitis", Xh, yh, th, "results_hepatitis.json", k_knn=3)

    Xc, yc, tc = load_horse_colic()
    run_single_dataset("Horse Colic", Xc, yc, tc, "results_horse_colic.json", k_knn=3)

    Xcl, ycl, tcl = load_cleveland()
    run_single_dataset(
        "Cleveland", Xcl, ycl, tcl,
        "results_cleveland.json",
        k_knn=5, include_zhou=False,
    )


if __name__ == "__main__":
    main()
