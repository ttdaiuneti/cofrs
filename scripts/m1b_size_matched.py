"""M1b — Size-matched controls (referee Major point M1).

For every dataset and every outer fold we know k = |B*_COFRS| (the size of the
COFRS reduct at the per-fold tuned delta*).  We then build two size-matched
controls of the SAME size k and compare them to COFRS:

  (1) Random control        : 30 random attribute subsets of size k, averaged.
  (2) Truncated baselines    : forward-greedy top-k attributes under each
                               baseline's OWN significance/gamma criterion
                               (Tol-RS, FR-IC, Zhou-RS, FRFS).

Metrics: accuracy, f1, gmean with kNN (k=5).  Reducts, folds, seeds are the
SAME as the main pipeline (outer StratifiedKFold seed 42; per-fold delta* read
back from results_final_11datasets.json so no re-tuning is needed).

A Wilcoxon signed-rank test across the 11 datasets (mean-over-folds) tests
whether COFRS beats each control.  If COFRS does NOT beat the random control,
the central claim (it selects the *right* attributes, not just *few*) fails.

Output: results/m1b_size_matched.json  and  a console summary.
"""
import os, json, itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

from paths import result_file
from prototype_medical_compare import (
    preprocess_minmax, compute_sigma_and_range,
    compute_gamma_tolerance, compute_gamma_FRIC,
    compute_thresholds_Zhou, attr_significance_Zhou,
    greedy_reduct_JFRS, evaluate,
)
from run_reviewer_experiments import make_builders
from prototype_medical_compare import compute_gamma_soft
from prototype_medical_compare import load_hepatitis, load_horse_colic, load_cleveland
from datasets import (
    load_pima, load_credit,
    load_automobile, load_mammographic, load_cylinder_bands, load_congressional,
    load_heart_hungarian, load_hypothyroid,
)

LOADERS = [
    ("Hepatitis", load_hepatitis), ("Horse_Colic", load_horse_colic),
    ("Cleveland", load_cleveland), ("Pima", load_pima), ("Credit", load_credit),
    ("Automobile", load_automobile), ("Mammographic", load_mammographic),
    ("Cylinder_Bands", load_cylinder_bands), ("Congressional", load_congressional),
    ("Heart_Hungarian", load_heart_hungarian), ("Hypothyroid", load_hypothyroid),
]
METRICS = ["accuracy", "f1", "gmean"]
N_RANDOM = 30
K_KNN = 5
RNG_BASE = 20260714

# per-fold delta* read back from the main results (keeps COFRS identical)
_MAIN = json.load(open(result_file("results_final_11datasets.json")))
DELTA_PER_FOLD = {r["dataset"]: r["delta_per_fold"] for r in _MAIN["results"]}


def _forward_topk_gamma(gamma_fn, n_attrs, k):
    """Generic forward-greedy: add the attribute that maximises gamma_fn(B) until |B|=k."""
    B, remaining = [], list(range(n_attrs))
    while len(B) < k and remaining:
        best_a = max(remaining, key=lambda a: gamma_fn(B + [a]))
        B.append(best_a)
        remaining.remove(best_a)
    return B


def _truncated_baselines(Xtr, ytr, attr_types, sigma, ranges, k):
    """Top-k attributes under each baseline's own criterion (size-matched)."""
    n = Xtr.shape[1]
    out = {}
    # Tol-RS: forward by tolerance gamma
    out["Tol-RS"] = _forward_topk_gamma(
        lambda B: compute_gamma_tolerance(Xtr, ytr, B, attr_types), n, k)
    # FR-IC: forward by FR-IC gamma
    out["FR-IC"] = _forward_topk_gamma(
        lambda B: compute_gamma_FRIC(Xtr, ytr, B, attr_types, sigma, value_ranges=ranges), n, k)
    # Zhou-RS: forward by Zhou attribute significance (independent of gamma stop)
    thr = compute_thresholds_Zhou(Xtr, attr_types)
    B, remaining = [], list(range(n))
    while len(B) < k and remaining:
        best_a = max(remaining, key=lambda a: attr_significance_Zhou(Xtr, a, B, attr_types, thr))
        B.append(best_a); remaining.remove(best_a)
    out["Zhou-RS"] = B
    # FRFS (min-aggregation, Dubois-Prade): forward by dependency of min-relation
    bmin = make_builders(Xtr, attr_types, sigma, ranges)["minFRS"]
    def _dep_min(B):
        if not B:
            return 0.0
        R = bmin(B)
        return compute_gamma_soft(R, ytr, 0.0)  # dependency degree, no delta floor
    out["FRFS"] = _forward_topk_gamma(_dep_min, n, k)
    return out


def run_dataset(name, X, y, attr_types):
    X = preprocess_minmax(X, attr_types)
    col = X.columns.tolist()
    n_attrs = X.shape[1]
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    dpf = DELTA_PER_FOLD[name]

    fold_rows = []  # each: {k, cofrs:{}, random:{}, trunc:{method:{}}}
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        delta = dpf[fold]

        # COFRS reduct at the stored delta* (identical to main pipeline)
        cofrs_red, _ = greedy_reduct_JFRS(
            Xtr, ytr, sigma, delta, attr_types, mu_mode="gaussian",
            value_ranges=ranges, n_jobs=1)
        k = max(1, len(cofrs_red))
        cofrs_m = evaluate(Xtr, ytr, Xte, yte, cofrs_red, classifier="knn", k=K_KNN)

        # Random control: 30 subsets of size k
        rng = np.random.default_rng(RNG_BASE + fold * 101 + hash(name) % 1000)
        rand_metrics = {m: [] for m in METRICS}
        for _ in range(N_RANDOM):
            sub = list(rng.choice(n_attrs, size=k, replace=False))
            mm = evaluate(Xtr, ytr, Xte, yte, sub, classifier="knn", k=K_KNN)
            for m in METRICS:
                rand_metrics[m].append(mm[m])
        rand_m = {m: float(np.mean(rand_metrics[m])) for m in METRICS}

        # Truncated size-matched baselines
        trunc = _truncated_baselines(Xtr, ytr, attr_types, sigma, ranges, k)
        trunc_m = {meth: evaluate(Xtr, ytr, Xte, yte, idx, classifier="knn", k=K_KNN)
                   for meth, idx in trunc.items()}

        fold_rows.append({"fold": fold, "k": k, "delta": delta,
                          "cofrs": cofrs_m, "random": rand_m, "trunc": trunc_m})
        print(f"  [{name}] fold {fold} k={k} d={delta:.2f} "
              f"COFRS g={cofrs_m['gmean']:.3f} rand g={rand_m['gmean']:.3f} "
              f"Tol={trunc_m['Tol-RS']['gmean']:.3f} FRFS={trunc_m['FRFS']['gmean']:.3f}")

    # per-dataset mean over folds
    def _mean(sel):
        return {m: float(np.mean([sel(fr)[m] for fr in fold_rows])) for m in METRICS}
    summary = {
        "k_mean": float(np.mean([fr["k"] for fr in fold_rows])),
        "cofrs": _mean(lambda fr: fr["cofrs"]),
        "random": _mean(lambda fr: fr["random"]),
        "trunc": {meth: {m: float(np.mean([fr["trunc"][meth][m] for fr in fold_rows]))
                         for m in METRICS}
                  for meth in ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS"]},
    }
    return {"folds": fold_rows, "summary": summary}


def main():
    results = {}
    out_path = result_file("m1b_size_matched.json")
    if os.path.exists(out_path):
        results = json.load(open(out_path))
    for name, loader in LOADERS:
        if name in results:
            print(f"{name:16} (cached, skipping)")
            continue
        print(f"{name:16} running...")
        X, y, attr_types = loader()
        results[name] = run_dataset(name, X, y, attr_types)
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"{name:16} done, saved.")

    # ---- Wilcoxon across datasets (mean over folds) ----
    names = [n for n, _ in LOADERS if n in results]
    print("\n=== Wilcoxon signed-rank across %d datasets (COFRS vs control) ===" % len(names))
    tests = {}
    for m in METRICS:
        cofrs = np.array([results[n]["summary"]["cofrs"][m] for n in names])
        stats_m = {}
        for ctrl in ["random", "Tol-RS", "FR-IC", "Zhou-RS", "FRFS"]:
            if ctrl == "random":
                other = np.array([results[n]["summary"]["random"][m] for n in names])
            else:
                other = np.array([results[n]["summary"]["trunc"][ctrl][m] for n in names])
            diff = cofrs - other
            wins = int((diff > 0).sum()); losses = int((diff < 0).sum())
            if np.allclose(diff, 0):
                W, p = float("nan"), 1.0
            else:
                W, p = wilcoxon(cofrs, other, zero_method="wilcox")
            stats_m[ctrl] = {"cofrs_mean": float(cofrs.mean()),
                             "ctrl_mean": float(other.mean()),
                             "wins": wins, "losses": losses,
                             "W": float(W), "p": float(p)}
            print(f"  {m:8} COFRS {cofrs.mean():.3f} vs {ctrl:8} {other.mean():.3f}  "
                  f"W/L={wins}/{losses}  W={W:.1f} p={p:.4f}")
        tests[m] = stats_m
    results["_wilcoxon"] = tests
    json.dump(results, open(out_path, "w"), indent=2)
    print("\nSaved", out_path)


if __name__ == "__main__":
    main()
