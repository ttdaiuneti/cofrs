"""Run 3 models + Full Set baseline on 8 UCI datasets with nested CV delta tuning.

Dataset selection criterion: only datasets with REAL missing values (>= 1 attr with missing > 0%)
to properly evaluate tolerance-based methods under incomplete information.

Excluded (no missing values):
  - Iris, Breast_Cancer, TicTacToe, Mushroom, Dermatology

Excluded (other reasons):
  - Soybean: multi-class (>2 classes), accuracy < random
  - Balloons: too small (16 samples)
  - Lymphography: Gmean = 0.000 on all models (Class 1: n=2, Class 4: n=4, too rare)

Excluded algorithms:
  - Zhou 2023: only ran on 4/16 datasets (skipped 12/16 due to size threshold).
    Code kept for paper reference as "computationally infeasible for large datasets".
"""
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

warnings.filterwarnings("ignore")

from paths import result_file

# M4 Pro strategy: ONLY 1 level of parallelism to avoid oversubscription
#   Datasets  : sequential (1 at a time)
#   Folds     : parallel   (5 folds simultaneously)
#   Delta tune: sequential (no nested parallel inside fold)
#   Greedy    : sequential (no nested parallel inside fold)
N_JOBS_FOLD = 5
N_JOBS_DELTA = 1
N_JOBS_GREEDY = 1

from prototype_medical_compare import (
    preprocess_minmax,
    greedy_reduct_tolerance,
    greedy_reduct_FRIC,
    greedy_reduct_JFRS,
    evaluate,
    compute_sigma_and_range,
    summarize_folds,
    dataset_report,
    DELTAS,
)
from prototype_medical_compare import load_hepatitis, load_horse_colic, load_cleveland
from datasets import (
    load_pima, load_credit, load_automobile, load_mammographic,
    load_cylinder_bands, load_congressional,
    load_heart_hungarian, load_hypothyroid,
)

# Dataset -> missing rate (%)
MISSING_RATES = {
    "Hepatitis": 5.67,
    "Horse_Colic": 24.35,  # v4: 22 attributes
    "Cleveland": 0.15,
    "Pima": 10.61,
    "Credit": 0.65,
    "Automobile": 1.01,
    "Mammographic": 3.37,
    "Cylinder_Bands": 4.91,
    "Congressional": 5.63,
    "Heart_Hungarian": 20.46,
    "Hypothyroid": 6.74,
}

HIGH_MISSING = ["Hepatitis", "Horse_Colic", "Pima", "Congressional", "Heart_Hungarian", "Hypothyroid"]
LOW_MISSING = ["Cleveland", "Credit", "Automobile", "Mammographic", "Cylinder_Bands"]

CLASSIFIERS = ["knn", "svm", "nb"]


def _timed(func, *args, **kwargs):
    """Call func and return (result, elapsed_seconds)."""
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    return result, elapsed


def _try_one_delta(
    d: float,
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict,
    inner_seed: int,
    k_knn: int,
) -> Tuple[float, float]:
    """Evaluate one delta value via inner 5-fold CV. Returns (delta, mean_gmean)."""
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_seed)
    inner_gmeans = []
    for inner_tr, inner_val in inner_cv.split(X, y):
        Xti, Xvi = X.iloc[inner_tr], X.iloc[inner_val]
        yti, yvi = y.iloc[inner_tr], y.iloc[inner_val]
        sigma, ranges = compute_sigma_and_range(Xti, attr_types)
        red, _ = greedy_reduct_JFRS(
            Xti, yti, sigma, d, attr_types,
            mu_mode="gaussian", value_ranges=ranges,
            n_jobs=N_JOBS_GREEDY,
        )
        m = evaluate(Xti, yti, Xvi, yvi, red, classifier="knn", k=k_knn)
        inner_gmeans.append(m["gmean"])
    return d, float(np.mean(inner_gmeans))


def tune_delta_by_gmean(
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict,
    deltas: List[float],
    k_knn: int = 5,
    inner_seed: int = 100,
) -> float:
    """Inner 5-fold CV: choose delta that maximises mean G-mean. Sequential."""
    best_delta, best_gmean = deltas[0], -1.0
    for d in deltas:
        _, mean_gmean = _try_one_delta(d, X, y, attr_types, inner_seed, k_knn)
        if mean_gmean > best_gmean:
            best_delta, best_gmean = d, mean_gmean
    return float(best_delta)


def _run_one_fold(
    fold: int,
    tr: np.ndarray,
    te: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict,
    col_names: List[str],
    k_knn: int,
) -> Dict:
    """Run all models for one CV fold. Returns dict with all fold results."""
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    ytr, yte = y.iloc[tr], y.iloc[te]
    full_attrs = list(range(Xtr.shape[1]))

    # Tolerance
    (tol_red, tol_g), tol_rt = _timed(greedy_reduct_tolerance, Xtr, ytr, attr_types)
    tol_m = {clf: evaluate(Xtr, ytr, Xte, yte, tol_red, classifier=clf, k=k_knn)
             for clf in CLASSIFIERS}

    # Sigma/ranges shared by FRIC and JFRS
    sigma_tr, range_tr = compute_sigma_and_range(Xtr, attr_types)

    # FR-IC (parallel greedy)
    (fric_red, fric_g), fric_rt = _timed(
        greedy_reduct_FRIC, Xtr, ytr, attr_types, sigma_tr,
        value_ranges=range_tr, n_jobs=N_JOBS_GREEDY
    )
    fric_m = {clf: evaluate(Xtr, ytr, Xte, yte, fric_red, classifier=clf, k=k_knn)
              for clf in CLASSIFIERS}

    # Full Set
    full_m = {clf: evaluate(Xtr, ytr, Xte, yte, full_attrs, classifier=clf, k=k_knn)
              for clf in CLASSIFIERS}

    # JFRS: nested CV delta tuning (parallel over deltas)
    best_delta = tune_delta_by_gmean(
        Xtr, ytr, attr_types, DELTAS, k_knn=k_knn, inner_seed=100 + fold
    )

    # JFRS optimal delta (parallel greedy)
    (j_red, j_g), j_rt = _timed(
        greedy_reduct_JFRS, Xtr, ytr, sigma_tr, best_delta, attr_types,
        mu_mode="gaussian", value_ranges=range_tr, n_jobs=N_JOBS_GREEDY
    )
    j_m = {clf: evaluate(Xtr, ytr, Xte, yte, j_red, classifier=clf, k=k_knn)
           for clf in CLASSIFIERS}

    # JFRS fixed delta = 0.20 (parallel greedy)
    (j_red_f, j_g_f), jf_rt = _timed(
        greedy_reduct_JFRS, Xtr, ytr, sigma_tr, 0.20, attr_types,
        mu_mode="gaussian", value_ranges=range_tr, n_jobs=N_JOBS_GREEDY
    )
    j_m_f = {clf: evaluate(Xtr, ytr, Xte, yte, j_red_f, classifier=clf, k=k_knn)
             for clf in CLASSIFIERS}

    return {
        "tol":  {"fold": fold, "reduct_indices": tol_red,
                 "reduct_names": [col_names[i] for i in tol_red],
                 "gamma": float(tol_g), "runtime_seconds": float(tol_rt),
                 **{clf: tol_m[clf] for clf in CLASSIFIERS}},
        "fric": {"fold": fold, "reduct_indices": fric_red,
                 "reduct_names": [col_names[i] for i in fric_red],
                 "gamma_fric": float(fric_g), "runtime_seconds": float(fric_rt),
                 **{clf: fric_m[clf] for clf in CLASSIFIERS}},
        "full": {"fold": fold, "reduct_indices": full_attrs,
                 "reduct_names": col_names,
                 "gamma": 1.0, "runtime_seconds": 0.0,
                 **{clf: full_m[clf] for clf in CLASSIFIERS}},
        "jfrs": {"fold": fold, "reduct_indices": j_red,
                 "reduct_names": [col_names[i] for i in j_red],
                 "gamma_soft": float(j_g), "delta_used": float(best_delta),
                 "runtime_seconds": float(j_rt),
                 **{clf: j_m[clf] for clf in CLASSIFIERS}},
        "jfrs_fixed": {"fold": fold, "reduct_indices": j_red_f,
                       "reduct_names": [col_names[i] for i in j_red_f],
                       "gamma_soft": float(j_g_f), "delta_used": 0.20,
                       "runtime_seconds": float(jf_rt),
                       **{clf: j_m_f[clf] for clf in CLASSIFIERS}},
        "delta": float(best_delta),
    }


def run_single_dataset(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    attr_types: Dict,
    output_json: str,
    k_knn: int = 5,
) -> Dict:
    """Run Tolerance, FR-IC, JFRS(delta*), JFRS(delta=0.20), Full Set.
    For each reduct: evaluate with KNN, SVM, NB.
    Measure reduct computation time (seconds).
    """
    t_ds_start = time.perf_counter()
    X = preprocess_minmax(X, attr_types)
    dataset_report(name, y, X)
    col_names = X.columns.tolist()

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_splits = list(outer_cv.split(X, y))

    # Run all 5 folds in parallel (only parallelism level)
    fold_results = Parallel(n_jobs=N_JOBS_FOLD, prefer="processes")(
        delayed(_run_one_fold)(fold, tr, te, X, y, attr_types, col_names, k_knn)
        for fold, (tr, te) in enumerate(fold_splits, start=1)
    )

    tol_folds   = [r["tol"]        for r in fold_results]
    fric_folds  = [r["fric"]       for r in fold_results]
    full_folds  = [r["full"]       for r in fold_results]
    jfrs_folds  = [r["jfrs"]       for r in fold_results]
    jfrs_fixed_folds = [r["jfrs_fixed"] for r in fold_results]
    delta_per_fold   = [r["delta"]      for r in fold_results]

    # Summaries per classifier
    def _make_summary(folds, gamma_key):
        out = {}
        for clf in CLASSIFIERS:
            # Temporarily inject metric keys at top level for summarize_folds
            temp = []
            for f in folds:
                entry = dict(f)
                entry["accuracy"] = f[clf]["accuracy"]
                entry["f1"] = f[clf]["f1"]
                entry["gmean"] = f[clf]["gmean"]
                temp.append(entry)
            out[clf] = summarize_folds(temp, gamma_key, include_runtime=True)
        return out

    tol_sum = _make_summary(tol_folds, "gamma")
    fric_sum = _make_summary(fric_folds, "gamma_fric")
    j_sum = _make_summary(jfrs_folds, "gamma_soft")
    j_fixed_sum = _make_summary(jfrs_fixed_folds, "gamma_soft")
    full_sum = _make_summary(full_folds, "gamma")

    most_common_delta = max(set(delta_per_fold), key=delta_per_fold.count)

    # Print table
    print(f"\n[{name}] delta* per fold: {delta_per_fold}  ->  chosen={most_common_delta:.2f}")
    print("-" * 120)
    print(f"{'Model':<18} | {'Clf':>5} | {'γ':>10} | {'Reduct':>6} | {'Time(s)':>8} | {'Acc':>7} | {'F1':>7} | {'Gmean':>7}")
    print("-" * 120)
    for label, summary in [
        ("Tolerance", tol_sum), ("FR-IC", fric_sum),
        ("JFRS(δ*)", j_sum), ("JFRS(δ=0.20)", j_fixed_sum),
        ("Full Set", full_sum),
    ]:
        for clf in CLASSIFIERS:
            s = summary[clf]
            print(
                f"{label:<18} | {clf.upper():>5} | "
                f"{s['gamma']['mean']:>10.4f} | "
                f"{s['reduct_size']['mean']:>6.1f} | "
                f"{s.get('runtime_seconds', {}).get('mean', 0):>8.4f} | "
                f"{s['accuracy']['mean']:>7.4f} | "
                f"{s['f1']['mean']:>7.4f} | "
                f"{s['gmean']['mean']:>7.4f}"
            )
    print("-" * 120)

    result = {
        "dataset": name,
        "missing_rate": MISSING_RATES[name],
        "chosen_delta": float(most_common_delta),
        "delta_per_fold": delta_per_fold,
        "tolerance": tol_sum,
        "FRIC": fric_sum,
        "JFRS": j_sum,
        "JFRS_fixed": j_fixed_sum,
        "FullSet": full_sum,
    }
    t_ds_elapsed = time.perf_counter() - t_ds_start
    result["wall_time_seconds"] = round(t_ds_elapsed, 2)
    with open(output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{name}] wall-clock: {t_ds_elapsed:.1f}s  Saved: {output_json}\n")
    return result


def wtl_table(results: List[Dict]) -> Dict:
    """Win/Tie/Loss: JFRS vs Tolerance and FR-IC."""
    metrics = ["accuracy", "f1", "gmean"]
    baselines = [("Tolerance", "tolerance"), ("FR-IC", "FRIC")]
    wtl = {}
    for metric in metrics:
        wtl[metric] = {}
        for bname, bkey in baselines:
            w, t, l = 0, 0, 0
            for r in results:
                j_val = r["JFRS"]["knn"][metric]["mean"]
                b_val = r[bkey]["knn"][metric]["mean"]
                diff = j_val - b_val
                if diff > 0.01:
                    w += 1
                elif diff < -0.01:
                    l += 1
                else:
                    t += 1
            wtl[metric][bname] = {"win": w, "tie": t, "loss": l}
    return wtl


def friedman_per_group(
    results: List[Dict],
    group_names: List[str],
    group_label: str,
) -> Dict:
    """Run Friedman on a subset of datasets."""
    subset = [r for r in results if r["dataset"] in group_names]
    if len(subset) < 3:
        print(f"\n[{group_label}] Need >= 3 datasets for Friedman (got {len(subset)}). Skipping.")
        return {}

    models = ["Tolerance", "FR-IC", "JFRS(δ*)", "Full Set"]
    keys = ["tolerance", "FRIC", "JFRS", "FullSet"]
    metrics = ["accuracy", "gmean"]
    out = {}

    print(f"\n--- {group_label} ({len(subset)} datasets) ---")
    for metric in metrics:
        samples = []
        for k in keys:
            vals = [r[k]["knn"][metric]["mean"] for r in subset]
            samples.append(vals)
        try:
            stat, p = friedmanchisquare(*samples)
            print(f"  {metric.upper()}: chi2={stat:.4f}, p={p:.6f}")
            out[metric] = {"chi2": float(stat), "p": float(p)}
            if p < 0.05:
                print(f"    Significant!")
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        try:
                            _, w_p = wilcoxon(samples[i], samples[j])
                            sig = "***" if w_p < 0.01 else "**" if w_p < 0.05 else ""
                            print(f"      {models[i]} vs {models[j]}: p={w_p:.6f} {sig}")
                        except Exception as e:
                            print(f"      {models[i]} vs {models[j]}: error={e}")
            else:
                print(f"    Not significant (p >= 0.05).")
        except Exception as e:
            print(f"  {metric.upper()}: Error={e}")
    return out


def run_all():
    Path(".").mkdir(exist_ok=True)

    loaders = [
        ("Hepatitis",      load_hepatitis),
        ("Horse_Colic",    load_horse_colic),
        ("Cleveland",      load_cleveland),
        ("Pima",           load_pima),
        ("Credit",         load_credit),
        ("Automobile",     load_automobile),
        ("Mammographic",   load_mammographic),
        ("Cylinder_Bands", load_cylinder_bands),
        ("Congressional",  load_congressional),
        ("Heart_Hungarian", load_heart_hungarian),
        ("Hypothyroid",     load_hypothyroid),
    ]

    print("Dataset list (11 datasets with real missing values):")
    for name, _ in loaders:
        print(f"  {name}")
    print()

    all_results = []
    # Pre-load all datasets
    print("Loading datasets...")
    loaded = []
    for name, loader in loaders:
        try:
            X, y, attr_types = loader()
            loaded.append((name, X, y, attr_types))
        except Exception as e:
            import traceback
            print(f"ERROR loading {name}: {e}")
            traceback.print_exc()

    # Run datasets SEQUENTIALLY — avoid oversubscription
    t_all_start = time.perf_counter()
    all_results = []
    for name, X, y, attr_types in tqdm(loaded, desc="Datasets"):
        r = run_single_dataset(
            name, X, y, attr_types,
            str(result_file(f"results_{name.lower()}.json")), k_knn=5
        )
        if r is not None:
            all_results.append(r)

    t_all_elapsed = time.perf_counter() - t_all_start
    print(f"\nTotal wall-clock time: {t_all_elapsed:.1f}s ({t_all_elapsed/60:.1f} min)")

    # ===== SUMMARY TABLE =====
    print("\n" + "=" * 140)
    print("SUMMARY TABLE  (Tolerance, FR-IC, JFRS(δ*), JFRS(δ=0.20), Full Set — 8 datasets)")
    print("=" * 140)
    print(
        f"{'Dataset':<18} | {'Model':<16} | {'Clf':>5} | {'δ*':>6} | {'γ':>8} | "
        f"{'Red':>4} | {'Time(s)':>8} | {'Acc':>7} | {'F1':>7} | {'Gmean':>7}"
    )
    print("-" * 140)
    for r in all_results:
        d_star = r.get("chosen_delta", float("nan"))
        for m, key in [
            ("Tol", "tolerance"), ("FR-IC", "FRIC"),
            ("JFRS(δ*)", "JFRS"), ("JFRS(δ=0.20)", "JFRS_fixed"),
            ("FullSet", "FullSet"),
        ]:
            for clf in CLASSIFIERS:
                s = r[key][clf]
                delta_str = f"{d_star:.2f}" if m == "JFRS(δ*)" and clf == "knn" else ""
                time_s = s.get("runtime_seconds", {}).get("mean", 0)
                print(
                    f"{r['dataset']:<18} | {m:<16} | {clf.upper():>5} | {delta_str:>6} | "
                    f"{s['gamma']['mean']:>8.4f} | "
                    f"{s['reduct_size']['mean']:>4.1f} | "
                    f"{time_s:>8.4f} | "
                    f"{s['accuracy']['mean']:>7.4f} | "
                    f"{s['f1']['mean']:>7.4f} | "
                    f"{s['gmean']['mean']:>7.4f}"
                )
    print("=" * 140)

    # ===== W/T/L TABLE =====
    wtl = wtl_table(all_results)
    print("\n" + "=" * 60)
    print("WIN/TIE/LOSS  (JFRS vs baseline, KNN, threshold=0.01)")
    print("=" * 60)
    print(f"{'Metric':<10} | {'vs Baseline':<12} | Win | Tie | Loss")
    print("-" * 60)
    for metric in ["accuracy", "f1", "gmean"]:
        for baseline in ["Tolerance", "FR-IC"]:
            v = wtl[metric][baseline]
            print(f"{metric.upper():<10} | {baseline:<12} | {v['win']:>3} | {v['tie']:>3} | {v['loss']:>4}")
    print("=" * 60)

    # ===== RUNTIME SUMMARY =====
    print("\n" + "=" * 80)
    print("REDUCT COMPUTATION TIME (seconds, mean ± std over 5 folds)")
    print("=" * 80)
    print(f"{'Dataset':<18} | {'Tolerance':>18} | {'FR-IC':>18} | {'JFRS(δ*)':>18}")
    print("-" * 80)
    for r in all_results:
        t = r["tolerance"]["knn"].get("runtime_seconds", {})
        f = r["FRIC"]["knn"].get("runtime_seconds", {})
        j = r["JFRS"]["knn"].get("runtime_seconds", {})
        print(
            f"{r['dataset']:<18} | "
            f"{t.get('mean', 0):>8.4f} ± {t.get('std', 0):>6.4f} | "
            f"{f.get('mean', 0):>8.4f} ± {f.get('std', 0):>6.4f} | "
            f"{j.get('mean', 0):>8.4f} ± {j.get('std', 0):>6.4f}"
        )
    print("=" * 80)

    # ===== FRIEDMAN PER GROUP =====
    print("\n" + "=" * 80)
    print("FRIEDMAN TEST PER GROUP (KNN)")
    print("=" * 80)
    high_stats = friedman_per_group(all_results, HIGH_MISSING, "HIGH MISSING")
    low_stats = friedman_per_group(all_results, LOW_MISSING, "LOW MISSING")

    # ===== SAVE results_final.json =====
    final_output = {
        "datasets": [{"name": r["dataset"], "missing_rate": r["missing_rate"]} for r in all_results],
        "results": all_results,
        "wtl": wtl,
        "friedman_high": high_stats,
        "friedman_low": low_stats,
    }
    with open(result_file("results_final_11datasets.json"), "w") as f:
        json.dump(final_output, f, indent=2)
    print("\nSaved: results/results_final_11datasets.json")


if __name__ == "__main__":
    run_all()
