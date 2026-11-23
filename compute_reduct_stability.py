"""Cross-fold reduct selection stability (mean pairwise Jaccard) for five methods.

Uses the same 5-fold outer CV (seed 42) and reduction pipelines as the main paper.
Outputs reviewer_reduct_stability.json and prints a LaTeX table fragment.
"""
import json
from itertools import combinations
from typing import Dict, List, Set

import numpy as np
from sklearn.model_selection import StratifiedKFold

from run_all_datasets import tune_delta_by_gmean, DELTAS
from paths import OUTPUT, result_file
from run_reviewer_experiments import (
    LOADERS,
    greedy_reduct,
    make_builders,
    zhou_reduct,
)
from prototype_medical_compare import (
    compute_sigma_and_range,
    greedy_reduct_tolerance,
    greedy_reduct_FRIC,
    preprocess_minmax,
)

METHODS = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS"]
FRFS_DELTA = 0.20


def jaccard(a: Set[int], b: Set[int]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    if not u:
        return 1.0
    return len(a & b) / len(u)


def mean_pairwise_jaccard(sets: List[Set[int]]) -> float:
    if len(sets) < 2:
        return 1.0
    vals = [jaccard(a, b) for a, b in combinations(sets, 2)]
    return float(np.mean(vals))


def exact_match_rate(sets: List[Set[int]]) -> float:
    if not sets:
        return 1.0
    from collections import Counter
    tuples = [tuple(sorted(s)) for s in sets]
    return Counter(tuples).most_common(1)[0][1] / len(tuples)


def run_one_dataset(name: str, loader) -> Dict[str, Dict[str, float]]:
    X, y, attr_types = loader()
    X = preprocess_minmax(X, attr_types)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_sets: Dict[str, List[Set[int]]] = {m: [] for m in METHODS}

    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        builders = make_builders(Xtr, attr_types, sigma, ranges)

        tol_red, _ = greedy_reduct_tolerance(Xtr, ytr, attr_types)
        fold_sets["Tol-RS"].append(set(tol_red))

        fric_red, _ = greedy_reduct_FRIC(Xtr, ytr, attr_types, sigma, value_ranges=ranges)
        fold_sets["FR-IC"].append(set(fric_red))

        zhou_red, _ = zhou_reduct(Xtr, ytr, attr_types)
        fold_sets["Zhou-RS"].append(set(zhou_red))

        frfs_red, _ = greedy_reduct(builders["minFRS"], ytr, FRFS_DELTA, Xtr.shape[1])
        fold_sets["FRFS"].append(set(frfs_red))

        best_delta = tune_delta_by_gmean(
            Xtr, ytr, attr_types, DELTAS, k_knn=5, inner_seed=100 + fold
        )
        cofrs_red, _ = greedy_reduct(builders["COFRS"], ytr, best_delta, Xtr.shape[1])
        fold_sets["COFRS"].append(set(cofrs_red))

    out = {}
    for m in METHODS:
        sets = fold_sets[m]
        inter = set.intersection(*sets) if sets else set()
        mean_size = float(np.mean([len(s) for s in sets]))
        out[m] = {
            "jaccard": mean_pairwise_jaccard(sets),
            "exact_match": exact_match_rate(sets),
            "intersection_size": len(inter),
            "mean_reduct_size": mean_size,
            "intersection_fraction": len(inter) / mean_size if mean_size > 0 else 0.0,
        }
    print(
        f"{name:16}  "
        + "  ".join(f"{m[:4]}={out[m]['jaccard']:.2f}" for m in METHODS)
    )
    return out


def latex_table(all_results: Dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-fold reduct selection stability (5-fold CV, seed 42). "
        r"Jacc.: mean pairwise Jaccard similarity of selected attribute sets across folds "
        r"(1 = identical reduct every fold); "
        r"Exact: fraction of folds sharing the same reduct; "
        r"Int./$|R|$: size of the fold-wise intersection divided by mean reduct size. "
        r"\textbf{Bold}: best Jacc.\ per dataset.}",
        r"\label{tab:reduct_stability}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Dataset & Tol-RS & \fRIC & Zhou-RS & FRFS & COFRS \\",
        r"\midrule",
    ]
    keys = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS"]
    means = {k: [] for k in keys}
    for ds, row in all_results.items():
        best = max(row[k]["jaccard"] for k in keys)
        cells = []
        for k in keys:
            v = row[k]["jaccard"]
            means[k].append(v)
            s = f"{v:.2f}"
            if abs(v - best) < 1e-9:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        ds_tex = ds.replace("_", r"\_")
        lines.append(ds_tex + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\tabaggseparator",
        r"\tabaggrow & "
        + " & ".join(f"{np.mean(means[k]):.2f}" for k in keys)
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    all_results = {}
    for name, loader in LOADERS:
        all_results[name] = run_one_dataset(name, loader)
    json.dump(all_results, open(result_file("reviewer_reduct_stability.json"), "w"), indent=2)
    print("\nSaved results/reviewer_reduct_stability.json")
    tex = latex_table(all_results)
    tex_path = OUTPUT / "reviewer_reduct_stability.tex"
    tex_path.write_text(tex)
    print(f"Saved {tex_path}")


if __name__ == "__main__":
    main()
