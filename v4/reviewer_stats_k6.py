"""Recompute ranks + Friedman + Wilcoxon for ALL SIX methods
(Tol-RS, FR-IC, Zhou-RS, FRFS, COFRS, Full).

Merges the main 11-dataset run with the reviewer Zhou-RS and FRFS runs,
uses scipy rankdata (average) for proper tie handling, and writes
rank_results.json consumed by generate_cd_diagrams.py.
"""
import json
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

from paths import result_file

DATASETS = [
    "Hepatitis", "Horse_Colic", "Cleveland", "Pima", "Credit", "Automobile",
    "Mammographic", "Cylinder_Bands", "Congressional", "Heart_Hungarian",
    "Hypothyroid",
]

main = json.load(open(result_file("results_final_11datasets.json")))
zhou = json.load(open(result_file("reviewer_e1_zhou.json")))
frfs = json.load(open(result_file("reviewer_e2_frfs.json")))
frfs_rt = json.load(open(result_file("reviewer_e2_frfs_runtime.json")))

main_by_ds = {e["dataset"]: e for e in main["results"]}

# method label -> accessor for (clf, metric) classification mean
def cls_mean(method, ds, clf, metric):
    if method == "Tol-RS":
        return main_by_ds[ds]["tolerance"][clf][metric]["mean"]
    if method == "FR-IC":
        return main_by_ds[ds]["FRIC"][clf][metric]["mean"]
    if method == "COFRS":
        return main_by_ds[ds]["JFRS"][clf][metric]["mean"]
    if method == "Full":
        return main_by_ds[ds]["FullSet"][clf][metric]["mean"]
    if method == "Zhou-RS":
        return zhou[ds]["classifiers"][clf][metric]["mean"]
    if method == "FRFS":
        return frfs[ds]["classifiers"][clf][metric]["mean"]
    raise KeyError(method)

def reduct_mean(method, ds):
    if method == "Tol-RS":
        return main_by_ds[ds]["tolerance"]["knn"]["reduct_size"]["mean"]
    if method == "FR-IC":
        return main_by_ds[ds]["FRIC"]["knn"]["reduct_size"]["mean"]
    if method == "COFRS":
        return main_by_ds[ds]["JFRS"]["knn"]["reduct_size"]["mean"]
    if method == "Zhou-RS":
        return zhou[ds]["reduct_size"]["mean"]
    if method == "FRFS":
        return frfs[ds]["reduct_size"]["mean"]
    raise KeyError(method)

def runtime_mean(method, ds):
    if method == "Tol-RS":
        return main_by_ds[ds]["tolerance"]["knn"]["runtime_seconds"]["mean"]
    if method == "FR-IC":
        return main_by_ds[ds]["FRIC"]["knn"]["runtime_seconds"]["mean"]
    if method == "COFRS":
        return main_by_ds[ds]["JFRS"]["knn"]["runtime_seconds"]["mean"]
    if method == "Zhou-RS":
        return zhou[ds]["runtime_seconds"]["mean"]
    if method == "FRFS":
        return frfs_rt[ds]["mean"]
    raise KeyError(method)

CLS_METHODS = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS", "Full"]
RED_METHODS = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS"]

rank_results = {}

def avg_ranks(matrix, higher_better):
    """matrix: list of rows (one per dataset), each row a list of values.
    Returns average rank per column (1 = best)."""
    R = []
    for row in matrix:
        arr = np.array(row, dtype=float)
        # rank so that 1 = best
        rk = rankdata(-arr if higher_better else arr, method="average")
        R.append(rk)
    return np.mean(R, axis=0)

print("=" * 64)
print("AVERAGE RANKS (1 = best)  —  six methods")
print("=" * 64)

for clf in ("knn", "svm"):
    for metric in ("accuracy", "f1", "gmean"):
        matrix = [[cls_mean(m, ds, clf, metric) for m in CLS_METHODS] for ds in DATASETS]
        ar = avg_ranks(matrix, higher_better=True)
        rank_results[f"{clf},{metric}"] = dict(zip(CLS_METHODS, ar.tolist()))
        print(f"\n{clf} {metric}:")
        for m, r in zip(CLS_METHODS, ar):
            print(f"  {m:8}: {r:.3f}")

mat = [[reduct_mean(m, ds) for m in RED_METHODS] for ds in DATASETS]
ar = avg_ranks(mat, higher_better=False)
rank_results["both,reduct"] = dict(zip(RED_METHODS, ar.tolist()))
print("\nreduct |R|:")
for m, r in zip(RED_METHODS, ar):
    print(f"  {m:8}: {r:.3f}")

mat = [[runtime_mean(m, ds) for m in RED_METHODS] for ds in DATASETS]
ar = avg_ranks(mat, higher_better=False)
rank_results["both,runtime"] = dict(zip(RED_METHODS, ar.tolist()))
print("\nruntime (s):")
for m, r in zip(RED_METHODS, ar):
    print(f"  {m:8}: {r:.3f}")

# ── Friedman tests ───────────────────────────────────────────────
print("\n" + "=" * 64)
print("FRIEDMAN TESTS")
print("=" * 64)
def friedman_for(methods, getter):
    cols = [[getter(m, ds) for ds in DATASETS] for m in methods]
    return friedmanchisquare(*cols)

for clf in ("knn", "svm"):
    for metric in ("accuracy", "f1", "gmean"):
        st, p = friedman_for(CLS_METHODS, lambda m, ds: cls_mean(m, ds, clf, metric))
        tag = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  {clf} {metric:9} (k=6): chi2={st:7.3f}  p={p:.4f} {tag}")

st, p = friedman_for(RED_METHODS, reduct_mean)
print(f"  reduct_size   (k=5): chi2={st:7.3f}  p={p:.4f} "
      + ("***" if p < 0.001 else "*" if p < 0.05 else "ns"))
st, p = friedman_for(RED_METHODS, runtime_mean)
print(f"  runtime       (k=5): chi2={st:7.3f}  p={p:.4f} "
      + ("***" if p < 0.001 else "*" if p < 0.05 else "ns"))

# ── Wilcoxon: COFRS reduct size vs each baseline (Holm correction) ──
print("\n" + "=" * 64)
print("WILCOXON signed-rank — reduct size, COFRS vs each baseline")
print("=" * 64)
cofrs_r = [reduct_mean("COFRS", ds) for ds in DATASETS]
pvals = {}
for base in ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS"]:
    bvals = [reduct_mean(base, ds) for ds in DATASETS]
    try:
        st, p = wilcoxon(cofrs_r, bvals)
    except ValueError:
        st, p = float("nan"), 1.0
    pvals[base] = p

# Holm-Bonferroni
order = sorted(pvals, key=lambda k: pvals[k])
m = len(order)
holm = {}
prev = 0.0
for i, base in enumerate(order):
    adj = min(1.0, (m - i) * pvals[base])
    adj = max(adj, prev)  # enforce monotonicity
    holm[base] = adj
    prev = adj
for base in ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS"]:
    raw = pvals[base]
    adj = holm[base]
    tag = "*" if adj < 0.05 else "ns"
    print(f"  COFRS vs {base:8}: raw p={raw:.4f}  Holm-adj p={adj:.4f} {tag}")

json.dump(rank_results, open(result_file("rank_results.json"), "w"), indent=2)
print("\nSaved rank_results.json (six methods)")
