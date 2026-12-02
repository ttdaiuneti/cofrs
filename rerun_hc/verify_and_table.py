"""Verification (a), (b) and the before/after table (c) for the Horse_Colic re-run."""
import hc_common as H  # noqa: F401
import json
import math
import os

import numpy as np

CODE = H.CODE
HC = "Horse_Colic"
V2, V3, HCD = (os.path.join(CODE, d) for d in ("results_v2", "results_v3", "results_hc"))
L = lambda d, f: json.load(open(os.path.join(d, f)))

# ------------------------------------------------------------------ (a) re-run one method on one fold
import run_all_datasets as R
from sklearn.model_selection import StratifiedKFold
from prototype_medical_compare import preprocess_minmax, compute_sigma_and_range, evaluate, greedy_reduct_JFRS, greedy_reduct_tolerance

X0, y, at = H.assert_clean()
X = preprocess_minmax(X0, at)
cols = list(X.columns)
pf = L(HCD, "horse_colic_perfold.json")
fold = 2  # 0-based -> fold number 3
tr, te = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))[fold]
Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
sigma, ranges = compute_sigma_and_range(Xtr, at)
d_star = R.tune_delta_by_gmean(Xtr, ytr, at, R.DELTAS, k_knn=5, inner_seed=100 + (fold + 1))
red, g = greedy_reduct_JFRS(Xtr, ytr, sigma, d_star, at, mu_mode="gaussian", value_ranges=ranges, n_jobs=1)
m = {c: evaluate(Xtr, ytr, Xte, yte, red, classifier=c, k=5) for c in ("knn", "svm", "nb")}
P = pf["methods"]["COFRS"]
okA = (d_star == pf["delta_per_fold_main"][fold]) and ([cols[i] for i in red] == P["reducts"][fold]) and all(
    m[c][k] == P["per_fold"][c][k][fold] for c in m for k in ("accuracy", "f1", "gmean"))
print("(a) COFRS fold 3 re-run: delta*=%.2f (stored %.2f), |R|=%d, knn acc=%.6f (stored %.6f) -> %s" % (
    d_star, pf["delta_per_fold_main"][fold], len(red), m["knn"]["accuracy"], P["per_fold"]["knn"]["accuracy"][fold],
    "IDENTICAL" if okA else "MISMATCH"))
tol, _ = greedy_reduct_tolerance(Xtr, ytr, at)
mt = evaluate(Xtr, ytr, Xte, yte, tol, classifier="knn", k=5)
T = pf["methods"]["Tol-RS"]
print("    Tol-RS fold 3: reduct %s knn acc=%.6f gmean=%.6f -> %s" % (
    [cols[i] for i in tol], mt["accuracy"], mt["gmean"],
    "IDENTICAL" if ([cols[i] for i in tol] == T["reducts"][fold] and mt["accuracy"] == T["per_fold"]["knn"]["accuracy"][fold]
                    and mt["gmean"] == T["per_fold"]["knn"]["gmean"][fold]) else "MISMATCH"))
# per-fold file vs stock summary files (means and std, ddof=1)
main = [r for r in L(HCD, "results_final_11datasets.json")["results"] if r["dataset"] == HC][0]
chk = []
for tag, key in [("Tol-RS", "tolerance"), ("Tol-RS_tau", "FRIC"), ("COFRS", "JFRS"), ("COFRS_fixed_0.20", "JFRS_fixed"), ("Full", "FullSet")]:
    for c in ("knn", "svm", "nb"):
        for k in ("accuracy", "f1", "gmean"):
            v = pf["methods"][tag]["per_fold"][c][k]
            chk.append(math.isclose(np.mean(v), main[key][c][k]["mean"], abs_tol=1e-12) and math.isclose(np.std(v, ddof=1), main[key][c][k]["std"], abs_tol=1e-12))
e2 = L(HCD, "reviewer_e2_frfs.json")[HC]; zh = L(HCD, "e1b_zhou_bao.json")[HC]
for c in ("knn", "svm", "nb"):
    for k in ("accuracy", "f1", "gmean"):
        chk.append(math.isclose(np.mean(pf["methods"]["COFRS-min"]["per_fold"][c][k]), e2["classifiers"][c][k]["mean"], abs_tol=1e-12))
        chk.append(math.isclose(np.mean(pf["methods"]["Zhou-RS"]["per_fold"][c][k]), zh["classifiers"][c][k]["mean"], abs_tol=1e-12))
m6 = L(HCD, "m6_baselines.json")[HC]["FRFS_JS"]; nw = L(HCD, "m6b_netr_wu.json")[HC]["tuned"]
chk.append(math.isclose(np.mean(pf["methods"]["FRFS"]["per_fold"]["knn"]["accuracy"]), m6["acc"], abs_tol=1e-12))
chk.append(math.isclose(np.mean(pf["methods"]["FRFS"]["per_fold"]["knn"]["gmean"]), m6["gmean"], abs_tol=1e-12))
chk.append(math.isclose(np.mean(pf["methods"]["NETR"]["per_fold"]["knn"]["accuracy"]), np.mean([f["acc"] for f in nw]), abs_tol=1e-12))
chk.append(math.isclose(np.mean(pf["methods"]["NETR"]["per_fold"]["knn"]["gmean"]), np.mean([f["gmean"] for f in nw]), abs_tol=1e-12))
print("    horse_colic_perfold.json vs stock summaries: %d/%d agree" % (sum(chk), len(chk)))

# ------------------------------------------------------------------ (b) other 10 datasets byte-identical
others = [d for d in ["Hepatitis", "Cleveland", "Pima", "Credit", "Automobile", "Mammographic", "Cylinder_Bands",
                      "Congressional", "Heart_Hungarian", "Hypothyroid"]]
nbad, nchk = 0, 0
for f in sorted(os.listdir(V2)):
    if f == "rank_results.json":
        continue  # cross-dataset aggregate, recomputed
    a, b = L(V2, f), L(V3, f)
    if f == "results_final_11datasets.json":
        ea = {r["dataset"]: r for r in a["results"]}; eb = {r["dataset"]: r for r in b["results"]}
        for d in others:
            nchk += 1; nbad += json.dumps(ea[d]) != json.dumps(eb[d])
        da = {x["name"]: x for x in a["datasets"]}; db = {x["name"]: x for x in b["datasets"]}
        for d in others:
            nchk += 1; nbad += json.dumps(da[d]) != json.dumps(db[d])
    elif f.startswith("results_") and f.endswith(".json"):
        nchk += 1
        same = open(os.path.join(V2, f), "rb").read() == open(os.path.join(V3, f), "rb").read()
        nbad += (not same) if f != "results_horse_colic.json" else 0
    elif f == "reviewer_e5_missing.json":
        nchk += 1; nbad += open(os.path.join(V2, f), "rb").read() != open(os.path.join(V3, f), "rb").read()
    elif isinstance(a, dict):
        for d in others:
            nchk += 1; nbad += json.dumps(a[d]) != json.dumps(b[d])
print("(b) per-dataset entries of the 10 other datasets: %d checks, %d differ (byte-level json.dumps / file bytes)" % (nchk, nbad))
v2h = [f for f in sorted(os.listdir(V2)) if f.endswith(".json")]
changed_files = [f for f in v2h if open(os.path.join(V2, f), "rb").read() != open(os.path.join(V3, f), "rb").read()]
print("    files whose bytes differ from v2:", changed_files)
for f in ["results_automobile.json", "results_cleveland.json", "results_hepatitis.json", "reviewer_e5_missing.json"]:
    assert open(os.path.join(V2, f), "rb").read() == open(os.path.join(V3, f), "rb").read()

# ------------------------------------------------------------------ (c) before / after table
def table(dirn):
    main = {r["dataset"]: r for r in L(dirn, "results_final_11datasets.json")["results"]}[HC]
    z = L(dirn, "reviewer_e1_zhou.json")[HC]; e2 = L(dirn, "reviewer_e2_frfs.json")[HC]; m6 = L(dirn, "m6_baselines.json")[HC]
    rows = []
    def add(name, size, kacc, kg, sacc, sg):
        rows.append((name, size, kacc, kg, sacc, sg))
    for name, key in [("Tol-RS", "tolerance"), ("Tol-RS_tau", "FRIC")]:
        r = main[key]; add(name, r["knn"]["reduct_size"]["mean"], r["knn"]["accuracy"]["mean"], r["knn"]["gmean"]["mean"], r["svm"]["accuracy"]["mean"], r["svm"]["gmean"]["mean"])
    add("Zhou-RS", z["reduct_size"]["mean"], z["classifiers"]["knn"]["accuracy"]["mean"], z["classifiers"]["knn"]["gmean"]["mean"], z["classifiers"]["svm"]["accuracy"]["mean"], z["classifiers"]["svm"]["gmean"]["mean"])
    add("COFRS-min (e2)", e2["reduct_size"]["mean"], e2["classifiers"]["knn"]["accuracy"]["mean"], e2["classifiers"]["knn"]["gmean"]["mean"], e2["classifiers"]["svm"]["accuracy"]["mean"], e2["classifiers"]["svm"]["gmean"]["mean"])
    r = main["JFRS"]; add("COFRS (delta*)", r["knn"]["reduct_size"]["mean"], r["knn"]["accuracy"]["mean"], r["knn"]["gmean"]["mean"], r["svm"]["accuracy"]["mean"], r["svm"]["gmean"]["mean"])
    r = main["FullSet"]; add("Full", r["knn"]["reduct_size"]["mean"], r["knn"]["accuracy"]["mean"], r["knn"]["gmean"]["mean"], r["svm"]["accuracy"]["mean"], r["svm"]["gmean"]["mean"])
    f = m6["FRFS_JS"]; add("FRFS (Jensen-Shen)", f["size"], f["acc"], f["gmean"], float("nan"), float("nan"))
    n = m6["NETR"]; add("NETR", n["size"], n["acc"], n["gmean"], float("nan"), float("nan"))
    nA = main["FullSet"]["knn"]["reduct_size"]["mean"]
    dpf = main["delta_per_fold"]
    # floor: smallest reduct size reachable = ceil(delta*|A|); counted against the per-fold COFRS reduct sizes
    # (reduct_size per fold taken from the per-fold reducts)
    return rows, main, nA, dpf


def floor_folds(dirn, nA, dpf, sizes):
    fl = [math.ceil(d * nA - 1e-12) for d in dpf]
    return fl, sum(int(s == f) for s, f in zip(sizes, fl))


old_rows, old_main, nA_o, dpf_o = table(V2)
new_rows, new_main, nA_n, dpf_n = table(V3)
print("\n(c) before (27 attributes, results_v2) -> after (22 attributes, results_v3), Horse_Colic")
print("%-20s %-15s %-15s %-15s %-15s %-15s" % ("method", "|R|", "kNN acc", "kNN G-mean", "SVM acc", "SVM G-mean"))
for o, n in zip(old_rows, new_rows):
    f = lambda a, b: "%.3f->%.3f" % (a, b) if not (math.isnan(a) or math.isnan(b)) else "-"
    print("%-20s %-15s %-15s %-15s %-15s %-15s" % (o[0], f(o[1], n[1]).replace(".000", ""), f(o[2], n[2]), f(o[3], n[3]), f(o[4], n[4]), f(o[5], n[5])))
# COFRS per-fold sizes: new from per-fold file; old from the Full reducts is unavailable -> old floor counted from
# ceil(delta*|A|) with stored mean size and per-fold deltas (per-fold sizes of the old run are recomputed below)
pfm = pf["methods"]["COFRS"]
fl_n, nfl_n = floor_folds(V3, nA_n, dpf_n, pfm["reduct_sizes"])
print("\nCOFRS delta*: old per fold %s (chosen %.2f) | new per fold %s (chosen %.2f)" % (dpf_o, old_main["chosen_delta"], dpf_n, new_main["chosen_delta"]))
print("COFRS new per-fold |R| %s ; floor ceil(delta*|A|) with |A|=%d: %s ; folds at the floor: %d/5" % (pfm["reduct_sizes"], nA_n, fl_n, nfl_n))
# old per-fold sizes: recomputed from the old-data re-run (identical to stored results, see compare_old_repro)
oldrepro = os.environ.get("OLD_REPRO_DIR")
if oldrepro:
    rawo = L(oldrepro, "_main_fold_results_raw.json")["fold_results"]
    so = [len(fr["jfrs"]["reduct_indices"]) for fr in rawo]
    fl_o, nfl_o = floor_folds(V2, nA_o, dpf_o, so)
    print("COFRS old per-fold |R| %s ; floor with |A|=%d: %s ; folds at the floor: %d/5" % (so, nA_o, fl_o, nfl_o))
print("COFRS fixed delta=0.20: old |R|=%.1f knn acc %.3f gmean %.3f -> new |R|=%.1f acc %.3f gmean %.3f" % (
    old_main["JFRS_fixed"]["knn"]["reduct_size"]["mean"], old_main["JFRS_fixed"]["knn"]["accuracy"]["mean"], old_main["JFRS_fixed"]["knn"]["gmean"]["mean"],
    new_main["JFRS_fixed"]["knn"]["reduct_size"]["mean"], new_main["JFRS_fixed"]["knn"]["accuracy"]["mean"], new_main["JFRS_fixed"]["knn"]["gmean"]["mean"]))
mo, mn = L(V2, "m1b_size_matched.json")[HC], L(V3, "m1b_size_matched.json")[HC]
print("\nsize-matched (kNN, mean over folds): old k_mean=%.1f new k_mean=%.1f" % (mo["summary"]["k_mean"], mn["summary"]["k_mean"]))
for key in ["cofrs", "random"]:
    print("  %-8s acc %.3f->%.3f  F1 %.3f->%.3f  G-mean %.3f->%.3f" % (key, mo["summary"][key]["accuracy"], mn["summary"][key]["accuracy"], mo["summary"][key]["f1"], mn["summary"][key]["f1"], mo["summary"][key]["gmean"], mn["summary"][key]["gmean"]))
for key in ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS"]:
    a, b = mo["summary"]["trunc"][key], mn["summary"]["trunc"][key]
    print("  %-8s acc %.3f->%.3f  F1 %.3f->%.3f  G-mean %.3f->%.3f" % (key, a["accuracy"], b["accuracy"], a["f1"], b["f1"], a["gmean"], b["gmean"]))
print("  per-fold k: old %s new %s" % ([f["k"] for f in mo["folds"]], [f["k"] for f in mn["folds"]]))
print("\n(floor = ceil(delta*|A|): with R = sum of per-attribute similarities / |A| and similarities <= 1, a subset smaller than this has empty granules, gamma = 0, so the tau guard stops there)")
