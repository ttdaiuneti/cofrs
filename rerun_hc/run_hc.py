"""Re-run of the Horse_Colic experiments (22 attributes) with the stock code, unchanged.

Usage: PYTHONHASHSEED=0 python3 run_hc.py STEP [STEP ...]
STEPs (run in this order; 'main' must come first because e3/e4/m1b read its delta):
  main      run_all_datasets.run_single_dataset  (Tol-RS, Tol-RS_tau, COFRS, COFRS_fixed, Full)
  e234      run_reviewer_experiments.run_e2/run_e3/run_e4 (COFRS-min, ablation, delta sensitivity)
  e1b       scripts/e1b_zhou_bao.py main (Zhou-RS)
  e1c       scripts/e1c_zhou_bao_sens.py main
  m6        scripts/m6_baselines.py main (Jensen-Shen FRFS; the old NETR column is superseded)
  m6b       scripts/m6b_netr_wu.py main (NETR, Wu et al. 2024)
  m1b       scripts/m1b_size_matched.py run_dataset, then e1d_zhou_bao_aux part (2)
  sens      scripts/baseline_sensitivity.py run_dataset
  stab      compute_reduct_stability.run_one_dataset
  perfold   per-fold accuracy/F1/G-mean and reducts for every method (extra file)
All stock modules are imported after hc_common has swapped in the cleaned loader.
"""
import hc_common as H  # noqa: F401  (must be first)
import json
import os
import sys
import time

import numpy as np

HC = "Horse_Colic"
OUT = H.HC_DIR


def jdump(obj, name):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2)
    print("wrote", os.path.join(OUT, name), flush=True)


def only_hc(lst):
    lst[:] = [x for x in lst if x[0] == HC]
    assert len(lst) == 1



# --------------------------------------------------------------------------- #
def step_main():
    import run_all_datasets as R
    from joblib import Parallel
    X, y, t = H.assert_clean()
    miss = round(float(X.isna().mean().mean() * 100), 2)
    print("missing rate over 22 attributes: %.2f%% (stock constant 19.84 was over 27)" % miss)
    R.MISSING_RATES[HC] = miss
    captured = []
    RealParallel = R.Parallel

    class RecParallel:
        def __init__(self, *a, **k):
            self.p = RealParallel(*a, **k)

        def __call__(self, it):
            res = self.p(it)
            captured.append(res)
            return res

    R.Parallel = RecParallel
    r = R.run_single_dataset(HC, X, y, t, os.path.join(OUT, "results_horse_colic.json"), k_knn=5)
    # one-dataset stand-in for results_final_11datasets.json, read by e3/e4/m1b via get_chosen_delta / DELTA_PER_FOLD
    jdump({"datasets": [{"name": HC, "missing_rate": miss}], "results": [r],
           "note": "single-dataset file written by rerun_hc; wtl/friedman are recomputed in build_results_v3.py"},
          "results_final_11datasets.json")
    folds = captured[0]
    jdump({"columns": list(X.columns), "fold_results": folds}, "_main_fold_results_raw.json")


def step_e234():
    import run_reviewer_experiments as RE
    only_hc(RE.LOADERS)
    RE.run_e2()
    # e2 runtime file (stored as reviewer_e2_frfs_runtime.json in results/; no stock script writes it)
    RE.run_e3()
    RE.run_e4()


def step_e1b():
    import e1b_zhou_bao as E
    only_hc(E.LOADERS)
    E.OUTD = OUT
    E.OUTF = os.path.join(OUT, "e1b_zhou_bao.json")
    E.main()


def step_e1c():
    import e1c_zhou_bao_sens as E
    only_hc(E.LOADERS)
    E.OUTF = os.path.join(OUT, "e1c_zhou_bao_sens.json")
    E.main()


def step_m6():
    import m6_baselines as M6
    only_hc(M6.LOADERS)
    assert os.path.abspath(M6.OUT) == os.path.join(OUT, "m6_baselines.json"), M6.OUT
    M6.main()


def step_m6b():
    import m6b_netr_wu as N
    only_hc(N.LOADERS)
    N.OUTD = OUT
    N.OUTF = os.path.join(OUT, "m6b_netr_wu.json")
    N.main()


def step_m1b():
    assert os.environ.get("PYTHONHASHSEED") is not None, "set PYTHONHASHSEED (m1b uses hash(name) for the random control)"
    import m1b_size_matched as MB
    only_hc(MB.LOADERS)
    assert MB.DELTA_PER_FOLD[HC] and os.path.abspath(str(MB.result_file("x"))).startswith(OUT)
    X, y, t = MB.LOADERS[0][1]()
    res = MB.run_dataset(HC, X, y, t)
    jdump({HC: res}, "m1b_size_matched.json")  # same as MB.main() minus the cross-dataset Wilcoxon
    # e1d part (2): Zhou-RS size-matched, k read from the NEW m1b result
    import e1d_zhou_bao_aux as E1D
    only_hc(E1D.LOADERS)
    E1D.RES = OUT
    E1D.NEW = OUT
    E1D.wilcoxon = lambda *a, **k: (float("nan"), float("nan"))  # one dataset: test is meaningless, recomputed in build
    E1D.run_m1b()
    z = json.load(open(os.path.join(OUT, "m1b_zhou_bao.json")))
    z.pop("_wilcoxon", None)
    jdump(z, "m1b_zhou_bao.json")


def step_sens():
    import baseline_sensitivity as BS
    only_hc(BS.M6.LOADERS)
    X, y, at = BS.M6.LOADERS[0][1]()
    jdump({HC: BS.run_dataset(HC, X, y, at)}, "baseline_sensitivity.json")


def step_stab():
    import compute_reduct_stability as CRS
    import run_reviewer_experiments as RE
    only_hc(RE.LOADERS)
    captured = []
    orig = CRS.mean_pairwise_jaccard

    def rec(sets):
        captured.append([sorted(s) for s in sets])
        return orig(sets)

    CRS.mean_pairwise_jaccard = rec
    out = {HC: CRS.run_one_dataset(HC, RE.LOADERS[0][1])}
    jdump(out, "reviewer_reduct_stability.json")
    jdump({"methods": CRS.METHODS, "fold_sets_indices": dict(zip(CRS.METHODS, captured))}, "_stability_fold_sets_raw.json")


# --------------------------------------------------------------------------- #
def step_perfold():
    """Per-fold metrics and reducts for every method (wraps the stock functions)."""
    import run_reviewer_experiments as RE
    import m6_baselines as M6
    import m6b_netr_wu as N
    from sklearn.model_selection import StratifiedKFold
    from prototype_medical_compare import preprocess_minmax, compute_sigma_and_range, evaluate
    CL = ["knn", "svm", "nb"]
    ME = ["accuracy", "f1", "gmean"]
    X0, y, at = H.assert_clean()
    X = preprocess_minmax(X0, at)
    cols = list(X.columns)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    main_raw = json.load(open(os.path.join(OUT, "_main_fold_results_raw.json")))
    assert main_raw["columns"] == cols

    def new_method():
        return {"reducts": [], "reduct_sizes": [], "runtime_seconds": [],
                "per_fold": {c: {m: [] for m in ME} for c in CL}}

    def add(M_, red_idx, Xtr, ytr, Xte, yte, rt=None):
        M_["reducts"].append([cols[i] for i in red_idx])
        M_["reduct_sizes"].append(len(red_idx))
        if rt is not None:
            M_["runtime_seconds"].append(rt)
        for c in CL:
            r = evaluate(Xtr, ytr, Xte, yte, red_idx, classifier=c, k=5)
            for m in ME:
                M_["per_fold"][c][m].append(r[m])

    methods = {}
    # --- main pipeline (captured fold results; reduct names stored by the stock code) ---
    for tag, key in [("Tol-RS", "tol"), ("Tol-RS_tau", "fric"), ("COFRS", "jfrs"),
                     ("COFRS_fixed_0.20", "jfrs_fixed"), ("Full", "full")]:
        M_ = new_method()
        for fr in main_raw["fold_results"]:
            e = fr[key]
            M_["reducts"].append(e["reduct_names"])
            M_["reduct_sizes"].append(len(e["reduct_indices"]))
            M_["runtime_seconds"].append(e["runtime_seconds"])
            for c in CL:
                for m in ME:
                    M_["per_fold"][c][m].append(e[c][m])
            if "delta_used" in e:
                M_.setdefault("delta_used", []).append(e["delta_used"])
        methods[tag] = M_
    # --- COFRS-min (e2: min-aggregation backward elimination, delta 0.20) ---
    M_ = new_method()
    M_["delta"] = 0.20
    M_["runtime_greedy_only"] = []
    M_["runtime_with_builders"] = []
    for tr, te in splits:
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        sigma, ranges = compute_sigma_and_range(Xtr, at)
        t0 = time.perf_counter()
        b = RE.make_builders(Xtr, at, sigma, ranges)["minFRS"]
        t1 = time.perf_counter()
        red, _ = RE.greedy_reduct(b, ytr, 0.20, Xtr.shape[1])
        t2 = time.perf_counter()
        M_["runtime_greedy_only"].append(t2 - t1)
        M_["runtime_with_builders"].append(t2 - t0)
        add(M_, red, Xtr, ytr, Xte, yte, rt=t2 - t1)
    methods["COFRS-min"] = M_
    # --- Zhou-RS (Zhou and Bao 2023): stored by the stock script, copy and add per-fold SVM/NB/F1 already present ---
    z = json.load(open(os.path.join(OUT, "e1b_zhou_bao.json")))[HC]
    M_ = new_method()
    for f in z["folds"]:
        M_["reducts"].append(f["reduct"])
        M_["reduct_sizes"].append(f["size"])
        for c in CL:
            for m in ME:
                M_["per_fold"][c][m].append(f[c][m])
    M_["empty_reduct_folds"] = [f["fold"] for f in z["folds"] if f["size"] == 0]
    M_["runtime_seconds_mean_std"] = z["runtime_seconds"]
    methods["Zhou-RS"] = M_
    # --- FRFS (Jensen-Shen) as in m6_baselines.run_dataset (sigma/ranges from the FULL data, as in the stock code) ---
    M_ = new_method()
    sigma_f, ranges_f = compute_sigma_and_range(X, at)
    for tr, te in splits:
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        arr = Xtr.to_numpy()
        SIM = M6._fuzzy_sim(arr, at, cols, sigma_f, ranges_f)
        t0 = time.perf_counter()
        red, _ = M6._forward_quickreduct(lambda B: M6._frfs_gamma(SIM, B, ytr), Xtr.shape[1])
        rt = time.perf_counter() - t0
        add(M_, red, Xtr, ytr, Xte, yte, rt=rt)
    methods["FRFS"] = M_
    # --- NETR (Wu et al. 2024, tuned delta) from m6b output, evaluated with the three classifiers ---
    nw = json.load(open(os.path.join(OUT, "m6b_netr_wu.json")))[HC]["tuned"]
    M_ = new_method()
    M_["delta_used"] = []
    for (tr, te), row in zip(splits, nw):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        idx = [cols.index(a) for a in row["reduct"]]
        add(M_, idx, Xtr, ytr, Xte, yte, rt=row["time"])
        M_["delta_used"].append(row["delta"])
    methods["NETR"] = M_
    jdump({"dataset": HC, "columns": cols, "outer_cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
           "delta_per_fold_main": [fr["delta"] for fr in main_raw["fold_results"]],
           "methods": methods}, "horse_colic_perfold.json")


STEPS = {"main": step_main, "e234": step_e234, "e1b": step_e1b, "e1c": step_e1c, "m6": step_m6, "m6b": step_m6b,
         "m1b": step_m1b, "sens": step_sens, "stab": step_stab, "perfold": step_perfold}

if __name__ == "__main__":
    for s in sys.argv[1:]:
        t0 = time.perf_counter()
        print("=" * 30, "STEP", s, flush=True)
        STEPS[s]()
        print("=" * 30, "STEP", s, "done in %.1fs" % (time.perf_counter() - t0), flush=True)
