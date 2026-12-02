"""Build code/results_v3/ = code/results_v2/ with every Horse_Colic entry replaced by the re-run on
22 attributes (code/results_hc/), and every cross-dataset aggregate that depends on it recomputed.

Conventions follow scripts/build_results_v2.py (copied, not changed):
  - an empty Zhou-Bao reduct is counted as |C| attributes (|C| = FullSet reduct size of the main run);
  - Zhou-RS Wilcoxon in m1b: exact two-sided signed-rank p, zero differences dropped;
  - non-Zhou Wilcoxon in m1b: scipy.stats.wilcoxon(cofrs, other, zero_method="wilcox") as in m1b_size_matched.main;
  - std ddof=1 (as in the stock mean_std);
  - rank_results: ties averaged, lower is better for size/runtime (same code as build_results_v2).
wtl and friedman blocks of results_final_11datasets.json are recomputed with run_all_datasets.wtl_table /
friedman_per_group (the stock functions).

Usage:
  python3 build_results_v3.py                      # results_v2 + results_hc -> results_v3
  python3 build_results_v3.py --selftest SCRATCH   # rebuild v2 from v2 (old Horse_Colic) into SCRATCH and
                                                   # require every file to be byte-identical to results_v2
"""
import hc_common as H  # noqa: F401
import argparse
import contextlib
import io
import json
import os
import shutil
import sys
from collections import Counter
from itertools import combinations, product

import numpy as np
from scipy import stats as st
from scipy.stats import wilcoxon

CODE = H.CODE
HC = "Horse_Colic"
DS = ["Hepatitis", "Horse_Colic", "Cleveland", "Pima", "Credit", "Automobile", "Mammographic",
      "Cylinder_Bands", "Congressional", "Heart_Hungarian", "Hypothyroid"]
METRICS = ["accuracy", "f1", "gmean"]


def jl(d, f):
    return json.load(open(os.path.join(d, f)))


def indent_of(path):
    with open(path) as f:
        f.readline()
        line = f.readline()
    return len(line) - len(line.lstrip(" "))


def jw(obj, path, indent):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


# ---------------------------------------------------------------------------------------------- #
class Inputs:
    """Where the Horse_Colic entries come from. Two modes: new (results_hc) and selftest (old data)."""

    def __init__(self, hc_dir=None, old_new_dir=None, src=None):
        self.hc, self.on, self.src = hc_dir, old_new_dir, src
        self.selftest = hc_dir is None
        if self.selftest:
            L = lambda d, f: jl(d, f)
            self.main_entry = [r for r in L(src, "results_final_11datasets.json")["results"] if r["dataset"] == HC][0]
            self.e2 = L(src, "reviewer_e2_frfs.json")[HC]
            self.e2rt = L(src, "reviewer_e2_frfs_runtime.json")[HC]
            self.e3 = L(src, "reviewer_e3_ablation.json")[HC]
            self.e4 = L(src, "reviewer_e4_delta.json")[HC]
            self.m6_frfs = L(src, "m6_baselines.json")[HC]["FRFS_JS"]
            self.m6b = L(old_new_dir, "m6b_netr_wu.json")[HC]
            self.e1b = L(old_new_dir, "e1b_zhou_bao.json")[HC]
            self.e1c = L(old_new_dir, "e1c_zhou_bao_sens.json")[HC]
            self.sens = L(old_new_dir, "baseline_sensitivity.json")[HC]
            self.m1b_main = L(src, "m1b_size_matched.json")[HC]
            self.m1b_zhou = L(old_new_dir, "m1b_zhou_bao.json")[HC]
            self.stab = L(src, "reviewer_reduct_stability.json")[HC]
        else:
            L = lambda f: jl(hc_dir, f)
            self.main_entry = [r for r in L("results_final_11datasets.json")["results"] if r["dataset"] == HC][0]
            self.e2 = L("reviewer_e2_frfs.json")[HC]
            pf = L("horse_colic_perfold.json")["methods"]["COFRS-min"]["runtime_greedy_only"]
            self.e2rt = {"mean": float(np.mean(pf)), "std": float(np.std(pf, ddof=1))}
            self.e3 = L("reviewer_e3_ablation.json")[HC]
            self.e4 = L("reviewer_e4_delta.json")[HC]
            self.m6_frfs = L("m6_baselines.json")[HC]["FRFS_JS"]
            self.m6b = L("m6b_netr_wu.json")[HC]
            self.e1b = L("e1b_zhou_bao.json")[HC]
            self.e1c = L("e1c_zhou_bao_sens.json")[HC]
            self.sens = L("baseline_sensitivity.json")[HC]
            self.m1b_main = L("m1b_size_matched.json")[HC]
            self.m1b_zhou = L("m1b_zhou_bao.json")[HC]
            self.stab = L("reviewer_reduct_stability.json")[HC]


def jac(a, b):
    u = a | b
    return 1.0 if not u else len(a & b) / len(u)


def exact_w(c, o):
    dd = np.array(c) - np.array(o)
    nz = dd[dd != 0]
    rk = st.rankdata(np.abs(nz))
    Wp, Wm, tot = rk[nz > 0].sum(), rk[nz < 0].sum(), rk.sum()
    cnt = sum(abs(sum(r for r, b in zip(rk, sg) if b) - tot / 2) >= abs(Wp - tot / 2) - 1e-9
              for sg in product([0, 1], repeat=len(nz)))
    return float(min(Wp, Wm)), cnt / 2 ** len(nz)


def build(src, dst, inp, report):
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit("destination not empty: %s (remove its files by hand first)" % dst)
    shutil.copytree(src, dst, dirs_exist_ok=True)  # exact bytes; touched files are rewritten below
    P = lambda f: os.path.join(dst, f)
    ind = lambda f: indent_of(os.path.join(src, f))

    # ---- main per-dataset file and final results (wtl / friedman recomputed with stock functions) ----
    jw(inp.main_entry, P("results_horse_colic.json"), ind("results_horse_colic.json"))
    fin = jl(src, "results_final_11datasets.json")
    fin["results"] = [inp.main_entry if r["dataset"] == HC else r for r in fin["results"]]
    for d in fin["datasets"]:
        if d["name"] == HC:
            d["missing_rate"] = inp.main_entry["missing_rate"]
    import run_all_datasets as R
    fin["wtl"] = R.wtl_table(fin["results"])
    with contextlib.redirect_stdout(io.StringIO()):
        fin["friedman_high"] = R.friedman_per_group(fin["results"], R.HIGH_MISSING, "HIGH MISSING")
        fin["friedman_low"] = R.friedman_per_group(fin["results"], R.LOW_MISSING, "LOW MISSING")
    jw(fin, P("results_final_11datasets.json"), ind("results_final_11datasets.json"))
    main = {r["dataset"]: r for r in fin["results"]}
    nC = {d: int(round(main[d]["FullSet"]["knn"]["reduct_size"]["mean"])) for d in DS}
    report["nC_HC"] = nC[HC]

    # ---- e2 / runtime / e3 / e4 ----
    for f, new in [("reviewer_e2_frfs.json", inp.e2), ("reviewer_e2_frfs_runtime.json", inp.e2rt),
                   ("reviewer_e3_ablation.json", inp.e3), ("reviewer_e4_delta.json", inp.e4)]:
        d = jl(src, f); d[HC] = new; jw(d, P(f), ind(f))
    frfs = json.load(open(P("reviewer_e2_frfs.json")))
    frt = json.load(open(P("reviewer_e2_frfs_runtime.json")))

    # ---- Zhou-RS (e1b), as build_results_v2 ----
    zhou = jl(src, "reviewer_e1_zhou.json")
    v = inp.e1b
    sizes = [f["size"] if f["size"] > 0 else nC[HC] for f in v["folds"]]
    zhou[HC] = {"reduct_size": {"mean": float(np.mean(sizes)), "std": float(np.std(sizes, ddof=1))},
                "runtime_seconds": v["runtime_seconds"], "classifiers": v["classifiers"],
                "folds": v["folds"], "source": "results_new/e1b_zhou_bao.json"}
    jw(zhou, P("reviewer_e1_zhou.json"), ind("reviewer_e1_zhou.json"))
    report["zhou_empty_folds"] = [f["fold"] for f in v["folds"] if f["size"] == 0]

    # ---- stability (non-Zhou entries from compute_reduct_stability; Zhou-RS as build_results_v2) ----
    stab = jl(src, "reviewer_reduct_stability.json")
    entry = dict(inp.stab)
    sets, cols_all = [], None
    for f in v["folds"]:
        s = set(f["reduct"])
        if not s:
            cols_all = cols_all or set(main[HC].get("columns", [])) or {f"__a{i}" for i in range(nC[HC])}
            s = cols_all
        sets.append(s)
    inter = set.intersection(*sets)
    ms = float(np.mean([len(s) for s in sets]))
    entry["Zhou-RS"] = {"jaccard": float(np.mean([jac(a, b) for a, b in combinations(sets, 2)])),
                        "exact_match": Counter(tuple(sorted(s)) for s in sets).most_common(1)[0][1] / len(sets),
                        "intersection_size": len(inter), "mean_reduct_size": ms,
                        "intersection_fraction": len(inter) / ms if ms else 0.0}
    stab[HC] = entry
    jw(stab, P("reviewer_reduct_stability.json"), ind("reviewer_reduct_stability.json"))

    # ---- m6: FRFS_JS from m6_baselines run, NETR from m6b (tuned delta), as build_results_v2 ----
    m6 = jl(src, "m6_baselines.json")
    t = inp.m6b["tuned"]
    netr = {k: float(np.mean([f[k] for f in t])) for k in ("size", "acc", "gmean", "f1")}
    netr["source"] = "results_new/m6b_netr_wu.json (tuned delta)"
    m6[HC] = {"FRFS_JS": inp.m6_frfs, "NETR": netr}
    jw(m6, P("m6_baselines.json"), ind("m6_baselines.json"))

    # ---- rank_results (same code as build_results_v2) ----
    J = {"Tol-RS": "tolerance", "FR-IC": "FRIC", "COFRS": "JFRS", "Full": "FullSet"}
    zh = json.load(open(P("reviewer_e1_zhou.json")))

    def val(d, m, metric, clf="knn"):
        if m in J:
            return main[d][J[m]][clf][metric]["mean"]
        n = zh[d] if m == "Zhou-RS" else frfs[d]
        if metric == "reduct_size":
            return n["reduct_size"]["mean"]
        if metric == "runtime_seconds":
            return n["runtime_seconds"]["mean"] if m == "Zhou-RS" else frt[d]["mean"]
        return n["classifiers"][clf][metric]["mean"]
    rr = jl(src, "rank_results.json")
    for key, methods in rr.items():
        a, b = key.split(",")
        metric = {"reduct": "reduct_size", "runtime": "runtime_seconds"}.get(b, b)
        clf = "knn" if a == "both" else a
        higher = metric in ("accuracy", "f1", "gmean")
        M = np.array([[val(d, m, metric, clf) for m in methods] for d in DS])
        Rk = np.array([st.rankdata(-x if higher else x) for x in M]).mean(0)
        rr[key] = dict(zip(methods, map(float, Rk)))
    jw(rr, P("rank_results.json"), ind("rank_results.json"))

    # ---- m1b size-matched: HC entry + all Wilcoxon blocks ----
    m1 = jl(src, "m1b_size_matched.json")
    e = json.loads(json.dumps(inp.m1b_main))
    e["summary"]["trunc"]["Zhou-RS"] = inp.m1b_zhou["summary"]
    m1[HC] = e
    zm = {n: (inp.m1b_zhou if n == HC else jl(os.path.join(CODE, "results_new"), "m1b_zhou_bao.json")[n]) for n in DS}
    names = [n for n in DS if n in m1]
    for met in m1["_wilcoxon"]:
        c = np.array([m1[n]["summary"]["cofrs"][met] for n in names])
        for ctrl in list(m1["_wilcoxon"][met]):
            if ctrl == "Zhou-RS":
                o = np.array([zm[n]["summary"][met] for n in names])
                W, p = exact_w(c, o); dd = c - o
                m1["_wilcoxon"][met][ctrl] = {"cofrs_mean": float(np.mean(c)), "ctrl_mean": float(np.mean(o)),
                                              "wins": int((dd > 0).sum()), "losses": int((dd < 0).sum()),
                                              "W": W, "p": p, "p_method": "exact, zeros dropped"}
            else:
                o = np.array([m1[n]["summary"]["random"][met] if ctrl == "random"
                              else m1[n]["summary"]["trunc"][ctrl][met] for n in names])
                dd = c - o
                if np.allclose(dd, 0):
                    W, p = float("nan"), 1.0
                else:
                    W, p = wilcoxon(c, o, zero_method="wilcox")
                m1["_wilcoxon"][met][ctrl] = {"cofrs_mean": float(c.mean()), "ctrl_mean": float(o.mean()),
                                              "wins": int((dd > 0).sum()), "losses": int((dd < 0).sum()),
                                              "W": float(W), "p": float(p)}
    jw(m1, P("m1b_size_matched.json"), ind("m1b_size_matched.json"))
    return main


def build_aux(dst_aux, inp, new_dir, m1_dst):
    """Merged copies of results_new/ files (not part of results_v2): Horse_Colic replaced, aggregates recomputed."""
    os.makedirs(dst_aux, exist_ok=True)
    out = {}
    for f, new in [("baseline_sensitivity.json", inp.sens), ("e1b_zhou_bao.json", inp.e1b),
                   ("e1c_zhou_bao_sens.json", inp.e1c), ("m6b_netr_wu.json", inp.m6b)]:
        d = jl(new_dir, f); d[HC] = new
        jw(d, os.path.join(dst_aux, f), indent_of(os.path.join(new_dir, f))); out[f] = d
    shutil.copyfile(os.path.join(new_dir, "e5b_zhou_bao.json"), os.path.join(dst_aux, "e5b_zhou_bao.json"))
    # m1b_zhou_bao.json: per-dataset entries + _wilcoxon as in e1d_zhou_bao_aux.run_m1b (scipy wilcoxon, zero_method wilcox)
    zm = jl(new_dir, "m1b_zhou_bao.json"); zm[HC] = inp.m1b_zhou
    m1 = json.load(open(os.path.join(m1_dst, "m1b_size_matched.json")))
    tests = {}
    for m in METRICS:
        c = np.array([m1[n]["summary"]["cofrs"][m] for n in DS])
        o = np.array([zm[n]["summary"][m] for n in DS])
        d = c - o
        W, p = wilcoxon(c, o, zero_method="wilcox")
        tests[m] = {"cofrs_mean": float(c.mean()), "ctrl_mean": float(o.mean()),
                    "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "W": float(W), "p": float(p)}
    zm["_wilcoxon"] = tests
    jw(zm, os.path.join(dst_aux, "m1b_zhou_bao.json"), indent_of(os.path.join(new_dir, "m1b_zhou_bao.json")))


def compare_dirs(a, b):
    bad = []
    fa, fb = sorted(os.listdir(a)), sorted(os.listdir(b))
    if fa != fb:
        bad.append(("filelist", fa, fb))
    for f in fa:
        if f in fb and open(os.path.join(a, f), "rb").read() != open(os.path.join(b, f), "rb").read():
            bad.append(("bytes differ", f))
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", default=None)
    a = ap.parse_args()
    v2 = os.path.join(CODE, "results_v2")
    old_new = os.path.join(CODE, "results_new")
    rep = {}
    if a.selftest:
        inp = Inputs(src=v2, old_new_dir=old_new)
        build(v2, a.selftest, inp, rep)
        bad = compare_dirs(v2, a.selftest)
        print("SELFTEST (v2 rebuilt from v2 with its old Horse_Colic entries): %s" % ("PASS, all %d files byte-identical" % len(os.listdir(v2)) if not bad else "FAIL %s" % bad))
        build_aux(os.path.join(a.selftest, "_aux_new"), inp, old_new, a.selftest)
        bad = [f for f in os.listdir(old_new) if f.endswith(".json")
               and open(os.path.join(old_new, f), "rb").read() != open(os.path.join(a.selftest, "_aux_new", f), "rb").read()
               and f in os.listdir(os.path.join(a.selftest, "_aux_new"))]
        print("SELFTEST aux (results_new files rebuilt from themselves): differing files:", bad)
        sys.exit(1 if bad else 0)
    hc = os.path.join(CODE, "results_hc")
    dst = os.path.join(CODE, "results_v3")
    inp = Inputs(hc_dir=hc)
    build(v2, dst, inp, rep)
    build_aux(os.path.join(dst, "aux_new"), inp, old_new, dst)
    print(json.dumps(rep))
    print("built", dst)
