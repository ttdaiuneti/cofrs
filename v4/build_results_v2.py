"""Build code/results_v2/: the result set used by the manuscript from 2026-11-26 on.

It is code/results/ with the two baselines that did not follow their source papers replaced:
  Zhou-RS : results_new/e1b_zhou_bao.json  (Zhou and Bao 2023, Algorithm 1)
  NETR    : results_new/m6b_netr_wu.json   (Wu et al. 2024, Defs 3 and 5, FSET; delta tuned by inner CV)
An empty Zhou-Bao reduct (Cleveland) is evaluated on all attributes (evaluate() does this) and is
counted as |C| attributes; for stability it is the full attribute set.
Files rewritten: reviewer_e1_zhou.json, reviewer_reduct_stability.json (Zhou-RS entries),
m6_baselines.json (NETR entries), rank_results.json (Zhou-RS ranks recomputed for all keys),
reviewer_e5_missing.json (Zhou entries <- results_new/e5b_zhou_bao.json),
m1b_size_matched.json (Zhou-RS truncated summary and Wilcoxon <- results_new/m1b_zhou_bao.json;
the Zhou-RS Wilcoxon p is the exact two-sided signed-rank p with zero differences dropped, the
convention of the size-matched table).
code/results/ is not modified.
"""
import os, json, shutil
from itertools import combinations
from collections import Counter
import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, NEW, DST = [os.path.join(HERE, d) for d in ("results", "results_new", os.path.join("..", "results_v4"))]
DS = ["Hepatitis", "Horse_Colic", "Cleveland", "Pima", "Credit", "Automobile", "Mammographic",
      "Cylinder_Bands", "Congressional", "Heart_Hungarian", "Hypothyroid"]
L = lambda d, f: json.load(open(os.path.join(d, f)))

if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)
main = {r["dataset"]: r for r in L(SRC, "results_final_11datasets.json")["results"]}
nC = {d: int(round(main[d]["FullSet"]["knn"]["reduct_size"]["mean"])) for d in DS}

# --- Zhou-RS summary
zb = L(NEW, "e1b_zhou_bao.json")
zhou = {}
for d in DS:
    v = zb[d]
    sizes = [f["size"] if f["size"] > 0 else nC[d] for f in v["folds"]]
    zhou[d] = {"reduct_size": {"mean": float(np.mean(sizes)), "std": float(np.std(sizes, ddof=1))},
               "runtime_seconds": v["runtime_seconds"], "classifiers": v["classifiers"],
               "folds": v["folds"], "source": "results_new/e1b_zhou_bao.json"}
json.dump(zhou, open(os.path.join(DST, "reviewer_e1_zhou.json"), "w"), indent=1)

# --- stability (same definitions as compute_reduct_stability.py)
def jac(a, b):
    u = a | b
    return 1.0 if not u else len(a & b) / len(u)

stab = L(SRC, "reviewer_reduct_stability.json")
for d in DS:
    cols_all = None
    sets = []
    for f in zb[d]["folds"]:
        s = set(f["reduct"])
        if not s:
            cols_all = cols_all or set(main[d].get("columns", [])) or {f"__a{i}" for i in range(nC[d])}
            s = cols_all
        sets.append(s)
    inter = set.intersection(*sets)
    ms = float(np.mean([len(s) for s in sets]))
    stab[d]["Zhou-RS"] = {"jaccard": float(np.mean([jac(a, b) for a, b in combinations(sets, 2)])),
                          "exact_match": Counter(tuple(sorted(s)) for s in sets).most_common(1)[0][1] / len(sets),
                          "intersection_size": len(inter), "mean_reduct_size": ms,
                          "intersection_fraction": len(inter) / ms if ms else 0.0}
json.dump(stab, open(os.path.join(DST, "reviewer_reduct_stability.json"), "w"), indent=2)

# --- NETR in m6
m6 = L(SRC, "m6_baselines.json")
nw = L(NEW, "m6b_netr_wu.json")
for d in DS:
    t = nw[d]["tuned"]
    m6[d]["NETR"] = {k: float(np.mean([f[src] for f in t]))
                     for k, src in [("size", "size"), ("acc", "acc"), ("gmean", "gmean"), ("f1", "f1")]}
    m6[d]["NETR"]["source"] = "results_new/m6b_netr_wu.json (tuned delta)"
json.dump(m6, open(os.path.join(DST, "m6_baselines.json"), "w"), indent=1)

# --- rank_results (ties averaged; lower size/runtime better)
frt = L(SRC, "reviewer_e2_frfs_runtime.json"); frfs = L(SRC, "reviewer_e2_frfs.json")
J = {"Tol-RS": "tolerance", "FR-IC": "FRIC", "COFRS": "JFRS", "Full": "FullSet"}
def val(d, m, metric, clf="knn"):
    if m in J:
        return main[d][J[m]][clf][metric]["mean"]
    n = zhou[d] if m == "Zhou-RS" else frfs[d]
    if metric == "reduct_size":
        return n["reduct_size"]["mean"]
    if metric == "runtime_seconds":
        return n["runtime_seconds"]["mean"] if m == "Zhou-RS" else frt[d]["mean"]
    return n["classifiers"][clf][metric]["mean"]
rr = L(SRC, "rank_results.json")
for key, methods in rr.items():
    a, b = key.split(",")
    metric = {"reduct": "reduct_size", "runtime": "runtime_seconds"}.get(b, b)
    clf = "knn" if a == "both" else a
    higher = metric in ("accuracy", "f1", "gmean")
    M = np.array([[val(d, m, metric, clf) for m in methods] for d in DS])
    R = np.array([st.rankdata(-x if higher else x) for x in M]).mean(0)
    rr[key] = dict(zip(methods, map(float, R)))
json.dump(rr, open(os.path.join(DST, "rank_results.json"), "w"), indent=1)
# --- e5 robustness: Zhou column
e5 = L(SRC, "reviewer_e5_missing.json"); z5 = L(NEW, "e5b_zhou_bao.json")
for d in e5:
    for r in e5[d]:
        e5[d][r]["Zhou"] = z5[d][r]
json.dump(e5, open(os.path.join(DST, "reviewer_e5_missing.json"), "w"), indent=2)

# --- m1b size-matched: Zhou-RS
from itertools import product
m1 = L(SRC, "m1b_size_matched.json"); zm = L(NEW, "m1b_zhou_bao.json")
names = [n for n in DS if n in m1]
for n in names:
    m1[n]["summary"]["trunc"]["Zhou-RS"] = zm[n]["summary"]
def exact_w(c, o):
    dd = np.array(c) - np.array(o); nz = dd[dd != 0]; rk = st.rankdata(np.abs(nz))
    Wp, Wm, tot = rk[nz > 0].sum(), rk[nz < 0].sum(), rk.sum()
    cnt = sum(abs(sum(r for r, b in zip(rk, sg) if b) - tot / 2) >= abs(Wp - tot / 2) - 1e-9
              for sg in product([0, 1], repeat=len(nz)))
    return float(min(Wp, Wm)), cnt / 2 ** len(nz)
for met in m1["_wilcoxon"]:
    c = [m1[n]["summary"]["cofrs"][met] for n in names]; o = [zm[n]["summary"][met] for n in names]
    W, p = exact_w(c, o); dd = np.array(c) - np.array(o)
    m1["_wilcoxon"][met]["Zhou-RS"] = {"cofrs_mean": float(np.mean(c)), "ctrl_mean": float(np.mean(o)),
                                       "wins": int((dd > 0).sum()), "losses": int((dd < 0).sum()),
                                       "W": W, "p": p, "p_method": "exact, zeros dropped"}
json.dump(m1, open(os.path.join(DST, "m1b_size_matched.json"), "w"), indent=2)
shutil.copytree(NEW, os.path.join(DST, "aux_new"))
print("built", DST)
