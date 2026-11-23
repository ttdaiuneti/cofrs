#!/usr/bin/env python3
"""stats.py -- every statistic quoted in main.tex, computed from results/*.json.
Usage: python3 stats.py <results_dir> [--check]   (prints JSON-like report)
Ranks: per dataset on the fold-mean, ties averaged; lower |R|/runtime better, higher acc/F1/G better.
Friedman: scipy.stats.friedmanchisquare. Nemenyi CD = q_alpha*sqrt(k(k+1)/(6N)).
Wilcoxon: two-sided exact (enumeration of signed ranks) on dataset means, zero differences dropped (wilcox), Holm over 3 pairwise
comparisons vs. the fuzzy-rough baselines + Tol-RS (4 total, as stated in the text)."""
import json, sys, itertools
import numpy as np
from scipy import stats as st
R = sys.argv[1]
L = lambda n: json.load(open(f"{R}/{n}"))
DS = ["Hepatitis","Horse_Colic","Cleveland","Pima","Credit","Automobile","Mammographic",
      "Cylinder_Bands","Congressional","Heart_Hungarian","Hypothyroid"]
MAIN = {r["dataset"]: r for r in L("results_final_11datasets.json")["results"]}
ZHOU, FRFS = L("reviewer_e1_zhou.json"), L("reviewer_e2_frfs.json")
FRT = L("reviewer_e2_frfs_runtime.json")
J = {"Tol-RS":"tolerance","FR-IC":"FRIC","COFRS":"JFRS","Full":"FullSet"}
def val(ds, m, metric, clf="knn"):
    if m in J:
        n = MAIN[ds][J[m]][clf]; return n[metric]["mean"]
    n = ZHOU[ds] if m == "Zhou-RS" else FRFS[ds]
    if metric == "reduct_size": return n["reduct_size"]["mean"]
    if metric == "runtime_seconds": return n["runtime_seconds"]["mean"] if m == "Zhou-RS" else FRT[ds]["mean"]
    return n["classifiers"][clf][metric]["mean"]
red = ["Tol-RS","FR-IC","Zhou-RS","FRFS","COFRS"]
cls = ["Tol-RS","FR-IC","Zhou-RS","FRFS","COFRS","Full"]
def ranks(methods, metric, clf, higher):
    M = np.array([[val(d, m, metric, clf) for m in methods] for d in DS])
    r = np.array([st.rankdata(-x if higher else x) for x in M]); return M, r
out = {}
Q = {5: 2.728, 6: 2.850}  # Nemenyi q_0.05 (Demsar 2006)
for metric, higher in [("accuracy",1),("f1",1),("gmean",1)]:
    for clf in ("knn","svm"):
        M, r = ranks(cls, metric, clf, higher)
        chi, p = st.friedmanchisquare(*M.T)
        out[f"{clf},{metric}"] = dict(ranks=dict(zip(cls, r.mean(0).round(3))), chi2=round(chi,2), p=round(p,3),
                                     CD=round(Q[6]*np.sqrt(6*7/(6*11)),2))
M, r = ranks(red, "reduct_size", "knn", False)
chi, p = st.friedmanchisquare(*M.T)
out["reduct"] = dict(ranks=dict(zip(red, r.mean(0).round(3))), chi2=round(chi,2), p=float(f"{p:.3g}"), CD=round(Q[5]*np.sqrt(5*6/(6*11)),2))
# Wilcoxon on |R|, Holm over the 4 pairwise tests COFRS vs {Tol-RS, FR-IC, Zhou-RS, FRFS}
pv = {}; rb = {}; wl = {}
c = M[:, red.index("COFRS")]
for b in red[:-1]:
    x = M[:, red.index(b)]; d = x - c
    nz = d[d != 0]
    rk = st.rankdata(np.abs(nz)); Wp = rk[nz > 0].sum(); Wm = rk[nz < 0].sum()
    # exact two-sided signed-rank p by enumeration (zeros dropped, ties -> average ranks)
    tot = rk.sum(); cnt = 0
    for sgn in itertools.product([0, 1], repeat=len(nz)):
        wv = sum(r_ for r_, s_ in zip(rk, sgn) if s_)
        cnt += abs(wv - tot / 2) >= abs(Wp - tot / 2) - 1e-9
    pv[b] = cnt / 2 ** len(nz)
    rb[b] = (Wp - Wm) / (Wp + Wm); wl[b] = (int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()))
order = sorted(pv, key=pv.get); adj = {}; prev = 0
for i, b in enumerate(order):
    prev = max(prev, min(1, (len(order) - i) * pv[b])); adj[b] = prev
out["wilcoxon_reduct"] = {b: dict(raw=round(pv[b],4), holm=round(adj[b],4), r=round(rb[b],2),
                                  COFRS_smaller_equal_larger=wl[b]) for b in pv}
# runtime ranks
try:
    Mt, rt = ranks(red, "runtime_seconds", "knn", False)
    chi, p = st.friedmanchisquare(*Mt.T)
    out["runtime"] = dict(ranks=dict(zip(red, rt.mean(0).round(3))), chi2=round(chi,2), p=float(f"{p:.3g}"),
                          means=dict(zip(red, Mt.mean(0).round(3))))
except Exception as e:
    out["runtime"] = f"not computable: {e!r}"
# stratified Friedman (accuracy, kNN) high / low missing
HIGH = ["Hepatitis","Horse_Colic","Pima","Congressional","Heart_Hungarian","Hypothyroid"]
for name, grp in (("high", HIGH), ("low", [d for d in DS if d not in HIGH])):
    idx = [DS.index(d) for d in grp]
    Ma, _ = ranks(cls, "accuracy", "knn", 1)
    chi, p = st.friedmanchisquare(*Ma[idx].T); out[f"strat_{name}_acc"] = dict(chi2=round(chi,2), p=round(p,3))
print(json.dumps(out, indent=1, default=float))
if "--check" in sys.argv:
    rr = L("rank_results.json")
    for k, v in rr.items():
        mine = out.get(k.replace("knn,", "knn,") if "," in k and k.split(",")[0] in ("knn","svm") else None)
        print("rank_results", k, {a: round(b,3) for a, b in v.items()})
