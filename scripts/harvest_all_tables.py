#!/usr/bin/env python3
"""harvest_all_tables.py -- regenerate every COFRS manuscript results table
directly from the authoritative shipped result JSONs in code/results/.

This supersedes the manually-harvested raw_results.csv (whose runtime column is
corrupted). All numbers are read straight from the JSON produced by the code/
pipeline, which the authors designate as the single source of truth.

Outputs LaTeX table *bodies* (dataset rows + aggregate row) to
code/tables/tables_authoritative/ and prints a full reconciliation summary.
"""
import json, os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES  = os.environ.get("COFRS_RESULTS", os.path.join(HERE, "..", "results"))
OUT  = os.environ.get("COFRS_TABLES", os.path.join(HERE, "..", "tables", "tables_authoritative"))
os.makedirs(OUT, exist_ok=True)

DS = ["Hepatitis","Horse_Colic","Cleveland","Pima","Credit","Automobile",
      "Mammographic","Cylinder_Bands","Congressional","Heart_Hungarian","Hypothyroid"]
# display names in the wide classification tables (spaces, not underscores)
DISP = {"Horse_Colic":"Horse Colic","Cylinder_Bands":"Cylinder Bands","Heart_Hungarian":"Heart Hungarian"}
def dtex(ds):   # underscore form for narrow tables
    return ds.replace("_","\\_")
def dspace(ds): # space form for wide tables
    return DISP.get(ds, ds)

HIGH = ["Hepatitis","Horse_Colic","Pima","Congressional","Heart_Hungarian","Hypothyroid"]
LOW  = ["Cleveland","Credit","Automobile","Mammographic","Cylinder_Bands"]

def load(name): return json.load(open(os.path.join(RES, name)))

MAIN = {r["dataset"]: r for r in load("results_final_11datasets.json")["results"]}
ZHOU = load("reviewer_e1_zhou.json")
FRFS = load("reviewer_e2_frfs.json")
ABL  = load("reviewer_e3_ablation.json")
DEL  = load("reviewer_e4_delta.json")
STAB = load("reviewer_reduct_stability.json")
M6   = load("m6_baselines.json")

# ---- accessors: unify method naming ----
# MAIN JSON keys: tolerance, FRIC, JFRS(=COFRS), JFRS_fixed, FullSet
JMAP = {"Tol-RS":"tolerance","FR-IC":"FRIC","COFRS":"JFRS","Full":"FullSet"}
def m_metric(ds, method, metric, clf):
    """metric in {reduct_size,accuracy,f1,gmean,runtime_seconds}; method display name."""
    if method in JMAP:
        node = MAIN[ds][JMAP[method]]
        if metric == "reduct_size":
            return node[clf]["reduct_size"]["mean"], node[clf]["reduct_size"]["std"]
        return node[clf][metric]["mean"], node[clf][metric]["std"]
    if method == "Zhou-RS":
        node = ZHOU[ds]
        if metric == "reduct_size":
            return node["reduct_size"]["mean"], node["reduct_size"]["std"]
        return node["classifiers"][clf][metric]["mean"], node["classifiers"][clf][metric]["std"]
    if method == "FRFS":
        node = FRFS[ds]
        if metric == "reduct_size":
            return node["reduct_size"]["mean"], node["reduct_size"]["std"]
        return node["classifiers"][clf][metric]["mean"], node["classifiers"][clf][metric]["std"]
    raise KeyError(method)

# ==================================================================
# 1. REDUCT SIZE  (tab:reduct_size)  columns: Tol-RS FR-IC Zhou-RS FRFS Full COFRS
# ==================================================================
def build_reduct_size():
    cols = ["Tol-RS","FR-IC","Zhou-RS","FRFS","Full","COFRS"]
    lines=[]; agg={c:[] for c in cols}
    for ds in DS:
        vals={}
        for c in cols:
            mu,sd = m_metric(ds,c,"reduct_size","knn")
            vals[c]=(mu,sd); agg[c].append(mu)
        # bold smallest among reduction methods (exclude Full)
        red_means={c:vals[c][0] for c in cols if c!="Full"}
        best=min(red_means.values())
        cells=[]
        for c in cols:
            mu,sd=vals[c]
            if c=="Full":
                s=f"{mu:.0f}"
            else:
                s=f"{mu:.1f}$\\pm${sd:.2f}"
                if abs(mu-best)<1e-9: s=f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(f"{dtex(ds):16} & "+" & ".join(cells)+r" \\")
    aggcells=[]
    for c in cols:
        m=np.mean(agg[c])
        aggcells.append(f"{m:.1f}" if c!="COFRS" else f"\\textbf{{{m:.1f}}}")
    lines.append(r"\tabaggrow & "+" & ".join(aggcells)+r" \\")
    return lines, {c:np.mean(agg[c]) for c in cols}

# ==================================================================
# 2. CLASSIFICATION  (tab:accuracy / tab:f1 / tab:gmean)
#    wide: KNN(Tol FR-IC Zhou FRFS COFRS Full) | SVM(same)
#    bold=best, underline=2nd per (dataset,classifier); ties all bold
# ==================================================================
def build_class(metric):
    cols=["Tol-RS","FR-IC","Zhou-RS","FRFS","COFRS","Full"]
    lines=[]; agg={clf:{c:[] for c in cols} for clf in ("knn","svm")}
    for ds in DS:
        cells=[]
        for clf in ("knn","svm"):
            mus={}; sds={}
            for c in cols:
                mu,sd=m_metric(ds,c,metric,clf); mus[c]=mu; sds[c]=sd; agg[clf][c].append(mu)
            rnd={c:round(mus[c],2) for c in cols}
            order=sorted(set(rnd.values()), reverse=True)
            best=order[0]; second=order[1] if len(order)>1 else None
            for c in cols:
                s=f"{mus[c]:.2f}$\\pm${sds[c]:.2f}"
                if abs(rnd[c]-best)<1e-9: s=f"\\textbf{{{s}}}"
                elif second is not None and abs(rnd[c]-second)<1e-9: s=f"\\underline{{{s}}}"
                cells.append(s)
        sup = "\\textsuperscript{a}" if (metric=="gmean" and ds=="Horse_Colic") else ""
        lines.append(f"{dspace(ds)}{sup} & "+" & ".join(cells)+r" \\")
    aggcells=[]
    for clf in ("knn","svm"):
        for c in cols:
            arr=np.array(agg[clf][c]); aggcells.append(f"{arr.mean():.2f}$\\pm${arr.std():.2f}")
    agg_line=r"\tabaggrow & "+" & ".join(aggcells)+r" \\"
    # W/T/L COFRS vs each baseline, eps=0.01
    wtl={}
    for clf in ("knn","svm"):
        cof=np.array([m_metric(ds,"COFRS",metric,clf)[0] for ds in DS])
        for base in ["Tol-RS","FR-IC","Zhou-RS","FRFS","Full"]:
            bv=np.array([m_metric(ds,base,metric,clf)[0] for ds in DS])
            w=int(np.sum(cof-bv>0.01)); l=int(np.sum(bv-cof>0.01)); wtl[(clf,base)]=(w,11-w-l,l)
    return lines, agg_line, wtl

# ==================================================================
# 3. STABILITY  (tab:reduct_stability)  Tol FR-IC Zhou FRFS COFRS ; bold highest
# ==================================================================
def build_stability():
    cols=["Tol-RS","FR-IC","Zhou-RS","FRFS","COFRS"]
    lines=[]; agg={c:[] for c in cols}
    for ds in DS:
        vals={c:STAB[ds][c]["jaccard"] for c in cols}
        for c in cols: agg[c].append(vals[c])
        best=max(vals.values())
        cells=[]
        for c in cols:
            s=f"{vals[c]:.2f}"
            if abs(vals[c]-best)<5e-3: s=f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(f"{dtex(ds):16} & "+" & ".join(cells)+r" \\")
    lines.append(r"\tabaggrow & "+" & ".join(f"{np.mean(agg[c]):.2f}" for c in cols)+r" \\")
    return lines, {c:np.mean(agg[c]) for c in cols}

# ==================================================================
# 4. STRATIFIED  (tab:stratified) kNN group means, cols Tol FR-IC Zhou FRFS Full COFRS
#    rows Reduct/Acc/F1/G-mean, two blocks (high / low); bold best within group
# ==================================================================
def build_stratified():
    # manuscript layout: Tol-RS / Full Set / COFRS, two groups (high / low)
    cols=["Tol-RS","Full","COFRS"]
    def group_means(group, metric):
        return {c:np.mean([m_metric(ds,c,metric,"knn")[0] for ds in group]) for c in cols}
    rows=[("Reduct","reduct_size","%.1f"),("Acc","accuracy","%.3f"),
          ("F1","f1","%.3f"),("G-mean","gmean","%.3f")]
    lines=[]
    for label,metric,fmt in rows:
        hi=group_means(HIGH,metric); lo=group_means(LOW,metric)
        def block(gm, bold):
            ndp = 1 if metric=="reduct_size" else 3
            disp={c:round(gm[c],ndp) for c in cols}
            best=max(disp.values()) if bold else None
            out=[]
            for c in cols:
                s=fmt%gm[c]
                if bold and disp[c]==best: s=f"\\textbf{{{s}}}"
                out.append(s)
            return out
        bold = (metric!="reduct_size")
        cells=block(hi,bold)+block(lo,bold)
        lines.append(f"{label:8} & "+" & ".join(cells)+r" \\")
    return lines

# ==================================================================
# 5. ABLATION  (tab:ablation) COFRS/Union/minFRS, each (|R|,acc,gmean), kNN, fixed delta
# ==================================================================
def build_ablation():
    variants=["COFRS","Union","minFRS"]
    lines=[]; agg={v:{"reduct_size":[],"accuracy":[],"gmean":[]} for v in variants}
    for ds in DS:
        node=ABL[ds]["variants"]
        cells=[]
        for v in variants:
            vv=node[v]
            r=vv["reduct_size"]["mean"]; a=vv["accuracy"]["mean"]; g=vv["gmean"]["mean"]
            agg[v]["reduct_size"].append(r); agg[v]["accuracy"].append(a); agg[v]["gmean"].append(g)
            cells += [f"{r:.1f}", f"{a:.3f}", f"{g:.3f}"]
        lines.append(f"{dtex(ds):16} & "+" & ".join(cells)+r" \\")
    aggcells=[]
    for v in variants:
        aggcells += [f"{np.mean(agg[v]['reduct_size']):.1f}",
                     f"{np.mean(agg[v]['accuracy']):.3f}",
                     f"{np.mean(agg[v]['gmean']):.3f}"]
    lines.append(r"\tabaggrow & "+" & ".join(aggcells)+r" \\")
    return lines

# ==================================================================
# 6. DELTA-SENSITIVITY (tab:delta_sensitivity) COFRS |R| vs delta grid, mean
# ==================================================================
GRID=["0.05","0.10","0.15","0.20","0.25","0.30"]
def build_delta_sensitivity():
    lines=[]; agg={g:[] for g in GRID}
    for ds in DS:
        node=DEL[ds]
        cells=[]
        for g in GRID:
            r=node[g]["reduct_size"]["mean"]; agg[g].append(r); cells.append(f"{r:.1f}")
        lines.append(f"{dtex(ds):16} & "+" & ".join(cells)+r" \\")
    lines.append(r"\tabaggrow & "+" & ".join(f"{np.mean(agg[g]):.1f}" for g in GRID)+r" \\")
    return lines

# ==================================================================
# 7. DELTA-STAR (tab:delta) per-fold delta*, mean+-std, mode, per-fold list
# ==================================================================
def build_delta_star():
    lines=[]
    for ds in DS:
        perfold=MAIN[ds]["delta_per_fold"]
        arr=np.array(perfold)
        mu=arr.mean(); sd=arr.std()
        # mode
        vals,counts=np.unique(arr,return_counts=True); mode=vals[np.argmax(counts)]
        flist=", ".join(f"{x:.2f}" for x in perfold)
        lines.append(f"{dtex(ds):16} & {mu:.2f}$\\pm${sd:.2f} & {mode:.2f} & {{\\footnotesize {flist}}} \\\\")
    return lines

# ---------------- run all & write ----------------
results={}
rl,ragg = build_reduct_size(); results["reduct_size"]=rl
sl,sagg = build_stability();   results["reduct_stability"]=sl
for metric in ["accuracy","f1","gmean"]:
    body,agg,wtl = build_class(metric)
    results[metric]=(body,agg,wtl)
results["stratified"]=build_stratified()
results["ablation"]=build_ablation()
results["delta_sensitivity"]=build_delta_sensitivity()
results["delta_star"]=build_delta_star()

# write bodies
def w(name, lines):
    with open(os.path.join(OUT,f"{name}.tex"),"w") as f: f.write("\n".join(lines)+"\n")
w("reduct_size", results["reduct_size"])
w("reduct_stability", results["reduct_stability"])
for metric in ["accuracy","f1","gmean"]:
    body,agg,wtl=results[metric]
    w(metric, body+[agg])
    # W/T/L lines
    wl=[]
    labmap={"Tol-RS":"Tol","FR-IC":"FR-IC","Zhou-RS":"Zhou","FRFS":"FRFS","Full":"Full"}
    for base in ["Tol-RS","FR-IC","Zhou-RS","FRFS","Full"]:
        k=wtl[("knn",base)]; s=wtl[("svm",base)]
        wl.append(f"W/T/L vs.~{labmap[base]} & \\multicolumn{{6}}{{c|}}{{{k[0]}/{k[1]}/{k[2]}}} & \\multicolumn{{6}}{{c}}{{{s[0]}/{s[1]}/{s[2]}}} \\\\")
    w(f"{metric}_wtl", wl)
w("stratified", results["stratified"])
w("ablation", results["ablation"])
w("delta_sensitivity", results["delta_sensitivity"])
w("delta_star", results["delta_star"])

print("WROTE table bodies to", OUT)
print("\n=== AGGREGATE SANITY ===")
print("reduct means:", {k:round(v,2) for k,v in ragg.items()})
print("stability means:", {k:round(v,2) for k,v in sagg.items()})
for metric in ["accuracy","f1","gmean"]:
    _,agg,wtl=results[metric]
    print(f"{metric} agg row: {agg}")
