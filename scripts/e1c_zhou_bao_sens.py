"""Threshold grid for Zhou-RS (Zhou and Bao 2023, Algorithm 1; see e1b_zhou_bao.py):
continuous attributes related if |v_i - v_j| <= f * std(a), f in {0.25, 0.5, 1.0, 2.0}.
Protocol as baseline_sensitivity.py (min-max preprocessing, outer StratifiedKFold(5, seed 42),
kNN k=5; an empty reduct is evaluated on all attributes and counted as |C|).
Output: results_new/e1c_zhou_bao_sens.json, per dataset and f: per-fold size, acc, gmean, f1."""
import os, json
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from run_reviewer_experiments import LOADERS
from prototype_medical_compare import preprocess_minmax, evaluate
from e1b_zhou_bao import attr_sims, zhou_bao

FS = [0.25, 0.5, 1.0, 2.0]
OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_new", "e1c_zhou_bao_sens.json")

def main():
    out = {}
    for name, loader in LOADERS:
        X, y, at = loader(); X = preprocess_minmax(X, at); cols = X.columns.tolist()
        is_cat = [at[c] == "categorical" for c in cols]
        rec = {str(f): [] for f in FS}
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            arr = Xtr.values.astype(float)
            for f in FS:
                thr = [f * float(Xtr[c].astype(float).std(skipna=True)) if not is_cat[i] else 0.0
                       for i, c in enumerate(cols)]
                red, _, ok = zhou_bao(attr_sims(arr, is_cat, thr), ytr.values)
                r = evaluate(Xtr, ytr, Xte, yte, red, classifier="knn", k=5)
                rec[str(f)].append({"fold": fold, "size": len(red) if red else len(cols), "empty": not red,
                                    "ok": ok, "acc": r["accuracy"], "gmean": r["gmean"], "f1": r["f1"]})
        out[name] = rec; print(name, {f: sum(x["size"] for x in rec[f]) / 5 for f in rec}, flush=True)
    json.dump(out, open(OUTF, "w"), indent=1); print("DONE", OUTF)

if __name__ == "__main__":
    main()
