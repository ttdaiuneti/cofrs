"""Zhou-RS (Zhou and Bao 2023, Algorithm 1; see e1b_zhou_bao.py) in the two auxiliary experiments
that used the earlier forward variant. Only the Zhou-RS column is recomputed; every other method
keeps its stored result.

(1) Synthetic MCAR robustness (protocol of run_reviewer_experiments.run_e5): Breast_Cancer and
    TicTacToe, rates 0-0.4, inject_mcar(seed 42), outer StratifiedKFold(5, seed 42), kNN k=5.
    -> results_new/e5b_zhou_bao.json  {dataset: {rate: {size, accuracy, gmean}}}
(2) Size-matched comparison (protocol of m1b_size_matched.py): for each outer fold the size k is
    the COFRS reduct size stored in results/m1b_size_matched.json. Zhou-Bao ranking: attributes
    kept in T, ordered by ascending t (most discriminating first; ties -> column order), followed
    by the eliminated attributes in reverse elimination order. The top k are evaluated (kNN k=5).
    Wilcoxon (zero_method='wilcox') against the stored COFRS fold means, as in m1b.
    -> results_new/m1b_zhou_bao.json
An empty reduct is evaluated on all attributes (evaluate()) and counted as |C|.
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold
from run_reviewer_experiments import LOADERS, inject_mcar, load_breast_cancer, load_tictactoe, mean_std
from prototype_medical_compare import preprocess_minmax, evaluate
from e1b_zhou_bao import attr_sims, consistent

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "results_new")
RES = os.path.join(HERE, "results")
METRICS = ["accuracy", "f1", "gmean"]


def thresholds(Xtr, cols, at):
    return [0.5 * float(Xtr[c].astype(float).std(skipna=True)) if at[c] != "categorical" else 0.0
            for c in cols]


def zhou_bao_full(S, yv):
    """Algorithm 1 plus the bookkeeping needed for a ranking: returns T, DE (in order), t on the BSM."""
    m = len(S)
    C = list(range(m))
    cons = consistent(S, C, yv)
    ii, jj = np.where(np.triu(yv[:, None] != yv[None, :], 1))
    keep = cons[ii] | cons[jj]
    ii, jj = ii[keep], jj[keep]
    BSM = np.stack([S[a][ii, jj] for a in C], axis=1) if len(ii) else np.zeros((0, m), bool)
    t_all = BSM.sum(axis=0)
    zeros = ~BSM
    core = sorted(set(int(np.argmax(r)) for r in zeros[zeros.sum(axis=1) == 1]))
    if np.array_equal(consistent(S, core, yv), cons):
        return core, [a for a in C if a not in core], t_all, True
    cols = [a for a in C if a not in core]
    M = BSM[:, cols]
    DE = []
    while M.size and M.any():
        t = M.sum(axis=0)
        k = int(np.argmax(t))
        DE.append(cols[k])
        M = np.delete(M[~M[:, k]], k, axis=1)
        cols.pop(k)
    T = [a for a in C if a not in DE]
    return T, DE, t_all, False


def ranking(S, yv):
    T, DE, t, _ = zhou_bao_full(S, yv)
    kept = sorted(T, key=lambda a: (t[a], a))
    return kept + list(reversed(DE))


def run_e5b():
    out = {}
    for name, loader in [("Breast_Cancer", load_breast_cancer), ("TicTacToe", load_tictactoe)]:
        X0, y, at = loader(); X0 = preprocess_minmax(X0, at); cols = X0.columns.tolist()
        is_cat = [at[c] == "categorical" for c in cols]
        out[name] = {}
        for r in [0.0, 0.1, 0.2, 0.3, 0.4]:
          st = {"size": [], "accuracy": [], "gmean": []}
          for rep_seed in (range(42, 52) if r > 0 else [42]):  # v4: 10 MCAR draws per rate
            X = inject_mcar(X0, r, seed=rep_seed)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
                Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
                S = attr_sims(Xtr.values.astype(float), is_cat, thresholds(Xtr, cols, at))
                T, DE, _, _ = zhou_bao_full(S, ytr.values)
                e = evaluate(Xtr, ytr, Xte, yte, T, classifier="knn", k=5)
                st["size"].append(len(T) if T else len(cols))
                st["accuracy"].append(e["accuracy"]); st["gmean"].append(e["gmean"])
          if True:
            out[name][f"{r:.2f}"] = {k: mean_std(v) for k, v in st.items()}
            print("e5b", name, r, out[name][f"{r:.2f}"]["size"]["mean"], flush=True)
    json.dump(out, open(os.path.join(NEW, "e5b_zhou_bao.json"), "w"), indent=1)


def run_m1b():
    stored = json.load(open(os.path.join(RES, "m1b_size_matched.json")))
    out = {}
    for name, loader in LOADERS:
        X, y, at = loader(); X = preprocess_minmax(X, at); cols = X.columns.tolist()
        is_cat = [at[c] == "categorical" for c in cols]
        folds = []
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            k = stored[name]["folds"][fold]["k"]
            S = attr_sims(Xtr.values.astype(float), is_cat, thresholds(Xtr, cols, at))
            idx = ranking(S, ytr.values)[:k]
            e = evaluate(Xtr, ytr, Xte, yte, idx, classifier="knn", k=5)
            folds.append({"fold": fold, "k": k, "subset": [cols[i] for i in idx], **{m: e[m] for m in METRICS}})
        out[name] = {"folds": folds, "summary": {m: float(np.mean([f[m] for f in folds])) for m in METRICS}}
        print("m1b", name, out[name]["summary"], flush=True)
    names = [n for n, _ in LOADERS]
    tests = {}
    for m in METRICS:
        c = np.array([stored[n]["summary"]["cofrs"][m] for n in names])
        o = np.array([out[n]["summary"][m] for n in names])
        d = c - o
        W, p = wilcoxon(c, o, zero_method="wilcox")
        tests[m] = {"cofrs_mean": float(c.mean()), "ctrl_mean": float(o.mean()),
                    "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "W": float(W), "p": float(p)}
    out["_wilcoxon"] = tests
    print(json.dumps(tests, indent=1))
    json.dump(out, open(os.path.join(NEW, "m1b_zhou_bao.json"), "w"), indent=1)


if __name__ == "__main__":
    run_e5b()
    run_m1b()
