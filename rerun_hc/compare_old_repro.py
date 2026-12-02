"""Check that the stock scripts (run unpatched on the original 27-attribute Horse_Colic) reproduce the
stored results_v2 entries. Usage: python3 compare_old_repro.py OLD_REPRO_DIR
Compares every numeric leaf except runtimes / wall time (machine dependent)."""
import json
import math
import os
import sys

D = sys.argv[1]
CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V2, NEW = os.path.join(CODE, "results_v2"), os.path.join(CODE, "results_new")
HC = "Horse_Colic"
L = lambda d, f: json.load(open(os.path.join(d, f)))
SKIP = ("runtime", "wall_time", "time")


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if any(s in k for s in SKIP):
                continue
            if k not in b:
                out.append((path + "/" + k, "missing in new")); continue
            out += diff(a[k], b[k], path + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "len %d vs %d" % (len(a), len(b))))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, "%s[%d]" % (path, i))
    elif isinstance(a, float) or isinstance(b, float):
        try:
            if not (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (a != a and b != b)):
                out.append((path, "%r vs %r" % (a, b)))
        except TypeError:
            out.append((path, "%r vs %r" % (a, b)))
    elif a != b:
        out.append((path, "%r vs %r" % (a, b)))
    return out


def count_leaves(o):
    if isinstance(o, dict):
        return sum(count_leaves(v) for k, v in o.items() if not any(s in k for s in SKIP))
    if isinstance(o, list):
        return sum(count_leaves(v) for v in o)
    return 1


checks = [
    ("main (results_horse_colic.json)", L(V2, "results_horse_colic.json"), L(D, "results_horse_colic.json")),
    ("e2 COFRS-min", L(V2, "reviewer_e2_frfs.json")[HC], L(D, "reviewer_e2_frfs.json")[HC]),
    ("e3 ablation", L(V2, "reviewer_e3_ablation.json")[HC], L(D, "reviewer_e3_ablation.json")[HC]),
    ("e4 delta", L(V2, "reviewer_e4_delta.json")[HC], L(D, "reviewer_e4_delta.json")[HC]),
    ("e1b Zhou-RS", L(NEW, "e1b_zhou_bao.json")[HC], L(D, "e1b_zhou_bao.json")[HC]),
    ("e1c Zhou sens", L(NEW, "e1c_zhou_bao_sens.json")[HC], L(D, "e1c_zhou_bao_sens.json")[HC]),
    ("m6 FRFS_JS", L(V2, "m6_baselines.json")[HC]["FRFS_JS"], L(D, "m6_baselines.json")[HC]["FRFS_JS"]),
    ("m6b NETR", L(NEW, "m6b_netr_wu.json")[HC], L(D, "m6b_netr_wu.json")[HC]),
    ("baseline_sensitivity", L(NEW, "baseline_sensitivity.json")[HC], L(D, "baseline_sensitivity.json")[HC]),
]
m1_old, m1_new = L(V2, "m1b_size_matched.json")[HC], L(D, "m1b_size_matched.json")[HC]
m1_old = json.loads(json.dumps(m1_old))
checks.append(("m1b (cofrs, k, Tol-RS/FR-IC/FRFS trunc per fold)",
               {"folds": [{"k": f["k"], "delta": f["delta"], "cofrs": f["cofrs"],
                           "trunc": {m: f["trunc"][m] for m in ("Tol-RS", "FR-IC", "FRFS")}} for f in m1_old["folds"]]},
               {"folds": [{"k": f["k"], "delta": f["delta"], "cofrs": f["cofrs"],
                           "trunc": {m: f["trunc"][m] for m in ("Tol-RS", "FR-IC", "FRFS")}} for f in m1_new["folds"]]}))
checks.append(("m1b random control (depends on PYTHONHASHSEED)",
               {"r": [f["random"] for f in m1_old["folds"]]}, {"r": [f["random"] for f in m1_new["folds"]]}))
s_old, s_new = L(V2, "reviewer_reduct_stability.json")[HC], L(D, "reviewer_reduct_stability.json")[HC]
checks.append(("stability (Tol-RS, FR-IC, FRFS, COFRS; Zhou-RS entry is rebuilt from e1b)",
               {k: v for k, v in s_old.items() if k != "Zhou-RS"}, {k: v for k, v in s_new.items() if k != "Zhou-RS"}))
bad_total = 0
for name, a, b in checks:
    d = diff(a, b)
    bad_total += len(d)
    print("%-72s leaves=%5d  mismatches=%d" % (name, count_leaves(a), len(d)))
    for p, m in d[:6]:
        print("     ", p, m)
print("TOTAL mismatches:", bad_total)
