"""Common setup for the Horse_Colic re-run (wrapper around the unchanged stock scripts).

Import this module FIRST in every wrapper script. It
  1. sets COFRS_RESULTS_DIR (default code/results_hc) so scripts/paths.py writes there;
  2. puts code/scripts first and code/ second on sys.path (and PYTHONPATH for joblib workers),
     so every stock module is imported unchanged (scripts/ copies of datasets.py,
     prototype_medical_compare.py, run_reviewer_experiments.py are byte-identical to the
     top-level ones; run_all_datasets.py, compute_reduct_stability.py exist only top-level);
  3. imports prototype_medical_compare and replaces load_horse_colic by a version that drops
     Attr3, Attr24..Attr27 BEFORE any other stock module is imported;
  4. asserts the patched loader gives 22 attributes (target Attr23 removed as before).
Set HC_UNPATCHED=1 to skip step 3 and HC_OUT_DIR to redirect outputs (used only to check that the stock
scripts reproduce the stored 27-attribute results; see verify.sh).
"""
import os
import sys

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS = os.path.join(CODE, "scripts")
HC_DIR = os.environ.get("HC_OUT_DIR", os.path.join(CODE, "results_hc"))
os.makedirs(HC_DIR, exist_ok=True)
os.environ.setdefault("COFRS_RESULTS_DIR", HC_DIR)
os.environ["PYTHONPATH"] = os.pathsep.join([SCRIPTS, CODE] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
for p in (CODE, SCRIPTS):  # scripts ends up first
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import prototype_medical_compare as M  # noqa: E402

DROP = ["Attr3", "Attr24", "Attr25", "Attr26", "Attr27"]
_orig_load = M.load_horse_colic
UNPATCHED = os.environ.get("HC_UNPATCHED") == "1"


def load_horse_colic_clean():
    X, y, t = _orig_load()
    X = X.drop(columns=DROP)
    t = {c: t[c] for c in X.columns}
    assert M.build_attr_types_horse(X) == t, "attribute types differ from re-inference"
    return X, y, t


def assert_clean(loader=None):
    X, y, t = (loader or M.load_horse_colic)()
    if UNPATCHED:  # only verify_old_repro.py: original 27-attribute data
        assert X.shape == (299, 27), X.shape
        print("UNPATCHED Horse_Colic X.shape =", X.shape, flush=True)
        return X, y, t
    assert X.shape == (299, 22), X.shape
    assert not (set(DROP) & set(X.columns)), "dropped column still present"
    assert "Attr23" not in X.columns and len(t) == 22 and len(y) == 299
    print("Horse_Colic X.shape =", X.shape, "| columns:", list(X.columns), flush=True)
    return X, y, t


if not UNPATCHED:
    M.load_horse_colic = load_horse_colic_clean
    assert_clean()
