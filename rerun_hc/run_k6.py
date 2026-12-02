"""Run the stock reviewer_stats_k6.py against results_v3 without editing it (paths.RESULTS -> results_v3)."""
import os
os.environ["COFRS_RESULTS_DIR"] = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v3"))
import hc_common as H  # noqa: F401  (puts code/scripts first so paths.py honours COFRS_RESULTS_DIR)
import runpy
import paths
assert str(paths.RESULTS) == os.environ["COFRS_RESULTS_DIR"], paths.RESULTS
runpy.run_path(os.path.join(H.CODE, "reviewer_stats_k6.py"), run_name="__main__")
