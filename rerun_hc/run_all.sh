#!/usr/bin/env bash
# Exact command sequence used for the Horse_Colic re-run (22 attributes). Run from code/rerun_hc/.
# PYTHONHASHSEED=935 makes hash("Horse_Colic") % 1000 == 564, the offset that reproduces the stored random
# control of m1b_size_matched.py (found by find_hash_offset.py); it only affects the m1b random control.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=935
python3 run_hc.py main                       # results_hc/results_horse_colic.json, results_final_11datasets.json (1 dataset)
python3 run_hc.py e234 e1b e1c m6 m6b m1b sens stab
python3 run_hc.py perfold                    # results_hc/horse_colic_perfold.json
python3 build_results_v3.py --selftest "${TMPDIR:-/tmp}/selftest_v2"   # conventions: v2 rebuilt from v2 must be byte-identical
python3 build_results_v3.py                  # results_v3 (+ results_v3/aux_new)
python3 run_k6.py > ../results_v3/reviewer_stats_k6_output.txt        # stock reviewer_stats_k6.py on results_v3
# run_k6.py rewrites results_v3/rank_results.json with indent=2; the build's indent=1 layout (same numbers) was restored by hand.
# Optional reproduction check of the 27-attribute results:
# OLD_REPRO_DIR=<dir of an unpatched run: HC_UNPATCHED=1 HC_OUT_DIR=<dir> python3 run_hc.py main e234 e1b e1c m6 m6b m1b sens stab perfold> python3 verify_and_table.py
