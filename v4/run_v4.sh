#!/usr/bin/env bash
# v4 protocol re-run: every step of the stock pipeline, all 11 datasets, outputs in code/v4/results{,_new}
# then build -> code/results_v4 (+aux_new) and the k=6 statistics on results_v4.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
step() { echo "=== $1 $(date +%H:%M:%S)"; shift; "$@"; }
step main      python3 run_all_datasets.py
step reviewer  python3 run_reviewer_experiments.py all
step e2rt      python3 e2_runtime.py
step stab      python3 compute_reduct_stability.py
step m1b       python3 m1b_size_matched.py
step m6        python3 m6_baselines.py
step e1b       python3 e1b_zhou_bao.py
step e1c       python3 e1c_zhou_bao_sens.py
step m6b       python3 m6b_netr_wu.py
step e1d       python3 e1d_zhou_bao_aux.py
step sens      python3 baseline_sensitivity.py
step k6stock   python3 -c "import runpy; runpy.run_path('reviewer_stats_k6.py', run_name='__main__')"
step build     python3 build_results_v2.py
step k6v4      env COFRS_RESULTS_DIR="$(cd .. && pwd)/results_v4" python3 -c "import runpy; runpy.run_path('reviewer_stats_k6.py', run_name='__main__')" > ../results_v4/reviewer_stats_k6_output.txt
echo "=== DONE $(date +%H:%M:%S)"
