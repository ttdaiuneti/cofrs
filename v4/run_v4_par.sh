#!/usr/bin/env bash
# v4: parallel completion of the pipeline. The original 'reviewer all' process (E3 running) is left alone
# until reviewer_e3_ablation.json appears, then stopped; E4 and E5 run as separate processes.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
mkdir -p logs
REV_PID="$1"
run() { local tag=$1; shift; ( echo "start $(date +%H:%M:%S)"; "$@"; echo "exit $? $(date +%H:%M:%S)" ) > logs/$tag.log 2>&1 & echo $! > logs/$tag.pid; }
run e4   python3 run_reviewer_experiments.py e4
run e5   python3 run_reviewer_experiments.py e5
run e2rt python3 e2_runtime.py
run stab python3 compute_reduct_stability.py
run m1b  python3 m1b_size_matched.py
run m6   python3 m6_baselines.py
run e1b  python3 e1b_zhou_bao.py
run e1c  python3 e1c_zhou_bao_sens.py
run m6b  python3 m6b_netr_wu.py
run sens python3 baseline_sensitivity.py
# stop the old reviewer process once E3 is saved (it would otherwise start E4/E5 again)
while kill -0 "$REV_PID" 2>/dev/null; do
  if [ -f results/reviewer_e3_ablation.json ]; then sleep 5; kill "$REV_PID" 2>/dev/null; echo "e3 saved, reviewer stopped $(date +%H:%M:%S)"; break; fi
  sleep 30
done
# e1d needs m1b_size_matched.json
while kill -0 "$(cat logs/m1b.pid)" 2>/dev/null; do sleep 30; done
run e1d python3 e1d_zhou_bao_aux.py
for t in e4 e5 e2rt stab m1b m6 e1b e1c m6b sens e1d; do
  while kill -0 "$(cat logs/$t.pid)" 2>/dev/null; do sleep 30; done
done
grep -H "^exit" logs/*.log
echo "=== k6stock $(date +%H:%M:%S)"; python3 -c "import runpy; runpy.run_path('reviewer_stats_k6.py', run_name='__main__')" > logs/k6stock.log 2>&1 || echo "k6stock FAILED"
echo "=== build $(date +%H:%M:%S)"; python3 build_results_v2.py > logs/build.log 2>&1 || echo "build FAILED"
echo "=== k6v4 $(date +%H:%M:%S)"; env COFRS_RESULTS_DIR="$(cd .. && pwd)/results_v4" python3 -c "import runpy; runpy.run_path('reviewer_stats_k6.py', run_name='__main__')" > ../results_v4/reviewer_stats_k6_output.txt 2> logs/k6v4.err || echo "k6v4 FAILED"
echo "=== DONE $(date +%H:%M:%S)"
