#!/usr/bin/env bash
# Recompute statistics and LaTeX fragments from committed results/*.json
set -euo pipefail
cd "$(dirname "$0")"
python3 reviewer_stats_k6.py
python3 generate_cd_diagrams.py
python3 compute_reduct_stability.py
echo "Done. See output/ and results/rank_results.json"
