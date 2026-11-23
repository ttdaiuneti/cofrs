# COFRS: Conservative Overlap Fuzzy Rough Sets for Incomplete Data

Code and per-fold results for the paper *Conservative Overlap Fuzzy Rough Sets for Incomplete Data*.
COFRS compares objects by their overlap on present attributes, normalised by the fixed number of
attributes |A|, and searches for a reduct by greedy backward elimination on a soft dependency degree.

## Layout

| Path | Content |
|------|---------|
| `prototype_medical_compare.py` | COFRS (R_CO, soft dependency, greedy reduct) and the crisp baselines Tolerance-RS and Tol-RS_tau |
| `datasets.py` | Loaders for the 11 UCI benchmarks |
| `run_all_datasets.py` | Main pipeline: 5-fold CV on 11 datasets |
| `run_reviewer_experiments.py` | Zhou-RS, COFRS-min, similarity ablation, delta sensitivity, injected missingness |
| `scripts/m6_baselines.py` | Jensen-Shen FRFS and NETR (Wu et al.) re-implementations |
| `scripts/m1b_size_matched.py` | Size-matched control against random and truncated reducts |
| `scripts/baseline_sensitivity.py` | Threshold sensitivity of Tol-RS_tau, Zhou-RS and NETR |
| `analysis/stats.py` | Ranks, Friedman, Nemenyi CD, exact Wilcoxon with Holm, effect sizes |
| `results/`, `results_new/` | Per-fold JSON results used for every table and number in the paper |

## Quick check from the shipped results

```bash
pip install -r requirements.txt
python3 analysis/stats.py results
python3 reviewer_stats_k6.py
```

## Re-running the experiments

The full pipeline takes several hours (Hypothyroid and the nested delta search dominate) and
downloads the UCI data.

```bash
python3 run_all_datasets.py
python3 run_reviewer_experiments.py all
python3 scripts/m6_baselines.py
python3 scripts/m1b_size_matched.py
python3 scripts/baseline_sensitivity.py
```

## Protocol

- Outer CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- COFRS delta: chosen on the training fold by nested 5-fold CV, G-mean criterion, grid {0.05, ..., 0.30}.
- Reduct search: epsilon = 0.001, degeneracy floor tau = 0.05.
- Classifiers: kNN (k = 5), RBF-SVM (C = 1), naive Bayes.
- Baseline thresholds are fixed, not tuned: 0.1*range (Tol-RS_tau), 0.5*std (Zhou-RS), delta = 0.20 (COFRS-min), lambda = 0.15 range (NETR).

## License

MIT, see `LICENSE`.
