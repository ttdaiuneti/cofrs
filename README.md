# COFRS: Conservative Overlap Fuzzy Rough Sets for Incomplete Data

Code and results for the paper *Conservative Overlap Fuzzy Rough Sets for Incomplete Data*.
COFRS compares objects by their overlap on present attributes, normalised by the fixed number of
attributes |A|, and searches for a reduct by greedy backward elimination on a soft dependency degree.

## Result sets

| Directory | Content |
|-----------|---------|
| `results_v4/` | **The result set used by the paper.** Produced by `v4/` (see `v4/README.md`): every scaling, imputation and encoding parameter is fitted on the training part of each outer and inner fold, categorical attributes are one-hot encoded for the classifiers, and the injected-missingness runs use 10 draws per rate. `results_v4/aux_new/` holds the threshold-sensitivity, Zhou-RS, NETR and fixed-delta stability files. |
| `results_v3/` | Earlier result set: `results_v2/` with every Horse_Colic entry replaced by the re-run on 22 attributes (see below); all aggregates (ranks, W/T/L, Friedman, size-matched Wilcoxon, stability) recomputed with the same conventions. `results_v3/aux_new/` holds the merged threshold-sensitivity, Zhou-RS and NETR files. |
| `results_v2/` | `results/` with Zhou-RS and NETR re-implemented as in their source papers (`scripts/build_results_v2.py`, inputs in `results_new/`). |
| `results_hc/` | Raw output of the Horse_Colic re-run, including per-fold accuracy, F1, G-mean and reducts for every method (`horse_colic_perfold.json`) and the reproduction checks (`verify_*.txt`). |
| `results/`, `results_new/` | Output of the original runs. |

The result JSONs store mean and standard deviation over the five outer folds. Fold-level values are
stored for Zhou-RS, NETR, the size-matched control and the Horse_Colic re-run.

### Horse_Colic

The UCI file has 27 condition attributes. Attr3 is the hospital number, an identifier with 283
distinct values on 299 cases, and Attr24-Attr27 describe the lesion found at surgery. The paper uses
Horse_Colic without these five columns (22 attributes, 24.35% missing). `run_all_datasets.py` and the
other scripts load all 27 columns and reproduce `results/` and `results_v2/`; the 22-attribute run
is produced by the wrapper in `rerun_hc/`, which patches the loader and runs the unchanged scripts:

```bash
cd rerun_hc && bash run_all.sh
```

The random control of `scripts/m1b_size_matched.py` is seeded with `hash(name)`, which Python
randomises per process. `run_all.sh` sets `PYTHONHASHSEED=935`, the value that reproduces the stored
random draws (`rerun_hc/find_hash_offset.py`).

## JSON keys

| Key | Method in the paper |
|-----|---------------------|
| `tolerance` | Tol-RS (Kryszkiewicz tolerance relation) |
| `FRIC` | Tol-RS_tau (tolerance with a range threshold on continuous attributes) |
| `JFRS` | COFRS (delta tuned by nested CV) |
| `JFRS_fixed` | COFRS at the fixed delta = 0.20 |
| `FullSet` | no reduction |
| `reviewer_e2_frfs.json`, key `FRFS` | COFRS-min (min aggregation, delta = 0.20) |
| `reviewer_e1_zhou.json` | Zhou-RS (Zhou and Bao, Algorithm 1) |
| `m6_baselines.json`, keys `FRFS_JS`, `NETR` | Jensen-Shen fuzzy-rough QuickReduct and NETR (Wu et al.) |
| `m1b_size_matched.json` | size-matched control; key `FRFS` there is the COFRS-min ranking |

## Layout

| Path | Content |
|------|---------|
| `prototype_medical_compare.py` | COFRS (R_CO, soft dependency, greedy reduct) and the crisp baselines Tolerance-RS and Tol-RS_tau |
| `datasets.py` | Loaders for the 11 UCI benchmarks |
| `run_all_datasets.py` | Main pipeline: 5-fold CV on 11 datasets |
| `run_reviewer_experiments.py` | COFRS-min, similarity ablation, delta sensitivity, injected missingness |
| `scripts/e1b_zhou_bao.py`, `scripts/e1c_zhou_bao_sens.py`, `scripts/e1d_zhou_bao_aux.py` | Zhou-RS as Algorithm 1 of Zhou and Bao, its threshold grid, and its size-matched and injected-missingness runs |
| `scripts/m6_baselines.py`, `scripts/m6b_netr_wu.py` | Jensen-Shen FRFS and NETR (Wu et al.) |
| `scripts/m1b_size_matched.py` | Size-matched control against random subsets and baseline rankings |
| `scripts/baseline_sensitivity.py` | Threshold sensitivity of Tol-RS_tau and NETR |
| `scripts/build_results_v2.py`, `rerun_hc/build_results_v3.py` | Builders of `results_v2/` and `results_v3/` |
| `v4/` | Code that produces `results_v4/` (fold-wise preprocessing; see `v4/README.md`) |
| `analysis/stats.py` | Ranks, Friedman, Nemenyi CD, exact Wilcoxon with Holm, effect sizes |

## Quick check from the shipped results

```bash
pip install -r requirements.txt
python3 analysis/stats.py results_v4
```

## Re-running the experiments

The paper's results come from `v4/run_v4.sh` (see `v4/README.md`). The commands below run the earlier pipeline in the repository root.

The full pipeline takes several hours (Hypothyroid and the nested delta search dominate) and
downloads the UCI data.

```bash
python3 run_all_datasets.py
python3 run_reviewer_experiments.py all
python3 scripts/e1b_zhou_bao.py
python3 scripts/m6_baselines.py
python3 scripts/m6b_netr_wu.py
python3 scripts/m1b_size_matched.py
python3 scripts/baseline_sensitivity.py
python3 scripts/build_results_v2.py
cd rerun_hc && bash run_all.sh      # Horse_Colic on 22 attributes -> results_v3/
```

## Protocol

- Outer CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- COFRS delta: chosen on the training fold by nested 5-fold CV, G-mean criterion, grid {0.05, ..., 0.30}.
- Reduct search: epsilon = 0.001, degeneracy floor tau = 0.05.
- Classifiers: kNN (k = 5), RBF-SVM (C = 1), naive Bayes.
- Baseline thresholds are fixed, not tuned: 0.1*range (Tol-RS_tau), 0.5*std (Zhou-RS), delta = 0.20 (COFRS-min), lambda = 0.15 range (NETR).

## License

MIT, see `LICENSE`.
