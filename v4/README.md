# v4: fold-wise preprocessing

This directory produces `../results_v4/`, the result set used by the paper. It is a copy of the
experiment code in the repository root and `scripts/`, with the changes below (marked "v4" in the
source). The code and result sets outside this directory are unchanged.

1. `preprocess_minmax` no longer scales continuous attributes on the whole dataset. It only
   label-encodes categorical attributes and records the attribute types (`DataFrame.attrs`).
2. `evaluate()`: on each training part, continuous attributes get median imputation and min-max
   scaling, categorical attributes get most-frequent imputation and one-hot encoding
   (a `ColumnTransformer` fitted on the training part only). This holds for the outer folds and for
   the inner folds that select delta.
3. Jensen-Shen FRFS (`m6_baselines.py`): sigma and ranges from the training fold.
4. NETR (`m6b_netr_wu.py`): Euclidean distances on attributes min-max scaled with the range of the
   (inner) training part.
5. `baseline_sensitivity.py`: the NETR variant uses training-fold ranges.
6. `m1b_size_matched.py`: the random control is seeded with `zlib.crc32(name)`, so it does not depend
   on Python's per-process hash seed.
7. Injected missingness (`run_e5`, `e1d` `run_e5b`): 10 draws per nonzero rate (seeds 42-51).
8. Horse_Colic is loaded without Attr3 (hospital number) and Attr24-27 (post-surgery lesion), as in
   `results_v3/`.
9. `netcache.py`: UCI downloads are cached in `data_cache/`.
10. `e2_runtime.py` measures the COFRS-min search time; `stability_fixed_delta.py` gives the COFRS
    reduct stability at the fixed delta = 0.20 (`results_v4/aux_new/`).
11. The COFRS-min similarity builder caches each attribute's similarity matrix on first use, as the
    COFRS search does, so both methods are timed with the same implementation. Reducts and
    dependency values are unchanged.

The reduct searches use bandwidths and ranges from the training part and are invariant to positive
affine rescaling of the attributes, so step 1 does not change the reducts. The tuned delta can change
in a few folds because the inner selection uses the classifier.

## Running

```bash
cd v4
bash run_v4.sh            # all steps in sequence, then the build of ../results_v4 and the statistics
```

`run_v4_par.sh` runs the independent steps in parallel. Runtimes should be measured with
`e2_runtime.py` and `e1b_zhou_bao.py` run alone.
