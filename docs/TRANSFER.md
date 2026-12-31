# NAIL v3 experiments

The transfer estimator extends the [v2 model](METHOD.md). All three versions remain available and share the same target masks, losses and evaluation definitions. Use `fit_transfer` in Python or the `transfer` mode of `nail_enhanced` in MATLAB. The paper's factor restrictions remain available separately in `paper` mode.

## Two conditional estimates and one feature solve

1. Form centered label residuals from the observed entries. Estimate residuals of missing labels using the conditional covariance for up to 16 labels, or the pairwise association map from v2 for larger problems. The latter has shrinkage 6 and normalization coefficient 0.25 for 17–32 labels, then 4 and 0.05 above 32.
2. On rows with at least one known label, use observed residuals when available and conditional estimates elsewhere. Solve one multi-output kernel ridge system with penalty 4. The residuals are already dense, so omit the previous observation-rate multiplier. Rows with no observed labels do not appear on the right-hand side. For at least four views, normalize the fourth powers of the smoothed view reliabilities before kernel fusion and factor updates.
3. Call the feature estimate f. Apply the same conditional map to the observed portion of the remaining error (y − prior − f). The warm probability is prior + scale × f + this correction, clipped to [0.0001, 0.9999]. Use scale 1.5 up to 16 labels and 2 otherwise.
4. Preserve the fixed residual offset and run two projected NAIL updates with λ = 1, μ = 100, rank ratio 0.8 and σ = 1. Only originally observed entries enter the focal loss. The estimator is transductive. Export scores through `model.scores()` in Python or output P in MATLAB.

The optional `nonempty` setting assumes a sample has at least one positive label. The benchmark enables this only for Pascal07. For a partially labeled row with no known positive, approximate the probability of at least one missing positive by one minus the product of the missing negative probabilities. Divide its missing warm probabilities by this value floored at 0.1, then clip again. The adjustment uses no true label counts. It directly modifies only those warm entries. Shared factors may affect other final predictions. The general API defaults to false. The `unrestricted` rows in the CSV show results with this assumption turned off.

The Python implementation caches the deterministic projection, reuses distance buffers, and solves positive definite systems through Cholesky factors. For labeled rows, the prediction uses K_LL × coefficients = right-hand side − ridge × coefficients. It forms the explicit cross-kernel product for unlabeled rows only. Both v2 and v3 in the current tree use these optimizations. Dense kernels still require quadratic memory and solving can take cubic time.

## Reproduce the comparison

From the repository root, after installing requirements, use a fresh output directory for new runs.

```bash
python experiments/prepare_data.py
python experiments/transfer.py --data emotions --seeds 1 --out runs/demo
python experiments/transfer.py
python experiments/transfer.py --replay
python experiments/transfer_ablation.py
python experiments/check_native.py --transfer --data emotions yeast corel5k pascal07
```

With archived data and predictions already unpacked, run `python experiments/prepare_data.py --check` followed by `python experiments/transfer.py --audit` to rescore all 80 trials. Use `--replay` for eight additional fits (seeds 1 and 301 per dataset). Both commands regenerate the two aggregate CSVs under `runs/transfer`. NumPy and BLAS versions can affect numerical agreement. Native Twister splits differ from the NumPy stream. The cross-language script passes the same masked inputs to both solvers.

For timing against the previous release, check out the pinned v2 commit in a second directory. The script imports Python code from the directory you specify. Use only a trusted source tree.

```bash
git worktree add --detach ../nail-v2 937c2a0994c4073a166503bd596d305e7b644daa
python experiments/time_release.py ../nail-v2 --check
```

## Reading the evidence

- Development used seeds 201–203 to explore ridge strength, conditional correction, iteration count, view weighting and optional row rescaling. The two evaluation sets use 1–10 and 301–310 with a fixed configuration. The first set repeats the published v2 splits. The second set has fresh splits of the same finite benchmarks. These are repeated-split comparisons, without a claim of independence or external validation.
- [Transfer summary](../results/transfer_summary.csv) reports means, sample SD, v3 minus v2 deltas and strict wins. HS scores all target entries at p > 0.5. AP, RS and AUC average over rows with both outcomes in the target subset. F1 and recall are micro-averaged. The within-tree timing columns use the new kernels in both estimators. The v2_short control uses two updates. The start rows measure the initial score before optimization.
- [Release timings](../results/transfer_timing.csv) use seeds 301–310 and the original v2 code. Alternate fitting order on a shared CPU with one BLAS thread. Include preprocessing, initialization, optimization and scoring. Exclude input loading, splitting, metrics and file operations. Each speedup is the median of the paired v2/v3 time ratios. The median of times in each column is reported separately.
- [Ablation means](../results/transfer_ablation.csv) use the first ten seeds and Gaussian HSIC at 50% missing views and labels. Each variant uses the same masks. The no_propagation control zeros the missing residuals before ridge fitting, keeping the second correction and scale. Uniform also disables initial adaptive weights. The noise experiment reuses the v2 Emotions perturbations. The historical five-rate linear sweep and comparison.csv refer to v2.
- Predictions for v2, v2_short and v3 are saved in NPZ files alongside masks, source row IDs, final v3 weights and the v3 trace. Main seeds include linear predictions. Pascal07 also includes unrestricted scores. Additional ablation and timing files hold one row per run and task or timing pair.

Across the main splits, the full model improves hidden-label AP over omitting the first conditional pass on all four datasets. The gap over disabling HSIC is negligible. Uniform weighting has mixed effects. Corel5k hidden RS drops from 0.91322 to 0.90975 even though its AP improves. The fixed threshold gives higher micro-F1 with the focal term than with BCE on these runs. The original comparison methods have not been rerun.
