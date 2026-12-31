# NAIL v4 experiments

Run `fit_transfer(..., evidence=True)` in Python or `nail_enhanced(..., struct('mode','evidence'))` in MATLAB. These extensions build on the [v3 initializer](TRANSFER.md). The original factor constraints are available in [paper mode](METHOD.md). All versions operate on the supplied rows, including completely unlabeled rows whose observed features contribute to the transductive estimate.

## Estimator

The feature kernel, first label pass, shared ridge solve, fixed offset, and two projected joint steps use v3 defaults. Only the original observed labels enter the focal loss. Changes to the second label estimate depend on the number of labels.

- **Up to 16 labels**. Multiply the final conditional residual by 1.1 to partially offset covariance shrinkage.
- **17 to 32 labels**. Use positive and negative observations to update the prior log odds, then add the feature contribution described below.
- **Above 32 labels**. Average the log-odds estimate, after applying the sigmoid, with the v3 additive estimate clipped to [0, 1]. This limits the effect of noisy associations among rare labels.

Let p be the vector of half-count smoothed priors, Y the zero-filled positive indicator and M the observed indicator. For target j and observed label i, estimate the conditional probability

$$
C_{ji} = \frac{(Y^T Y)_{ji}+a p_i}{(Y^T M)_{ji}+a}.
$$

Set the diagonal to the corresponding prior. Add the mean of log(C_ji / p_i) over the observed positives and the sum of log((1 − C_ji) / (1 − p_i)) over the observed negatives. Empty sets contribute zero. These log ratios are a scoring heuristic. The output is not a calibrated posterior.

For the feature estimate f from shared ridge regression, let R be the right-hand side with observed residuals and their first-pass conditional estimates. On labeled rows, replace f by f + diag(K) × (f − R) / (ridge + 0.5), with row-wise multiplication. This approximates removing the row's own influence. Completely unlabeled rows do not enter the solve and retain f. Scale each column by 6 / sqrt(p(1 − p) + b), clip to [−8, 8] and call the result L. Add L − d × log(mean(exp(L))) to the label log odds, averaging over rows of the transductive sample.

| Labels | a | b | d |
|---|---:|---:|---:|
| 17–32 | 5 | 0.03 | 1 |
| >32 | 4 | 0.01 | 0.5 |

Clip warm estimates to [0.0001, 0.9999]. The [v3 nonempty option](TRANSFER.md) applies after this step. Only the Pascal07 benchmark enables it. Rows with no observed labels are excluded from that adjustment. The general API defaults to false. Use the `unrestricted` results when all-negative samples are possible.

## Computation and reuse

Both Python and MATLAB avoid a full label Gram when the number of labels is small. For standardized observed label residuals Z, compute the kernel alignment numerator from the inner product of Z and KZ, subtracting the diagonal contribution. Compute the label Gram norm from ZᵀZ and the same diagonal. Fall back to the direct calculation near cancellation. Python also fuses kernels in row tiles and shares label statistics between the two estimates.

For a sweep across weak-label masks, the expensive feature-only computations can be reused. Each call to `combine` recomputes the supervised weights and fused kernel. Rebuild the blocks if the features, feature mask, sample IDs, order, noise or projection width change. Treat the stored view arrays as read-only. Dense kernels still take quadratic space and a full ridge solve can take cubic time.

```python
from nail.refine import prepare_blocks
from nail.transfer import transfer_start

blocks = prepare_blocks(xs, ox)
for weak in weak_matrices:
    prepared, weights = blocks.combine(weak, sharpen=True)
    warm = transfer_start(prepared, weak, evidence=True)
```

See [sweep.py](../experiments/sweep.py) for the joint optimization and uniform-weight control.

## Reproduction

From the project root, install the requirements and prepare the [four inputs](../datasets/README.md). Use a fresh output directory to keep prior results. To match release timings, check out the trusted v3 code separately. The script imports that checkout's Python package.

```bash
git worktree add --detach ../nail-v3 037fb9380ca0a9d96f8df8c51c44e37467b5b556
python experiments/evidence.py --v3 ../nail-v3
python experiments/evidence.py --replay
python experiments/transfer_ablation.py --evidence
python experiments/sweep.py --evidence
python experiments/dependence.py
python experiments/check_native.py --evidence --data emotions yeast corel5k pascal07
```

Without `--v3`, the baseline uses the optimized code in the current tree. With an existing v3 archive, add `--reference runs/transfer` to check the original IDs, masks and scores for seeds 1–10. A small example is `python experiments/evidence.py --data emotions --seeds 1 --out runs/demo`. The default output directory is `runs/evidence`.

To inspect existing v4 predictions, use `python experiments/prepare_data.py --check` and `python experiments/evidence.py --audit`. The audit checks masks, trace descent at fixed weights and numerical validity, and regenerates trial metrics and summaries, including the starting scores. The replay option adds refits of both methods on seeds 1 and 501 per dataset, plus the linear and unrestricted variants where saved. The separate sweep, ablation and dependence studies use their own scripts. Octave parity uses identical masked inputs for both kernels. The native driver uses its own random stream.

## Reading the results

- [Paired trials](../results/evidence_summary.csv) use the [same evaluation definitions](METHOD.md) as v3. Development used 401–403 for relative feature scale, conditional corrections, smoothing and blending. Main seeds 1–10 repeat the v3 comparisons. Confirmation seeds 501–510 are new splits of the same source data and can share samples. HS uses all target entries. AP, RS and AUC use only target rows containing both classes. F1 is micro-averaged. No hidden counts enter prediction.
- The single-threaded paired timings include preprocessing, both projected updates and scoring. They exclude file access, sampling and metric calculation. Fit order alternates by seed. The README gives the median of the 20 paired CPU ratios per dataset. The CSV reports the two groups separately. Timing varies with shared CPU load.
- [Gaussian ablations](../results/evidence_ablation.csv) hold the masks fixed and include the v3 Emotions noise treatment. The first pass is beneficial for mean hidden AP on all four datasets. At the fixed decision threshold, the focal model improves mean micro-F1 over BCE in all four main comparisons. Emotions under noise gains AP and loses HS relative to v3.
- [Corel5k linear sweep](../results/evidence_sweep.csv) nests 10–50% label missingness for the same ten samples of 2,000 images and 50% missing views. Deltas are full minus each listed variant. Mean RS beats the squared-loss and uniform controls at all five rates. The warm start alone has higher mean RS than the final model at every rate.
- [HSIC diagnostic](../results/evidence_dependence.csv) recomputes the off-diagonal HSIC matrix S on each final set of maps with the same kernel, including when the training penalty was disabled. It reports the off-diagonal mean and the sum of row Euclidean norms of S. The latter is lower with the penalty in 80 of 80 paired fits (4 datasets × 2 kernels × 10 splits). The decrease can be tiny. No binary decisions change on either image dataset. This supports a direct decorrelation effect but does not establish a general prediction gain.

The extended estimator differs from the paper. The original masks and tuned settings were unavailable, and we have not rerun the other published methods. Reaching a published mean here does not establish a replication or superiority under the original protocol.
