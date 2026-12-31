# NAIL v5 · Joint optimization

Use `fit_transfer(xs, weak, ox, transfer_options(joint=True))` or MATLAB mode `'joint'`. This is a research extension of NAIL. The [v4 initializer](EVIDENCE.md), the fixed offset, the observed-only focal loss, L₂,₁ reconstruction, HSIC and weight updates stay the same. The question for this release is whether the two optimization steps improve the ranking **after** initialization.

## Update rule

With more than 32 labels, use the same regime boundary as the v4 initializer. For label $j$, let $m_j$ be its observed count, $s_j$ its observed positive count and $c$ the number of labels. Compute once

$$
p_j = \frac{s_j + 1/2}{m_j+1}, \qquad v_j=\frac{1}{p_j(1-p_j)},\qquad
w_j = \frac{c v_j}{\sum_i v_i}.
$$

Scale the v4 intercept direction elementwise by $w$. The half counts keep it finite even for a column with no observations. This diagonal scaling uses an estimate of marginal Bernoulli variance. It approximates neither the full joint Hessian nor an exact Newton step for focal loss.

For latent dimension $k$, multiply the v4 **centered** label mapping direction by $k$. The rows of $F$ sum to $k$ and the intercept already handles the constant component. The change removes the extra factor of $k$ in the usual step denominator for the remaining contrasts. Both changes are proposals in the same projected line search. It checks the original objective with the original gradient and the proposed displacement. Descent applies to each step at fixed weights. The objective can change when the weights are updated.

For 32 or fewer labels, the v4 optimizer is unchanged. The cutoff is a design choice. Only Corel5k (260 labels) exercises the new directions in the four benchmarks. Development used seeds 601–603. Trials with inverse variance scaling on smaller label sets lost F1 on Pascal07. The two steps, hyperparameters, threshold and masks were fixed before the main and confirmation comparisons.

## Results

Both [main](../results/joint_sweep.csv) and [confirmation](../results/joint_sweep_confirm.csv) sweeps use linear HSIC on Corel5k. Each row averages ten splits. The label masks are nested within a split. 50% of each view is missing.

| Missing labels | Start RS | v4 RS | v5 RS | Confirmation start RS | Confirmation v4 RS | Confirmation v5 RS |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 0.96456 | 0.96246 | 0.96948 | 0.95763 | 0.95469 | 0.96469 |
| 20% | 0.95314 | 0.95079 | 0.95797 | 0.94876 | 0.94707 | 0.95388 |
| 30% | 0.94603 | 0.94422 | 0.95034 | 0.94337 | 0.94162 | 0.94796 |
| 40% | 0.93636 | 0.93518 | 0.94004 | 0.93504 | 0.93382 | 0.93885 |
| 50% | 0.92258 | 0.92199 | 0.92519 | 0.92078 | 0.92004 | 0.92374 |

- **Contribution of the updates.** RS beats both `start` and `v4` in 100/100 paired cases. AP beats the start in 87/100, micro-F1 in 88/100. The five rates share rows and are correlated. The counts are descriptive.
- **Which update matters?** Removing intercept scaling (`no_bias_scaling`) lowers RS in all 100 cases. Disabling only the mapping change (`no_head_scaling`) gives slightly higher mean RS at every rate. Keeping both improves F1 over scaling only the intercept in 90/100 comparisons.
- **Controls.** Full v5 beats the uniform-weight model in mean RS at every rate in both suites. The squared-loss variant gives higher mean RS at all five rates in both suites. Full v5 has higher mean main AP and F1 than squared loss from 20% to 50% missingness. There is no general ranking advantage for the robust losses.
- **Gaussian HSIC.** See the [paired results](../results/joint_summary.csv). On hidden Corel5k labels, main AP changes from 0.56891 to 0.56877 and confirmation AP from 0.56637 to 0.56675. On fully unlabeled rows, mean AP falls in both groups. F1 improves over v4 on all 20 splits for each task. Results on the three smaller label spaces match v4.
- **Rare labels.** The [frequency breakdown](../results/joint_frequency.csv) groups labels using only observed positive counts. For each target positive we count the fraction of scored negatives on its row ranked strictly lower, then average over eligible positives. RS instead gives each eligible row equal weight. For columns with at most five visible positives, the hidden win fraction drops from 0.74068 to 0.72912 while micro-recall rises from 0.01845 to 0.01930. The rank gains concentrate in better represented labels. The CSV includes both tasks and averages over 20 splits.
- **Other claims.** In the [Gaussian controls](../results/joint_ablation.csv), full v5 beats BCE in mean hidden F1 and recall on all four clean datasets. With [Emotions noise](TRANSFER.md), F1 improves over squared loss (0.59983 vs 0.56167), HS ties and AP is slightly lower. The [HSIC diagnostic](../results/joint_dependence.csv) finds lower summed row norms in 80/80 comparisons using a common post-fit measure. AP improves in 10, ties in 54 and declines in 16. These results support decorrelation but give mixed evidence on prediction.

## Computation

Python reuses the radial basis kernel buffer in row tiles, gathers large kernel submatrices in blocks and avoids sorting simplex rows whose affine projection is already feasible. For two sparsely overlapping views, it normalizes blocks before scattering them. Kernel storage remains quadratic. The shared dense ridge solve can still take cubic time.

Use `both_kernels=True` to run the two HSIC variants on one feature preparation, label estimate and ridge solve. Each optimization constructs its own factors. No state is kept across calls. The [paired timing study](../results/joint_kernels.csv) compares this call with two separate v5 fits, alternating order on seeds 1–10. Time columns are medians in seconds, speedups are median paired ratios, and the last columns are maximum absolute score discrepancies. The single-kernel comparison in `joint_summary.csv` instead measures v4 vs v5. Both studies use one BLAS thread and include preprocessing through scoring, excluding I/O, sampling and metric calculation. Timings vary with CPU load.

## Reproduce

Install [requirements](../requirements.txt) and [prepare the data](../datasets/README.md) first. The trusted checkout below supplies the timed v4 baseline. Without `--v4`, the script uses the in-tree v4 option and records this in the CSV. Optionally add `--reference runs/evidence` to the first evaluation to verify seeds 1–10 against v4 archives.

```bash
git worktree add --detach ../nail-v4 c5d4f38312cff0e8663a3cb59d158dab469867fb
python experiments/evidence.py --joint --v4 ../nail-v4
python experiments/evidence.py --joint --replay
python experiments/frequency.py
python experiments/kernels.py
python experiments/sweep.py --joint
python experiments/sweep.py --joint --out runs/joint/confirm_sweep --seeds 701 702 703 704 705 706 707 708 709 710
python experiments/transfer_ablation.py --joint
python experiments/dependence.py --joint
python experiments/check_native.py --joint --data emotions yeast corel5k pascal07
```

Results go under `runs/joint`. Both sweep directories contain a `joint_sweep.csv` file. The published confirmation copy is named `joint_sweep_confirm.csv`. Sweep deltas are full minus the listed control. Main summary deltas are v5 minus v4. Wins require strict improvement. Standard deviations use the sample denominator.

For an existing archive, run `python experiments/prepare_data.py --check` followed by `python experiments/evidence.py --joint --audit` to check and rescore all 80 splits. Use `--replay` in place of `--audit` to also refit seeds 1 and 701 on each dataset, including the linear and unrestricted predictions where stored. MATLAB and Octave use a separate random stream in `run_alg`. The parity test supplies identical masked inputs in both languages.

The [evaluation protocol](METHOD.md) targets missing training labels. Splits use 70% training rows, stratified masking of each label's positives and negatives, and 2,000 sampled rows per image dataset. Only the Pascal07 benchmark assumes every image has a positive label. See `unrestricted` for the alternative. The remaining 30% of rows contribute observed features in this transductive setup. Confirmation seeds 701–710 give new splits of the same source data and may overlap earlier samples. The original paper's split IDs, masks and tuned settings were unavailable. The comparisons to [Table 1](https://arxiv.org/pdf/2201.01079) are numerical checks only.
