# NAIL v7 · Learning from sparse positive labels

Use `transfer_options(support=True)` with `fit_transfer` in Python or `struct('mode','support')` with `nail_enhanced` in MATLAB. See the [quick start](../README.md) for masks and input shapes. [v6](BALANCED.md) remains available as `balanced`. This experimental extension preserves the masked reconstruction term, focal loss and adaptive HSIC. The [reference implementation](METHOD.md) is available separately.

## What changes

**More than 32 labels.** Corel5k has 260 labels. Begin with the same [warm probabilities](BALANCED.md) $W$ as v6. For column $j$ with $s_j$ observed positives among $m_j$ observed labels, set $p_j=(s_j+0.5)/(m_j+1)$. Let $q$ be the mean observed fraction over rows with at least one visible label. Define

$$
v=\min(1,4(1-q)^2),\qquad A_{ij}=1-8vW_{ij},\qquad h_j=1+v\left(\frac{1}{\sqrt{\max(p_j,1/4096)}}-1\right).
$$

1. A change $\Delta b_j$ in the label coefficient now changes the logit on row $i$ by $A_{ij}\Delta b_j$. A uniform shift can suppress the few likely positives along with the many likely negatives. The fixed design $A$ allows these rows to move in opposite directions. It adds no trainable parameters. With masked logit derivative $D$, the coefficient gradient is $\sum_i A_{ij}D_{ij}$. Line search uses this derivative and the updated logits. The v6 inverse variance scaling and the $0.04q$ RMS limit on the proposed coefficient direction still apply.
2. Multiply column $j$ of the centered label mapping direction by $h_j$. This boosts steps for rare columns by a factor of at most 64. Both changes vanish at full coverage. Each accepted update must decrease the objective at fixed weights. Weights can change between steps.

The stored offset starts at the warm residual. Each accepted step adds $(A_{ij}-1)\Delta b_j$ to it while updating the coefficient by $\Delta b_j$. Always use `model.scores()` or the returned MATLAB probabilities. Dropping the offset discards part of the learned predictor.

**17–32 labels.** Pascal07 has 20 labels. For each target $j$ and observed label $i$, estimate the conditional probabilities $P(Y_i=1\mid Y_j=1)$ and $P(Y_i=1\mid Y_j=0)$ using rows on which both are observed. Smooth each with five pseudo-observations at prior $p_i$. The denominator of the likelihood ratio now uses the negative target condition in place of the marginal. Self-evidence is zero. Combine the mean positive log ratio with 0.75 times the sum of the negative log ratios. The column centering term uses the log mean exponential of feature corrections clipped to $[-2,2]$. The individual corrections retain the $[-8,8]$ bounds. The subsequent two updates use the v6 optimizer for this label range.

**Up to 16 labels.** Emotions and Yeast have identical Gaussian v6 and v7 predictions in all 40 comparisons. With two views and fewer overlapping rows than one tenth of the supervised row count, Python now gathers just the normalized kernel blocks requested by the Schur solve. This avoids allocating the full fused matrix. Other shapes retain the dense path. The MATLAB initializer skips unsupervised rows for large binary count products and uses single precision for exact integer counts through $2^{24}$ rows, then returns to double precision.

## Evaluation

The rules above are empirical. Development used Corel5k and Pascal07 seeds 1001–1003. Each has only one dataset in its label range. We used the same rules on the ten previously used main splits (1–10) and ten additional splits (1101–1110), with no per-split tuning. The new confirmation group differs from the one in the v6 report. All comparisons here rerun the baseline on matching splits.

The [protocol](METHOD.md) samples 2,000 rows for each image dataset and uses all rows for Emotions and Yeast. It masks 50% of each view and hides positives and negatives separately within each training label column, rounding down. The primary task scores hidden labels on training rows (70%). The remaining rows have no visible labels. Their features participate in fitting, so their scores measure transductive completion. AP and ranking score (RS) average over rows having both outcomes among their targets. Decisions always use probability strictly above 0.5.

The [split summaries](../results/support_summary.csv) separate main and confirmation results. [Paired differences](../results/support_pairs.csv) use v7 minus the named control. The 95% intervals use 10,000 percentile bootstrap draws, resampling splits within each group. For the five nested label masks, average each seed over rates before resampling. Wins are strict. Intervals describe split variability on these data with no adjustment for multiple comparisons.

### Gaussian HSIC at 50% missing views and labels

Values average 20 paired splits. The start column is the v7 initialization, shared with v6 on Corel5k. The last two columns compare v7 with v6.

| Dataset and targets | Metric | v6 | Start | v7 | 95% interval for change | Wins |
|---|---|---:|---:|---:|---:|---:|
| Corel5k hidden | Micro-F1 | 0.36023 | 0.35499 | 0.37742 | [+0.01590, +0.01853] | 20 |
| Corel5k hidden | Recall | 0.24473 | 0.23987 | 0.26369 | [+0.01788, +0.02012] | 20 |
| Corel5k hidden | RS | 0.92627 | 0.92401 | 0.92598 | [−0.00045, −0.00014] | 4 |
| Corel5k hidden | AP | 0.56893 | 0.56830 | 0.56900 | [−0.00055, +0.00067] | 11 |
| Corel5k holdout | Micro-F1 | 0.19988 | 0.19415 | 0.21788 | [+0.01635, +0.01948] | 20 |
| Pascal07 hidden | Micro-F1 | 0.37455 | 0.38101 | 0.38968 | [+0.01247, +0.01794] | 20 |
| Pascal07 hidden | Recall | 0.26649 | 0.27292 | 0.28402 | [+0.01479, +0.02034] | 20 |
| Pascal07 hidden | HS | 0.93527 | 0.93551 | 0.93529 | [−0.00016, +0.00022] | 9 |
| Pascal07 hidden | AP | 0.67512 | 0.67391 | 0.67439 | [−0.00210, +0.00071] | 7 |
| Pascal07 holdout | Micro-F1 | 0.22911 | 0.21598 | 0.24430 | [+0.01221, +0.01821] | 20 |

### Rare labels on Corel5k

The [frequency analysis](../results/support_frequency.csv) groups labels by their visible positive counts on each split. Win fraction counts the share of scored negatives ranked strictly below a positive on its row, then averages over eligible positives. RS gives each eligible row equal weight.

| Hidden targets | v6 | Start | v7 | Wins over v6 | Wins over start |
|---|---:|---:|---:|---:|---:|
| 0–5 positives, recall | 0.03494 | 0.03624 | 0.04484 | 20 | 19 |
| 0–5 positives, micro-F1 | 0.06456 | 0.06660 | 0.08078 | 20 | 19 |
| 0–5 positives, win fraction | 0.73728 | 0.74636 | 0.74015 | 19 | 0 |
| 6–20 positives, recall | 0.25536 | 0.25491 | 0.27185 | 20 | 20 |
| 21+ positives, recall | 0.29073 | 0.28151 | 0.31357 | 20 | 20 |

The two steps improve rare recall over the start by 0.86 percentage points [0.66, 1.07]. They still lower rare win fraction on every split. Absolute recall remains low, especially for fully unlabeled rows (v7 0.92%, v6 0.67%). There is no evidence of a universal gain in ranking.

### Pascal07 and the paper targets

On the ten main splits, v7 Gaussian HS is 0.93559. The average number of false negatives falls from 744.7 to 725.4 while false positives increase from 156.2 to 175.7. The gains in recall and F1 leave HS essentially unchanged. Only Pascal07 uses `nonempty=True` in this benchmark. Removing the assumption reduces v7 HS to 0.93506 and micro-F1 from 0.39383 to 0.31186.

The [threshold diagnostic](../results/support_pascal.csv) holds scores fixed and uses hidden truth **after scoring**. It sorts scores, processes ties together and includes the all-negative decision. Even selecting an ideal threshold separately for each split gives mean HS 0.93657. Allowing a separate threshold per label per split gives 0.93928. Both kernels yield these same bounds here. Both are below the [Table 1](https://arxiv.org/pdf/2201.01079) targets of 0.9480 and 0.9450. These are retrospective upper bounds for thresholding the current scores on these masks. No selected threshold or prediction enters training or evaluation. Other scores or evaluation masks could change the conclusion.

## Which claims do the controls support?

The [main](../results/support_sweep.csv) and [confirmation](../results/support_sweep_confirm.csv) sweeps use linear HSIC, 50% missing views and 10%, 20%, 30%, 40% and 50% missing labels on Corel5k. Each row below averages 20 splits and five rates. Wins count v7 over the control across 100 correlated pairs. Rare recall is shown only at 50% because some lower-rate splits have no eligible positives.

| Control | Mean RS | Mean micro-F1 | v7 RS wins | v7 F1 wins | Rare recall at 50% |
|---|---:|---:|---:|---:|---:|
| v7 | 0.95048 | 0.45278 | – | – | 0.04484 |
| Start | 0.94881 | 0.44285 | 100 | 97 | 0.03624 |
| v6 | 0.95067 | 0.44658 | 12 | 84 | 0.03494 |
| Constant bias design | 0.95061 | 0.44995 | 13 | 71 | 0.03438 |
| Constant mapping multiplier | 0.95055 | 0.44952 | 26 | 73 | 0.04505 |
| Uniform weights | 0.94993 | 0.45033 | 86 | 72 | 0.04437 |
| BCE | 0.94879 | 0.46464 | 93 | 2 | 0.04427 |
| Squared | 0.94863 | 0.45665 | 97 | 9 | 0.03970 |
| Uncapped v7 | 0.95059 | 0.45287 | 8 | 20 | 0.04484 |
| Uncapped squared | 0.95132 | 0.46411 | 31 | 5 | 0.06187 |

- **Updates.** `constant_bias` sets $A=1$ while retaining $h$. `constant_head` sets $h=1$ while retaining $A$. The varying bias design accounts for most of the rare recall improvement. The mapping multiplier improves rare win fraction from 0.73728 to 0.73999 and slightly lowers rare recall.
- **Losses.** The squared variant changes both reconstruction and label loss. The RS advantage over squared loss largely disappears when the coefficient limit is removed. BCE and squared variants can outperform v7 on F1. No single loss dominates.
- **Noise and propagation.** In the [Gaussian ablations](../results/support_ablation.csv) on noisy Emotions, full micro-F1 exceeds squared loss (0.59983 vs 0.56167), HS ties and AP is slightly lower. On clean Corel5k disabling soft propagation reduces micro-F1 from 0.37703 to 0.35563. These are ten main splits.
- **Dependence.** Adaptive HSIC lowers the [summed row norms](../results/support_dependence.csv) of the final dependence matrix in all 80 comparisons against disabled HSIC. Hidden AP rises in 16, ties in 51 and falls in 13. Reduced dependence alone gives no consistent prediction benefit.

## Cost and verification

| Dataset | Gaussian v6 / v7 CPU | Separate / shared v7 CPU | Peak allocation reduction |
|---|---:|---:|---:|
| Emotions | 1.00× | 1.26× | 55.3% |
| Yeast | 1.20× | 1.75× | 55.4% |
| Corel5k | 1.06× | 1.93× | – |
| Pascal07 | 1.10× | 2.14× | – |

CPU ratios are medians of paired times for preprocessing through prediction, alternating order with one BLAS thread. They exclude I/O, splitting and metrics. The first column uses all 20 pairs per dataset and a [separate v6 checkout](https://github.com/futuresun912/NAIL/tree/e8635cffbe23f13e3bf599b9f9459e30ba6c2eb2). The [shared fit](../results/support_kernels.csv) comparison uses ten main pairs per dataset with `both_kernels=True`. All 80 score matrices match the independent v7 calls exactly. Timing depends on hardware and concurrent load. The [memory comparison](../results/support_memory.csv) measures median reductions in peak allocations tracked by Python `tracemalloc` from view preparation through scoring, excluding raw inputs. It compares dense and compact v7 on identical masks, with exact predictions in 20/20 cases. Process RSS and dense image kernels can still be large.

All 80 archives passed rescoring and all 160 v7 updates passed the fixed-weight descent check. Replaying seeds 1 and 1101 on four datasets reproduced the saved predictions within tolerance. On seed 1 Python and GNU Octave 9.4 agreed on every decision for both kernels across four datasets, with maximum score discrepancy below $3.6\times10^{-7}$. The MATLAB driver has a different random stream. MATLAB itself has not been run.

## Reproduce

Install [dependencies](../requirements.txt) from the repository root. Prepare the [inputs](../datasets/README.md) once. Omit `--v6` to use the in-tree baseline for a functional comparison. For original v6 archives, optionally add `--reference runs/balanced` to the first fitting command to check the main masks and baseline predictions.

```bash
python -m pip install -r requirements.txt
python experiments/prepare_data.py
git worktree add --detach ../nail-v6 e8635cffbe23f13e3bf599b9f9459e30ba6c2eb2
python experiments/evidence.py --support --v6 ../nail-v6
python experiments/evidence.py --support --replay
python experiments/frequency.py --support
python experiments/pascal_diagnostic.py
python experiments/sweep.py --support
python experiments/sweep.py --support --out runs/support/confirm_sweep --seeds 1101 1102 1103 1104 1105 1106 1107 1108 1109 1110
python experiments/balanced_pairs.py --support
python experiments/transfer_ablation.py --support
python experiments/dependence.py --support
python experiments/kernels.py --support
python experiments/compact_memory.py
python experiments/check_native.py --support --data emotions yeast corel5k pascal07
```

Outputs go to `runs/support`. With the private replay archive already extracted, use `python experiments/prepare_data.py --check` and skip initial fitting. The `--replay` command checks all 80 archives and additionally refits eight. Use `--audit` for rescoring only. The paired analysis needs frequency trials and both sweep directories. The confirmation sweep is published as `results/support_sweep_confirm.csv`.
