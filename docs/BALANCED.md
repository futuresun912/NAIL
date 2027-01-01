# NAIL v6 · Rare labels and observed coverage

Use `fit_transfer(xs, weak, ox, transfer_options(balanced=True))` in Python or `struct('mode','balanced')` with `nail_enhanced` in MATLAB. This research extension targets label spaces with more than 32 columns. Corel5k (260 labels) is the only one of the four benchmarks in this regime. The other 60 Gaussian score matrices match [v5](JOINT.md) exactly.

## How the update works

The [v4 start](EVIDENCE.md) blends conditional label evidence with a feature-based additive correction. For rare labels the constant variance offset can dominate the estimated variance, and clipping a negative additive estimate to zero halves the evidence contribution. The following two changes address both effects.

Let $r_i$ be the fraction of labels observed in row $i$ and $q$ the mean of $r_i$ over rows with at least one observation. Completely unlabeled rows have $r_i=0$ and are excluded from the mean. Use the observed half-count prior $p_j=(s_j+0.5)/(m_j+1)$, where $s_j$ is the positive count and $m_j$ the observed count.

1. In the log-evidence estimate $E$, divide the corrected feature signal by $\sqrt{p_j(1-p_j)+0.01q^2}$ in place of the former fixed variance offset of 0.01. All other evidence terms are unchanged.
2. Given the clipped additive estimate $A$, use the following warm probability before final clipping and the existing logit transformation.

$$
W_{ij}=\frac{1}{2}\left[E_{ij}+\max\left(A_{ij},\frac{1}{2}E_{ij}+\max(r_i-0.5,0)p_j\right)\right].
$$

The [v5 direction](JOINT.md) still scales the label intercept by normalized inverse Bernoulli variance and centers the label mapping. Before line search, multiply the whole proposed intercept direction by a common factor if its root mean square would exceed $0.04q$. The accepted step multiplies this direction, so the actual displacement depends on the step size. The same rule applies to every bounded loss variant. Armijo acceptance checks the original objective with fixed weights at each step. The objective can change between steps as weights change.

The coverage rule and constants are heuristics chosen on Corel5k development seeds 801–803. The threshold (strictly above 0.5), two updates, ridge 4, HSIC weight 100, masking and evaluation rules were fixed for both evaluation groups. No per-split model selection is performed.

## Corel5k at 50% missing views and labels

The following [paired results](../results/balanced_pairs.csv) use Gaussian HSIC and 20 splits, seeds 1–10 and 901–910. Each row gives the mean over splits. The last column counts strict v6 wins over v5. Hidden entries belong to partially labeled training rows. Holdout rows have no observed labels and their observed features participate in the fit.

| Task | Metric | v5 | v6 start | v6 | Wins |
|---|---|---:|---:|---:|---:|
| Hidden | Hamming score | 0.98893 | 0.98886 | 0.98888 | 2 |
| Hidden | Average precision | 0.56727 | 0.56680 | 0.56723 | 9 |
| Hidden | Ranking score | 0.92477 | 0.92340 | 0.92563 | 20 |
| Hidden | Micro-F1 | 0.34638 | 0.35318 | 0.35849 | 20 |
| Hidden | Micro-recall | 0.23031 | 0.23888 | 0.24395 | 20 |
| Holdout | Average precision | 0.40415 | 0.40717 | 0.40714 | 20 |
| Holdout | Ranking score | 0.88782 | 0.88800 | 0.88879 | 20 |
| Holdout | Micro-F1 | 0.18369 | 0.19646 | 0.20193 | 20 |

Hidden AP rises on the main splits (0.56877 to 0.56945) and falls on the confirmation splits (0.56577 to 0.56501). The paired 95% interval for the pooled difference is [−0.00043, +0.00036]. The corresponding intervals are [+0.00072, +0.00099] for RS and [+0.01061, +0.01355] for micro-F1. Hidden HS decreases by 0.00005 on average.

### What happens to rare labels?

The [frequency analysis](../results/balanced_frequency.csv) groups columns by their **observed** positive counts for each split. For each eligible positive it measures the fraction of scored negatives on its row with a strictly lower score. This gives each positive one vote. RS gives each eligible row one vote.

| Visible positives | Hidden win fraction v5 → v6 | Hidden recall v5 → v6 | Holdout recall v5 → v6 |
|---|---:|---:|---:|
| 0–5 | 0.73435 → 0.73718 | 0.02029 → 0.03734 | 0.00167 → 0.00723 |
| 6–20 | 0.91845 → 0.91916 | 0.23555 → 0.25898 | 0.08522 → 0.11082 |
| 21+ | 0.97448 → 0.97487 | 0.28028 → 0.28696 | 0.15343 → 0.16042 |

For the rarest group, hidden micro-F1 rises from 0.03892 to 0.06849. Win fraction, recall and F1 improve over v5 on all 20 splits. The starting scores alone achieve 0.74700 win fraction and 0.03912 recall. **The initialization drives the rare-label improvement.** Optimization still loses some of that signal, even though overall hidden RS and micro-F1 improve over the start in every split. Absolute rare-label recall remains low.

## Which comparisons support the method?

[Main](../results/balanced_sweep.csv) and [confirmation](../results/balanced_sweep_confirm.csv) sweeps use linear HSIC and nested masks. The table pools both groups and reports hidden RS. The final two columns share the v6 initializer and remove the limit on the intercept direction.

| Missing labels | v5 | v6 start | v6 | Squared | Uncapped v6 | Uncapped squared |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 0.96901 | 0.97130 | 0.97286 | 0.97214 | 0.97296 | 0.97538 |
| 20% | 0.95765 | 0.95859 | 0.96020 | 0.95944 | 0.96030 | 0.96121 |
| 30% | 0.95030 | 0.95070 | 0.95260 | 0.95167 | 0.95272 | 0.95371 |
| 40% | 0.93986 | 0.93942 | 0.94144 | 0.94047 | 0.94154 | 0.94229 |
| 50% | 0.92477 | 0.92340 | 0.92563 | 0.92451 | 0.92569 | 0.92587 |

- **Optimization.** The two v6 steps beat v5 and the v6 start in 100/100 split–rate pairs on RS. Over v5, the mean across the five rates improves by 0.00223 [0.00195, 0.00250]. The uncapped v6 variant has slightly higher average RS at each rate. These data do not establish a ranking benefit for the limit itself.
- **Losses.** The squared variant uses squared reconstruction and squared label error with the corresponding reconstruction scaling. With a common intercept limit, v6 beats it on RS in 98/100 pairs and trails on average F1 (0.44433 vs 0.44721). Against uncapped squared loss v6 wins only 15/100 on RS. The original v5 squared control also wins on mean RS at 10–40%. Relative performance depends on the optimizer.
- **Weights and propagation.** Full v6 beats uniform weighting in 91/100 RS comparisons. The uniform control refits the fused kernel and uses constant weights. In the [Gaussian ablations](../results/balanced_ablation.csv) on the ten main splits, disabling soft propagation lowers Corel5k hidden AP from 0.56945 to 0.56470 and F1 from 0.35895 to 0.32901.
- **Noise and imbalance.** On [noisy Emotions](METHOD.md), full F1 exceeds squared loss (0.59983 vs 0.56167), HS ties, and AP is slightly lower. This small-label result is unchanged from v5. Full F1 exceeds BCE on three clean datasets. On Corel5k BCE wins F1 (0.36815 vs 0.35895) and loses RS (0.92501 vs 0.92605).
- **Dependence.** Recomputing the same [HSIC diagnostic](../results/balanced_dependence.csv) on the final mapping matrices yields lower summed row norms in 80/80 comparisons against disabled HSIC. Hidden AP improves in 15, ties in 54 and falls in 11. The reduced dependence does not consistently improve prediction.

## Evaluation and cost

The [protocol](METHOD.md) uses 70% training rows, separate masking of positives and negatives within each column, and 2,000 sampled rows for each image dataset. Only Pascal07 uses the nonempty-label assumption by default in the benchmark. The [split summaries](../results/balanced_summary.csv) include the unrestricted alternative. For the paper comparison, use only hidden labels on the main ten splits. The original split IDs, masks and tuned configurations were unavailable. The [Table 1](https://arxiv.org/pdf/2201.01079) comparison is numerical and uses an extended estimator.

The paired intervals describe variation across random splits of the same data. They use 10,000 percentile bootstrap draws within the two seed groups. For `missing_pct=mean`, first average the five rates within each seed, then resample seeds. The 100 pairs share masks and samples. These descriptive intervals have no multiple-comparison adjustment and do not quantify uncertainty across datasets.

Python validates labels directly in the input matrix. For large label sets it drops entirely unobserved rows before computing binary co-occurrence counts in single precision for up to 2²⁴ rows. Those integer counts are exactly representable. Smoothing and subsequent arithmetic use double precision. The dense ridge solve still requires quadratic storage and can take cubic time.

| Dataset | Gaussian v5 / v6 CPU, 20 pairs | Separate / shared v6 CPU, 10 pairs |
|---|---:|---:|
| Emotions | 1.00× | 1.62× |
| Yeast | 1.10× | 1.90× |
| Corel5k | 1.10× | 1.76× |
| Pascal07 | 1.10× | 1.69× |

The [two-kernel benchmark](../results/balanced_kernels.csv) uses `both_kernels=True` to share preprocessing and the ridge solve between two v6 fits. All 80 score matrices match the separate calls exactly. Ratios are medians of paired CPU times for preprocessing through scoring, with one BLAS thread, alternating order and no I/O, splitting or scoring of metrics. Local machine load affects timing.

## Reproduce

From the repository root, install [dependencies](../requirements.txt), [prepare inputs](../datasets/README.md) and run the following commands. Omitting `--v5` uses the in-tree v5 option for a functional comparison. The separate checkout is required to measure release-to-release performance.

```bash
git worktree add --detach ../nail-v5 1807e67af96cb0bfcc405935031cf24ea7d79155
python experiments/evidence.py --balanced --v5 ../nail-v5
python experiments/evidence.py --balanced --replay
python experiments/frequency.py --balanced
python experiments/kernels.py --balanced
python experiments/sweep.py --balanced
python experiments/sweep.py --balanced --out runs/balanced/confirm_sweep --seeds 901 902 903 904 905 906 907 908 909 910
python experiments/balanced_pairs.py
python experiments/transfer_ablation.py --balanced
python experiments/dependence.py --balanced
python experiments/check_native.py --balanced --data emotions yeast corel5k pascal07
```

The output directory is `runs/balanced`. During fitting, optionally add `--reference runs/joint` to verify the main splits and v5 scores against existing archives. For existing v6 archives, `--audit` checks and rescores all splits. The `--replay` option also refits seeds 1 and 901 on each dataset. Run the paired analysis after generating the frequency trials and both sweeps. Deltas use full v6 minus the named control. Wins are strict. Sample standard deviations use the sample denominator.

The cross-language check supplies the same inputs and masks on seed 1. Python and GNU Octave 9.4 matched all threshold decisions for four datasets and two kernels, with maximum absolute score error 3 × 10⁻⁷. The MATLAB driver has its own random stream. MATLAB itself has not been run.
