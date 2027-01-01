# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [v6 method and experiments](docs/BALANCED.md) · [v5](docs/JOINT.md) · [v4](docs/EVIDENCE.md) · [v3](docs/TRANSFER.md) · [Data](datasets/README.md) · [v2 experiments](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete views. **NAIL v6** uses the fraction of visible labels to adjust the initial scores and the intercept update when there are more than 32 labels. It retains the masked L₂,₁ reconstruction, focal loss and adaptive HSIC. The [v6 study](docs/BALANCED.md) isolates the effects of initialization, optimization and loss choice. The [reference solver](docs/METHOD.md) implements the original constraints.

## Quick start

Prepare Emotions from the repository root. Data files are downloaded from pinned sources and verified locally. Python 3.10 or later is required for the preparation and evaluation scripts.

```bash
python -m pip install -r requirements.txt
python experiments/prepare_data.py --data emotions
python -m unittest discover -s tests -v
```

### MATLAB or GNU Octave

```matlab
addpath('matlab')
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,2,'balanced');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','balanced'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined; test_transfer; test_evidence; test_joint; test_balanced`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_transfer, transfer_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
options = transfer_options(seed=1, balanced=True)
model = fit_transfer(t.raw, t.weak, t.ox, options)
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `transfer_options(balanced=True, kernel="linear")` for linear HSIC. For both kernels, `models = fit_transfer(t.raw, t.weak, t.ox, options, both_kernels=True)` shares the feature preparation and warm scores. Access the two fitted models with `models["gaussian"]` and `models["linear"]`.

For custom data, `nonempty` defaults to false. The Pascal07 benchmark enables it to express the assumption that every image has a positive label and also reports the unrestricted alternative. To reproduce v5, use `transfer_options(joint=True)` or MATLAB mode `joint`. For v4, pass `evidence=True` to `fit_transfer` with default options or use MATLAB mode `evidence`. Unflagged Python calls to `fit_transfer` retain v3, corresponding to MATLAB mode `transfer`. For v2, use `fit_refined` or MATLAB mode `refined`. For v1 use `fit` or `enhanced`. All of these estimators are transductive.

## Matched evaluation

On Corel5k with 50% missing views and labels, v6 improved **hidden-label micro-F1 from 0.34638 to 0.35849** over [v5](https://github.com/futuresun912/NAIL/tree/1807e67af96cb0bfcc405935031cf24ea7d79155) across 20 paired splits. For labels with at most five visible positives, recall rose from 2.03% to 3.73%. The v6 starting scores already reached 3.91% in that group. The two updates help overall ranking and F1, while losing some of the initial rare-label recall. Mean hidden AP changed from 0.56727 to 0.56723.

The following Gaussian HSIC results use the **ten main splits** (seeds 1–10) and score only hidden training labels. Corel5k is the only dataset with more than 32 labels.

| Dataset | v6 HS | v6 AP | v5 RS | v6 RS | v5 micro-F1 | v6 micro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Emotions | 0.7932 | 0.8587 | 0.8329 | 0.8329 | 0.6697 | 0.6697 |
| Yeast | 0.8697 | 0.9138 | 0.9293 | 0.9293 | 0.7753 | 0.7753 |
| Corel5k | 0.9889 | 0.5694 | 0.9252 | 0.9261 | 0.3463 | 0.3589 |
| Pascal07 | 0.9356 | 0.6766 | 0.8386 | 0.8386 | 0.3777 | 0.3777 |

Fourteen of the sixteen HS and AP means across both kernels exceed the [Table 1](https://arxiv.org/pdf/2201.01079) values. Pascal07 HS is 0.9356 for each kernel, below the reported 0.9480 and 0.9450. These are numerical comparisons for an extended method. The original split IDs, masks and tuned configurations were unavailable.

In the linear HSIC sweep on Corel5k, v6 ranks above v5 in all 100 split–rate pairs. The squared-loss comparison depends on the optimizer. With the same intercept limit, v6 wins 98/100 on ranking score (RS). Against the uncapped squared variant it wins 15/100. See the [full analysis](docs/BALANCED.md) for the other metrics, controls and limitations.

Sharing preparation for both kernels gave 1.62–1.90× median paired CPU speedups over separate v6 fits across the four datasets. All 80 score matrices matched exactly. The single Gaussian comparison against v5 gave 1.10× on Corel5k. Timings vary with hardware and load.

[Results](results/balanced_summary.csv) · [Paired intervals](results/balanced_pairs.csv) · [Dual-kernel timings](results/balanced_kernels.csv) · [Ablations](results/balanced_ablation.csv) · [Corel5k sweep](results/balanced_sweep.csv) · [Confirmation](results/balanced_sweep_confirm.csv) · [Label frequency](results/balanced_frequency.csv) · [HSIC diagnostic](results/balanced_dependence.csv)

## Citation and use

The authors state an academic-use restriction in the [original repository](https://github.com/mtics/NAIL#contact). Please contact Zhiwei Li about other uses. Dataset providers retain their own terms. Cite the source paper and disclose any extensions and evaluation masks used.

```bibtex
@inproceedings{li2023nail,
  author = {Zhiwei Li and Zijian Yang and Lu Sun and Mineichi Kudo and Keigo Kimura},
  title = {Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels},
  booktitle = {PRICAI 2023: Trends in Artificial Intelligence},
  series = {Lecture Notes in Computer Science},
  volume = {14326},
  pages = {124--130},
  year = {2023},
  doi = {10.1007/978-981-99-7022-3_12}
}
```
