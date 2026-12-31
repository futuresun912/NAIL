# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [Method](docs/METHOD.md) · [Data](datasets/README.md) · [Reproduction](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete feature views. The **refined estimator (v2)** extends NAIL with a supervised kernel initialization, conditional label estimates, an affine label head and a fixed logit offset. It keeps masked L₂,₁ reconstruction, focal loss and adaptive HSIC. The original factor constraints are available in `paper` mode. Use the [method notes](docs/METHOD.md) when reporting which estimator you ran.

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
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,6,'refined');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','refined'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_refined, refined_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
model = fit_refined(t.raw, t.weak, t.ox, refined_options(seed=1))
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `refined_options(kernel="linear")` to change only the HSIC kernel. An explicit `Options` object overrides the entire recipe. The v1 estimator is `fit`. All estimators are transductive.

## Matched evaluation

The first four columns of scores are ten-split means for missing training labels at 50% missing views and labels. A second set of ten splits confirmed higher mean HS and AP on all four datasets. The CPU column uses the second set, comparing v1 and v2 with six steps each, including preprocessing, fitting and scoring. Each speedup is a median of paired ratios on a shared CPU with one BLAS thread.

| Dataset | v1 HS | v2 HS | v1 AP | v2 AP | CPU speedup |
|---|---:|---:|---:|---:|---:|
| Emotions | 0.7737 | 0.7905 | 0.8470 | 0.8552 | 1.15× |
| Yeast | 0.8406 | 0.8650 | 0.8767 | 0.9052 | 3.15× |
| Corel5k | 0.9875 | 0.9880 | 0.5100 | 0.5495 | 1.67× |
| Pascal07 | 0.9329 | 0.9334 | 0.6412 | 0.6571 | 2.23× |

For both HSIC kernels, 14 of 16 means exceed their [Table 1 reference values](results/comparison.csv). Pascal07 HS is below the Gaussian and linear targets. The original split IDs and tuned settings were unavailable. Differences in estimator, masking and scoring prevent an exact replication claim. The other papers' baselines were not rerun.

The [Corel5k sweep](results/sweep_summary.csv) favors the full linear estimator over squared losses and uniform weights in mean RS at all five rates. Dropping HSIC barely changes RS. The supervised start explains much of the gain. On completely unlabeled Corel5k rows, mean AP falls from 0.3574 to 0.3525. See [per-variant results](results/summary.csv), [paired deltas](results/paired.csv) and [timings](results/speed.csv).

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
