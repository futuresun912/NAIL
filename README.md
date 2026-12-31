# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [v4 method and experiments](docs/EVIDENCE.md) · [v3](docs/TRANSFER.md) · [Data](datasets/README.md) · [v2 experiments](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete views. **NAIL v4** uses observed positive and negative labels to refine the feature-based start, then runs two projected updates with masked L₂,₁ reconstruction, focal loss and adaptive HSIC. The supervised initialization, affine head and residual offset are research extensions. See the [method notes](docs/EVIDENCE.md) and the original constraints in [paper mode](docs/METHOD.md).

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
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,2,'evidence');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','evidence'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined; test_transfer; test_evidence`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_transfer, transfer_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
model = fit_transfer(t.raw, t.weak, t.ox, transfer_options(seed=1), evidence=True)
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `transfer_options(kernel="linear")` to change only the HSIC kernel. For custom data, `nonempty` defaults to false. The Pascal07 benchmark enables it to express the assumption that every image has a positive label and also reports the unrestricted alternative. For v3 omit `evidence=True` or use MATLAB mode `transfer`. For v2, use `fit_refined` or MATLAB mode `refined`. For v1 use `fit` or `enhanced`. These are transductive estimators.

## Matched evaluation

HS and AP on hidden training labels averaged over seeds 1–10 with 50% missing views and labels. The CPU column gives the median paired speedup over [v3](https://github.com/futuresun912/NAIL/tree/037fb9380ca0a9d96f8df8c51c44e37467b5b556) on all 20 splits per dataset, including preprocessing, fitting and scoring. Both versions use two joint updates.

| Dataset | v3 HS | v4 HS | v3 AP | v4 AP | CPU speedup |
|---|---:|---:|---:|---:|---:|
| Emotions | 0.7945 | 0.7932 | 0.8600 | 0.8587 | 1.09× |
| Yeast | 0.8697 | 0.8697 | 0.9130 | 0.9138 | 1.17× |
| Corel5k | 0.9885 | 0.9889 | 0.5606 | 0.5689 | 1.08× |
| Pascal07 | 0.9341 | 0.9356 | 0.6642 | 0.6766 | 1.11× |

[Paired results](results/evidence_summary.csv) · [Ablations](results/evidence_ablation.csv) · [Corel5k sweep](results/evidence_sweep.csv) · [HSIC diagnostic](results/evidence_dependence.csv)

Corel5k and Pascal07 improve hidden AP on all 20 splits each, including ten new splits (501–510). On completely unlabeled Corel5k rows, main AP rises from 0.3925 to 0.4026 and micro-F1 from 0.0851 to 0.1666. Emotions loses HS and AP on the main splits. The v3 estimator remains available and is the default for existing Python callers.

Fourteen of sixteen v4 means across two HSIC kernels exceed the Table 1 numeric targets. Pascal07 HS is below both. The original split IDs, masks and tuned configurations were unavailable. These comparisons cannot establish exact reproduction or an advantage over the other published methods. The HSIC penalty reduces measured dependence in all 80 paired diagnostics, with little effect on predictive performance.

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
