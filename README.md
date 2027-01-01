# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [v7 method and experiments](docs/SUPPORT.md) · [v6](docs/BALANCED.md) · [v5](docs/JOINT.md) · [v4](docs/EVIDENCE.md) · [v3](docs/TRANSFER.md) · [Data](datasets/README.md) · [v2 experiments](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete views. **NAIL v7** adapts label updates to the number of observed positives in large label spaces. It also uses positive and negative conditional evidence for 17–32 labels. The [v7 study](docs/SUPPORT.md) evaluates these extensions, including where they hurt ranking. The [reference solver](docs/METHOD.md) implements the original constraints.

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
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,2,'support');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','support'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined; test_transfer; test_evidence; test_joint; test_balanced; test_support`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_transfer, transfer_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
options = transfer_options(seed=1, support=True)
model = fit_transfer(t.raw, t.weak, t.ox, options)
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `transfer_options(support=True, kernel="linear")` for linear HSIC. For both kernels, `models = fit_transfer(t.raw, t.weak, t.ox, options, both_kernels=True)` shares the feature preparation and warm scores. Access the two fitted models with `models["gaussian"]` and `models["linear"]`.

For custom data, `nonempty` defaults to false. The Pascal07 benchmark enables it to express the assumption that every image has a positive label and also reports the unrestricted alternative. For v6 use `transfer_options(balanced=True)` or MATLAB mode `balanced`. To reproduce v5, use `transfer_options(joint=True)` or MATLAB mode `joint`. For v4, pass `evidence=True` to `fit_transfer` with default options or use MATLAB mode `evidence`. Unflagged Python calls to `fit_transfer` retain v3, corresponding to MATLAB mode `transfer`. For v2, use `fit_refined` or MATLAB mode `refined`. For v1 use `fit` or `enhanced`. All of these estimators are transductive.

## Matched evaluation

With 50% missing views and labels, v7 improves hidden-label micro-F1 over [v6](docs/BALANCED.md) on all **20 paired splits** of both Corel5k (0.36023 → 0.37742) and Pascal07 (0.37455 → 0.38968). On Corel5k, recall for labels with 0–5 visible positives rises from 3.49% to 4.48%, above the shared initialization at 3.62%. Overall ranking score (RS) declines slightly from 0.92627 to 0.92598. The sparse-label recall gain comes with a loss in ranking relative to the start.

The table uses the **ten main splits** (seeds 1–10) and scores hidden training labels only. Micro-F1 uses Gaussian HSIC. The [paired analysis](results/support_pairs.csv) also includes ten additional splits (1101–1110) and separate results for rows without any observed labels.

| Dataset | Gaussian HS | Gaussian AP | Linear HS | Linear AP | v6 micro-F1 | v7 micro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Emotions | 0.79316 | 0.85867 | 0.79251 | 0.85864 | 0.66966 | 0.66966 |
| Yeast | 0.86972 | 0.91381 | 0.86974 | 0.91380 | 0.77534 | 0.77534 |
| Corel5k | 0.98890 | 0.56976 | 0.98890 | 0.56979 | 0.35895 | 0.37703 |
| Pascal07 | 0.93559 | 0.67652 | 0.93559 | 0.67654 | 0.37770 | 0.39383 |

Fourteen of the sixteen HS and AP means exceed the [Table 1](https://arxiv.org/pdf/2201.01079) values. Pascal07 HS is below the reported 0.9480 and 0.9450. Even a retrospective [threshold diagnostic](results/support_pascal.csv) using hidden truth separately for each label and split reaches only 0.93928 on these scores. The reported predictions always use the fixed 0.5 threshold. These numerical comparisons use an extended method. Original split IDs, masks and tuned configurations were unavailable.

The compact two-view solver reduces median peak allocations tracked by Python by 55.3% on Emotions and 55.4% on Yeast with identical predictions. Sharing both kernels gives median CPU speedups of 1.26–2.14× over two separate v7 fits. All 80 score matrices match exactly. See the [method and reproduction instructions](docs/SUPPORT.md) for single-kernel timings, controls and limitations.

[Results](results/support_summary.csv) · [Paired intervals](results/support_pairs.csv) · [Dual-kernel timings](results/support_kernels.csv) · [Memory](results/support_memory.csv) · [Ablations](results/support_ablation.csv) · [Corel5k sweep](results/support_sweep.csv) · [Confirmation](results/support_sweep_confirm.csv) · [Label frequency](results/support_frequency.csv) · [HSIC diagnostic](results/support_dependence.csv) · [Pascal07 diagnostic](results/support_pascal.csv)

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
