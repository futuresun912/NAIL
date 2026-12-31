# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [v3 method and experiments](docs/TRANSFER.md) · [Data](datasets/README.md) · [v2 experiments](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete views. **NAIL v3** uses two conditional label estimates around one shared kernel solve, then runs two projected updates with masked L₂,₁ reconstruction, focal loss and adaptive HSIC. The supervised start, affine head and residual offset are research extensions. See [v3 method and reproduction](docs/TRANSFER.md), [v1 and v2 details](docs/METHOD.md) and the original constraints in `paper` mode.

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
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,2,'transfer');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','transfer'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined; test_transfer`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_transfer, transfer_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
model = fit_transfer(t.raw, t.weak, t.ox, transfer_options(seed=1))
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `transfer_options(kernel="linear")` to change only the HSIC kernel. For custom data, `nonempty` defaults to false. The Pascal07 benchmark enables it to express the assumption that every image has a positive label and also reports the unrestricted alternative. For v2, use `fit_refined` or MATLAB mode `refined`. For v1 use `fit` or `enhanced`. These are transductive estimators.

## Matched evaluation

Mean HS and AP on missing training labels over seeds 1–10, with 50% missing views and labels. The last column shows median paired CPU speedup on seeds 301–310 against [the v2 release](https://github.com/futuresun912/NAIL/tree/937c2a0994c4073a166503bd596d305e7b644daa), including preprocessing, fitting and scoring.

| Dataset | v2 HS | v3 HS | v2 AP | v3 AP | CPU speedup |
|---|---:|---:|---:|---:|---:|
| Emotions | 0.7905 | 0.7945 | 0.8552 | 0.8600 | 1.94× |
| Yeast | 0.8650 | 0.8697 | 0.9052 | 0.9130 | 1.32× |
| Corel5k | 0.9880 | 0.9885 | 0.5495 | 0.5606 | 1.30× |
| Pascal07 | 0.9334 | 0.9341 | 0.6571 | 0.6642 | 1.53× |

[Paired results](results/transfer_summary.csv) · [Release timings](results/transfer_timing.csv) · [Ablations](results/transfer_ablation.csv)

On the second set of splits, all four mean HS values improved. Emotions AP slipped by 0.00028. On completely unlabeled Corel5k rows, AP rose from 0.3525 to 0.3925 in the main runs and from 0.3484 to 0.3888 on the new splits. With the same optimized kernels and two steps each, the additional label pass generally costs time. The release speedups combine fewer iterations with faster implementation.

Fourteen of sixteen v3 means across two HSIC kernels exceed the numeric targets in Table 1. Pascal07 HS remains below both targets. The original split IDs, masks and tuned configurations were unavailable. These comparisons cannot establish exact reproduction or an advantage over the other published methods. The first label pass improves mean AP in all four main ablations. The contribution of HSIC alone is small.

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
