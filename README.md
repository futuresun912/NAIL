# NAIL · PRICAI 2023

[Incomplete Multi-View Weak-Label Learning with Noisy Features and Imbalanced Labels](https://doi.org/10.1007/978-981-99-7022-3_12)<br>
Zhiwei Li, Zijian Yang, Lu Sun, Mineichi Kudo and Keigo Kimura

[Paper](https://arxiv.org/pdf/2201.01079) · [Original code](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c) · [Supplement](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/NAIL_supp.pdf) · [v5 method and experiments](docs/JOINT.md) · [v4](docs/EVIDENCE.md) · [v3](docs/TRANSFER.md) · [Data](datasets/README.md) · [v2 experiments](experiments/README.md)

MATLAB and Python implementations for completing missing labels from incomplete views. **NAIL v5** adjusts the label intercept and mapping steps for problems with more than 32 labels. It keeps the v4 warm scores, masked L₂,₁ reconstruction, focal loss and adaptive HSIC. See the [joint optimization study](docs/JOINT.md) for controlled comparisons with the starting scores and the [reference solver](docs/METHOD.md) for the original constraints.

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
[r,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,2,'joint');
disp(mean(d.hidden(:,1:4),1))   % HS, RS, AP, AUC on missing labels
disp(mean(d.holdout(:,1:4),1))  % Same metrics on completely unlabeled rows
```

For your own data use `[P,M] = nail_enhanced(X,Y,Ox,Oy,struct('mode','joint'))`. X is a cell array of sample-by-feature matrices, Y is sample-by-label, and true denotes observed in both masks. For backward compatibility the ten-argument driver uses v1. To test the solvers run `test_nail; test_enhanced; test_refined_start; test_refined; test_transfer; test_evidence; test_joint`. These tests ran in GNU Octave 9.4.0. MATLAB itself has not been tested.

### Python

```python
from nail import fit_transfer, transfer_options
from nail.data import load, split
from nail.metrics import metrics

t = split(load("emotions"), seed=1)
options = transfer_options(seed=1, joint=True)
model = fit_transfer(t.raw, t.weak, t.ox, options)
print(metrics(t.y, model.scores(), t.hidden))
```

Pass a list of aligned feature arrays, a matrix of observed 0/1 or −1/+1 labels with **NaN for missing labels**, and a binary sample-by-view mask. Use `transfer_options(joint=True, kernel="linear")` for linear HSIC. For both kernels, `models = fit_transfer(t.raw, t.weak, t.ox, options, both_kernels=True)` shares the feature preparation and warm scores. Access the two fitted models with `models["gaussian"]` and `models["linear"]`.

For custom data, `nonempty` defaults to false. The Pascal07 benchmark enables it to express the assumption that every image has a positive label and also reports the unrestricted alternative. For v4, omit `joint=True` and pass `evidence=True` to `fit_transfer` or use MATLAB mode `evidence`. Existing Python calls without either flag retain v3, corresponding to MATLAB mode `transfer`. For v2, use `fit_refined` or MATLAB mode `refined`. For v1 use `fit` or `enhanced`. These are transductive estimators.

## Matched evaluation

On Corel5k, the two v5 updates improve hidden-label ranking score (RS) over both the same initialization and [v4](https://github.com/futuresun912/NAIL/tree/c5d4f38312cff0e8663a3cb59d158dab469867fb) in all 100 linear-HSIC comparisons. These cover 20 splits at five nested label missingness rates (10–50%). The squared-loss control has higher mean RS at every rate. The [study](docs/JOINT.md) explains the tradeoff.

The following means use Gaussian HSIC, seeds 1–10, 50% missing views and 50% missing labels. Only hidden training entries are evaluated here. The smaller label spaces use the v4 update.

| Dataset | v5 HS | v5 AP | v4 RS | v5 RS | v4 micro-F1 | v5 micro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Emotions | 0.7932 | 0.8587 | 0.8329 | 0.8329 | 0.6697 | 0.6697 |
| Yeast | 0.8697 | 0.9138 | 0.9293 | 0.9293 | 0.7753 | 0.7753 |
| Corel5k | 0.9889 | 0.5688 | 0.9220 | 0.9252 | 0.3288 | 0.3463 |
| Pascal07 | 0.9356 | 0.6766 | 0.8386 | 0.8386 | 0.3777 | 0.3777 |

Corel5k AP changes from 0.56891 to 0.56877 here and from 0.56637 to 0.56675 on seeds 701–710. The rarest labels remain difficult. Fourteen of the sixteen HS and AP means across the two kernels exceed the published Table 1 values. Pascal07 HS falls short for both kernels. These are numerical comparisons with an extended estimator. The original split IDs, masks and tuned configurations were unavailable.

For both kernels together, sharing preprocessing and the warm scores gave a median paired CPU speedup of 1.54–2.34× across datasets over separate v5 fits. All 80 score matrices matched exactly. With a single Gaussian fit, median paired CPU ratios versus v4 ranged from 0.99× to 1.06×. Timings depend on hardware and load.

[Paired results](results/joint_summary.csv) · [Dual-kernel timings](results/joint_kernels.csv) · [Ablations](results/joint_ablation.csv) · [Corel5k sweep](results/joint_sweep.csv) · [Confirmation](results/joint_sweep_confirm.csv) · [Label frequency](results/joint_frequency.csv) · [HSIC diagnostic](results/joint_dependence.csv)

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
