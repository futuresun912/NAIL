# Benchmark inputs

Run these commands from the project root after installing the Python requirements. MATLAB and Python share the resulting MAT files. No data matrices are tracked in Git.

```bash
python experiments/prepare_data.py --data emotions
python experiments/prepare_data.py --data yeast corel5k pascal07
python experiments/prepare_data.py --check
```

Omit `--data` to select all four datasets. To validate an offline copy, use `--check` with the desired names and optionally `--root /path/to/datasets`. A missing file or mismatched checksum causes an error. The preparation script never replaces an existing file. It downloads missing inputs into a temporary directory and installs verified files with hard links on the same filesystem. Use a local filesystem supporting hard links.

## Sources

| Dataset | Rows | View widths | Labels | Pinned source |
|---|---:|---|---:|---|
| Emotions | 593 | 64, 8 | 6 | [NAIL release](https://github.com/mtics/NAIL/tree/89241dccf314018d2c90c70dcb50ff692348b36c/datasets/emotions) |
| Yeast | 2,417 | 79, 24 | 14 | [Mulan ARFF](https://github.com/tsoumakas/mulan/blob/43f6389095ad71984264db4387a8074b22bc7d4a/data/multi-label/yeast/yeast.arff) |
| Corel5k | 4,999 | 100, 1000, 512, 4096, 4096, 4096 | 260 | [RANK](https://github.com/justsmart/RANK/blob/5635dceb8bb66d19b017a438489a4d5b29eb9a2f/data/corel5k/corel5k_six_view.mat) |
| Pascal07 | 9,963 | 100, 1000, 512, 4096, 4096, 4096 | 20 | [ADRL](https://github.com/HorizonAILab/ADRL/blob/1ef8c2299b2f8868c8ecd651a05831c6386c1214/data/pascal07_six_view.mat) |

Emotions uses the complete matrices `emotions_Timbre.mat`, `emotions_Thythmic.mat` and `emotions_Label.mat`. The filename “Thythmic” follows the release. The Yeast conversion preserves row order and uses the [authors' 79/24 split](https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/tools/data_read.m). The script checks the source ARFF hash, named output variables, dimensions and numeric SHA-256 digests over row-major little-endian float64 values. This avoids changes to the MAT file header timestamp. Emotions and image files use SHA-256 over the complete downloaded file.

The six image views are DenseHue, DenseSift, Gist, Hsv, Rgb and Lab. The inputs contain descriptors and labels. No raw images or evaluation splits from the mirrors are used. Each experiment draws 2,000 images per dataset per seed. The paper's original sampled IDs are unavailable.

## Attribution

Emotions comes from Z. Li et al., [NAIL](https://doi.org/10.1007/978-981-99-7022-3_12), PRICAI 2023. Yeast is supplied via the [Mulan collection](https://mulan.sourceforge.net/datasets-mlc.html). The Corel5k mirror accompanies C. Liu et al., [Reliable Representation Learning for Incomplete Multi-View Missing Multi-Label Classification](https://arxiv.org/abs/2303.17117), IEEE TPAMI, 2025. The Pascal07 mirror accompanies Q. Li et al., [Adaptive Disentangled Representation Learning for Incomplete Multi-View Multi-Label Classification](https://arxiv.org/abs/2601.05785). Cite the original benchmarks and relevant providers in your work. Check their terms before reuse or redistribution.
