"""Recover NAIL's two Yeast views from a pinned Mulan ARFF.

Dataset statistics https://mulan.sourceforge.net/datasets-mlc.html
View boundaries https://github.com/mtics/NAIL/blob/89241dccf314018d2c90c70dcb50ff692348b36c/tools/data_read.m
Preserve row order and split Att1..103 into the original 79/24 views.
"""

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import savemat

URL = (
    "https://raw.githubusercontent.com/tsoumakas/mulan/"
    "43f6389095ad71984264db4387a8074b22bc7d4a/data/multi-label/yeast/yeast.arff"
)
SHA256 = "55c07a3b6ff885ae338fb6987a1d57f55572b29809922c2822c4885c61230dd7"


def prepare(out, source=None):
    if source is None:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    else:
        data = Path(source).read_bytes()
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Yeast.arff. Use the pinned file at " + URL)
    matrix = np.loadtxt(io.BytesIO(data), delimiter=",", comments=("@", "%"))
    labels = matrix[:, 103:]
    if (
        matrix.shape != (2417, 117)
        or not np.isfinite(matrix).all()
        or not np.isin(labels, (0, 1)).all()
        or labels.sum() != 10241
        or len(np.unique(labels, axis=0)) != 198
    ):
        raise ValueError("Failed Yeast benchmark checks")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for field, values in (
        ("Genetic", matrix[:, :79]),
        ("Phylogenetic", matrix[:, 79:103]),
        ("Label", labels),
    ):
        variable = "yeast_" + field
        savemat(str(out / (variable + ".mat")), {variable: values}, do_compression=True)
    print(f"Prepared Yeast at {out} (2417 rows, 79 + 24 features, 14 labels).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/yeast"))
    parser.add_argument("--arff", type=Path, help="Pinned local file for offline use")
    args = parser.parse_args()
    prepare(args.out, args.arff)
