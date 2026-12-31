"""Fetch missing NAIL inputs or verify existing files with --check."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

if __package__:
    from .fetch_images import SOURCES
    from .prepare_yeast import prepare as convert_yeast
else:
    from fetch_images import SOURCES
    from prepare_yeast import prepare as convert_yeast

ROOT = Path(__file__).resolve().parents[1] / "datasets"
NAIL = "mtics/NAIL/89241dccf314018d2c90c70dcb50ff692348b36c/datasets/emotions"
EMOTIONS = {
    "emotions_Label.mat": "6585551bda16b9e022cd32edc3468a8d3570e0ed7fd62155aba1659a714ba52b",
    "emotions_Thythmic.mat": "a76f3402a19b4951b806630b1bdee549be3df6b37747d52f4481a5aeda4acc57",
    "emotions_Timbre.mat": "a6f650e833b04d0f7fd915a38de3ffb50729ab2cb755193cac18c02ad28b3bfa",
}
# scipy.io.savemat includes a timestamp. Compare canonical numeric data instead.
YEAST = {
    "yeast_Genetic.mat": (
        79,
        "64c6b5c28261a5a783a0a187d2cb21106e34bdc9d53e6bcd1842e90c10bd1801",
    ),
    "yeast_Phylogenetic.mat": (
        24,
        "4d43120fbadff42608ef0fbd58d2b54ff894f3ead999899773d018e169e7da11",
    ),
    "yeast_Label.mat": (
        14,
        "c87b43be1dc57f15c22cfff6964741888ac23091be13b103822c47e6cb01f04b",
    ),
}
DOWNLOADS = {
    "emotions": {file: (f"{NAIL}/{file}", sha) for file, sha in EMOTIONS.items()}
}
for source, sha in SOURCES:
    name = Path(source).name
    DOWNLOADS[name.split("_")[0]] = {name: (source, sha)}
DATASETS = ("emotions", "yeast", "corel5k", "pascal07")


def verify(dataset, path):
    if not path.is_file():
        raise FileNotFoundError(f"Expected a regular file at {path}")
    if dataset == "yeast":
        width, expected = YEAST[path.name]
        a = loadmat(path, variable_names=[path.stem]).get(path.stem)
        if a is None or a.shape != (2417, width) or not np.isrealobj(a):
            raise ValueError(f"Unexpected Yeast variable or shape in {path}")
        actual = hashlib.sha256(
            np.ascontiguousarray(a, dtype="<f8").tobytes()
        ).hexdigest()
    else:
        _, expected = DOWNLOADS[dataset][path.name]
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}. No replacement attempted.")


def prepare_dataset(dataset, root=ROOT, check=False):
    """Validate existing inputs before fetching or installing any missing ones."""
    folder = Path(root) / dataset
    files = YEAST if dataset == "yeast" else DOWNLOADS[dataset]
    missing = []
    for file in files:
        path = folder / file
        if path.exists() or path.is_symlink() or check:
            verify(dataset, path)
        else:
            missing.append(file)
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            if dataset == "yeast":
                convert_yeast(stage)
            else:
                for file in missing:
                    source, _ = DOWNLOADS[dataset][file]
                    url = f"https://raw.githubusercontent.com/{source}"
                    with (
                        urlopen(url, timeout=120) as response,
                        (stage / file).open("xb") as f,
                    ):
                        copyfileobj(response, f, length=1024 * 1024)
            for file in missing:
                verify(dataset, stage / file)
            # Publish only verified bytes. A concurrent creator wins without data loss.
            for file in missing:
                (folder / file).hardlink_to(stage / file)
    print(f"Verified {dataset} ({len(files)} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Parent of the dataset folders"
    )
    parser.add_argument(
        "--check", "--offline", action="store_true", help="Validate only. No downloads."
    )
    args = parser.parse_args()
    for dataset in args.data:
        prepare_dataset(dataset, args.root, args.check)


if __name__ == "__main__":
    main()
