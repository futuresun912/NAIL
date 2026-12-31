"""Download the six-view matrices only. Run python fetch_images.py [data_dir]."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

SOURCES = (
    (
        "justsmart/RANK/5635dceb8bb66d19b017a438489a4d5b29eb9a2f/data/corel5k/corel5k_six_view.mat",
        "21db00c49606193a6ab5c37896761fa8630aa7e2d58a7d55eb4bcde009851eb9",
    ),
    (
        "HorizonAILab/ADRL/1ef8c2299b2f8868c8ecd651a05831c6386c1214/data/pascal07_six_view.mat",
        "0ec0acf6ccc378baee52f30aa5cd9ffe1d187932003f2b3da3f2f0f6781c1826",
    ),
)


def get_images(dest):
    """Verify any existing files and never replace unrelated data."""
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for source, sha in SOURCES:
        target = dest / Path(source).name.split("_")[0] / Path(source).name
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                raise ValueError(f"Existing file does not match SHA-256: {target}")
        else:
            with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                part = Path(tmp.name)
            try:
                digest = hashlib.sha256()
                with (
                    urlopen(
                        "https://raw.githubusercontent.com/" + source, timeout=90
                    ) as r,
                    part.open("wb") as f,
                ):
                    while block := r.read(1024 * 1024):
                        digest.update(block)
                        f.write(block)
                if digest.hexdigest() != sha:
                    raise ValueError(f"Download does not match SHA-256: {target}")
                target.hardlink_to(part)
            finally:
                part.unlink(missing_ok=True)
        print("Verified", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", default="datasets")
    get_images(parser.parse_args().data_dir)
