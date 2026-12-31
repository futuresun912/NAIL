"""Compare complete Python and GNU Octave v2 fits on identical masked rows."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nail
from nail import Options, fit_refined
from nail.data import load, split

# Octave receives no hidden labels or masked features.
NATIVE = """
addpath(getenv('NAIL_NATIVE_DIR'));
load('masked.mat');
for kernel = {'gaussian','linear'}
    cfg=struct('mode','refined','kernel',kernel{1},'seed',1);
    [P,M]=nail_enhanced(X,Y,Ox,Oy,cfg);
    initial=M.initial; alpha=M.alpha; beta=M.beta; trace=M.trace;
    save('-v7',[kernel{1} '.mat'],'P','initial','alpha','beta','trace');
end
"""


def check(name, octave):
    trial = split(load(name), seed=1)
    views = np.empty((1, len(trial.raw)), dtype=object)
    for v, x in enumerate(trial.raw):
        views[0, v] = np.where(trial.ox[:, v, None], x, np.nan)
    env = dict(os.environ)
    env["NAIL_NATIVE_DIR"] = str(Path(nail.__file__).resolve().parents[1] / "matlab")
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        savemat(
            Path(tmp) / "masked.mat",
            {"X": views, "Y": trial.weak, "Ox": trial.ox, "Oy": trial.oy},
        )
        subprocess.run([octave, "-qf", "--eval", NATIVE], cwd=tmp, env=env, check=True)
        for kernel in ("gaussian", "linear"):
            cfg = Options(kernel=kernel, seed=1, ridge=8, mu=100, iterations=6)
            model = fit_refined(list(views[0]), trial.weak, trial.ox, cfg)
            ref = loadmat(Path(tmp) / f"{kernel}.mat")
            scores = model.scores()
            err = abs(scores - ref["P"])
            print(
                f"{name} {kernel} max_abs={err.max():.3g} "
                f"MAE={err.mean():.3g} "
                f"decision_mismatches={np.count_nonzero((scores > 0.5) != (ref['P'] > 0.5))}"
            )
            for field, actual in [
                ("P", scores),
                ("initial", model.initial),
                ("alpha", model.alpha[None, :]),
                ("beta", model.beta),
                ("trace", model.trace),
            ]:
                np.testing.assert_allclose(
                    actual,
                    ref[field],
                    rtol=1e-8,
                    atol=1e-9,
                    err_msg=f"{name} {kernel} {field}",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument(
        "--data",
        choices=["emotions", "yeast"],
        nargs="+",
        default=["emotions", "yeast"],
    )
    args = parser.parse_args()
    octave = (
        str(Path(args.octave).resolve()) if Path(args.octave).is_file() else args.octave
    )
    with threadpool_limits(limits=1):
        for name in args.data:
            check(name, octave)
