"""Compare Python and GNU Octave on identical masked rows for v2 through v13."""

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
from experiments.evidence import method_name
from nail import fit_refined, fit_transfer, refined_options, transfer_options
from nail.data import SIZES, load, split

# Octave receives no hidden labels or masked features.
NATIVE = """
addpath(getenv('NAIL_NATIVE_DIR'));
load('masked.mat');
for kernel = {'gaussian','linear'}
    cfg=struct('mode',getenv('NAIL_MODE'),'kernel',kernel{1},'seed',1);
    cfg.nonempty=strcmp(getenv('NAIL_NONEMPTY'),'1');
    [P,M]=nail_enhanced(X,Y,Ox,Oy,cfg);
    initial=M.initial; alpha=M.alpha; beta=M.beta; trace=M.trace;
    save('-v7',[kernel{1} '.mat'],'P','initial','alpha','beta','trace');
end
"""


def check(
    name,
    octave,
    transfer=False,
    evidence=False,
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
    ranking=False,
    precision=False,
    cardinality=False,
):
    precision = precision or cardinality
    ranking = ranking or precision
    recall = recall or ranking
    calibrated = calibrated or recall
    context = context or calibrated
    support = support or context
    balanced = balanced or support
    evidence = evidence or joint or balanced
    transfer = transfer or evidence
    image = name in ("pascal07", "corel5k")
    nonempty = transfer and name == "pascal07"
    trial = split(load(name), seed=1, limit=2000 if image else None)
    views = np.empty((1, len(trial.raw)), dtype=object)
    for v, x in enumerate(trial.raw):
        masked = x.astype(np.float32 if x.shape[1] > 128 else np.float64)
        masked[~trial.ox[:, v]] = np.nan
        views[0, v] = masked
        trial.raw[v] = masked
    env = dict(os.environ)
    env["NAIL_NATIVE_DIR"] = str(Path(nail.__file__).resolve().parents[1] / "matlab")
    env["NAIL_MODE"] = (
        method_name(joint, balanced, support, context, calibrated, recall)
        if evidence
        else ("transfer" if transfer else "refined")
    )
    if ranking:
        env["NAIL_MODE"] = "ranking"
    if precision:
        env["NAIL_MODE"] = "cardinality" if cardinality else "precision"
    env["NAIL_NONEMPTY"] = str(int(nonempty))
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        savemat(
            Path(tmp) / "masked.mat",
            {"X": views, "Y": trial.weak, "Ox": trial.ox, "Oy": trial.oy},
        )
        subprocess.run([octave, "-qf", "--eval", NATIVE], cwd=tmp, env=env, check=True)
        for kernel in ("gaussian", "linear"):
            if transfer:
                cfg = transfer_options(
                    kernel=kernel,
                    seed=1,
                    joint=joint or balanced,
                    balanced=balanced,
                    support=support,
                    context=context,
                    calibrated=calibrated,
                    recall=recall,
                    ranking=ranking,
                    precision=precision,
                    cardinality=cardinality,
                )
                model = fit_transfer(
                    trial.raw,
                    trial.weak,
                    trial.ox,
                    cfg,
                    nonempty=nonempty,
                    evidence=evidence,
                )
            else:
                cfg = refined_options(kernel=kernel, seed=1)
                model = fit_refined(trial.raw, trial.weak, trial.ox, cfg)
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
                # Image descriptors use single-precision products and reductions.
                np.testing.assert_allclose(
                    actual,
                    ref[field],
                    rtol=1e-5 if image else 1e-8,
                    atol=1e-5 if image else 1e-9,
                    err_msg=f"{name} {kernel} {field}",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", default="octave-cli")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--cardinality", action="store_true", help="Compare v13 instead of v2"
    )
    modes.add_argument(
        "--precision", action="store_true", help="Compare v12 instead of v2"
    )
    modes.add_argument(
        "--ranking", action="store_true", help="Compare v11 instead of v2"
    )
    modes.add_argument(
        "--recall", action="store_true", help="Compare v10 instead of v2"
    )
    modes.add_argument(
        "--calibrated", action="store_true", help="Compare v9 instead of v2"
    )
    modes.add_argument(
        "--context", action="store_true", help="Compare v8 instead of v2"
    )
    modes.add_argument(
        "--support", action="store_true", help="Compare v7 instead of v2"
    )
    modes.add_argument(
        "--balanced", action="store_true", help="Compare v6 instead of v2"
    )
    modes.add_argument("--joint", action="store_true", help="Compare v5 instead of v2")
    modes.add_argument(
        "--evidence", action="store_true", help="Compare v4 instead of v2"
    )
    modes.add_argument(
        "--transfer", action="store_true", help="Compare v3 instead of v2"
    )
    parser.add_argument(
        "--data",
        choices=list(SIZES),
        nargs="+",
        default=["emotions", "yeast"],
    )
    args = parser.parse_args()
    octave = (
        str(Path(args.octave).resolve()) if Path(args.octave).is_file() else args.octave
    )
    with threadpool_limits(limits=1):
        for name in args.data:
            check(
                name,
                octave,
                args.transfer,
                args.evidence,
                args.joint,
                args.balanced,
                args.support,
                args.context,
                args.calibrated,
                args.recall,
                args.ranking,
                args.precision,
                args.cardinality,
            )
