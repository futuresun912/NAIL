"""Time v3 against a trusted checkout of the published v2 on the same rows."""

import argparse
import csv
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nail
from nail.data import SIZES, load, split


def release_module(path):
    source = path.resolve() / "nail" / "__init__.py"
    if source == Path(nail.__file__).resolve() or not source.is_file():
        raise ValueError("Pass a separate trusted checkout containing nail/__init__.py")
    spec = spec_from_file_location("nail_release", source)
    mod = module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def timed(t, fn, options, kw):
    weak = t.weak
    now = perf_counter()
    cpu = process_time()
    m = fn(t.raw, weak, t.ox, options, **kw)
    p = m.scores()
    return p, process_time() - cpu, perf_counter() - now, len(m.trace)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("v2", type=Path, help="Trusted checkout at 937c2a0")
    cli.add_argument("--root", type=Path, default=Path("runs/transfer"))
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument(
        "--check", action="store_true", help="Check saved scores after timing"
    )
    args = cli.parse_args()
    old = release_module(args.v2)
    args.root.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for name in args.data:
            inputs = load(name)
            rows = []
            for seed in range(301, 311):
                t = split(
                    inputs,
                    seed,
                    limit=2000 if name in ("corel5k", "pascal07") else None,
                )
                tasks = [
                    ("v2", old.fit_refined, old.refined_options(seed=seed), {}),
                    (
                        "v3",
                        nail.fit_transfer,
                        nail.transfer_options(seed=seed),
                        {"nonempty": name == "pascal07"},
                    ),
                ]
                if seed % 2:
                    tasks.reverse()
                entry = {"dataset": name, "seed": seed}
                scores = {}
                for label, fn, opts, kw in tasks:
                    (
                        scores[label],
                        entry[label + "_cpu"],
                        entry[label + "_wall"],
                        entry[label + "_steps"],
                    ) = timed(t, fn, opts, kw)
                if args.check:
                    with np.load(args.root / f"{name}_{seed:03}.npz") as z:
                        for label, p in scores.items():
                            np.testing.assert_allclose(
                                p, z[label], rtol=1.0e-7, atol=1.0e-8
                            )
                for k in ("cpu", "wall"):
                    entry[k + "_speedup"] = entry["v2_" + k] / entry["v3_" + k]
                rows.append(entry)
                print(name, seed, flush=True)
            with (args.root / f"time_{name}.csv").open("w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(
                name,
                "median paired CPU speedup",
                median(r["cpu_speedup"] for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
