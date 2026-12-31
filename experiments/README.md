# Reproducing the results

Run from the repository root after installing the requirements. The following writes new files in `runs`. Use a fresh directory or preserve any previous trials before rerunning. Input verification is described in [the data notes](../datasets/README.md).

```bash
python experiments/prepare_data.py
python experiments/prepare_data.py --check
python experiments/paired.py
python experiments/paired.py --data emotions --noise
python experiments/paired.py --seeds 101 102 103 104 105 106 107 108 109 110 --no-ablation --out runs/confirm
python experiments/audit.py --replay
python experiments/sweep.py
python experiments/benchmark.py --reference runs/confirm/main
python experiments/summarize.py
```

To reproduce one split, use `python experiments/paired.py --data emotions --seeds 1 --out runs/demo`. The audit expects all three suites above. Run `python experiments/pilot.py` to inspect the development grid. For native checks on the same Emotions and Yeast rows, run `python experiments/check_native.py --octave octave-cli`. The executable can be an absolute path. With Emotions prepared, `replay_emotions` in MATLAB or Octave writes 10 independent native Twister splits. The recorded environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, threadpoolctl 3.6.0 and GNU Octave 9.4.0.

## Audit files

| Path under runs | Contents |
|---|---|
| v2/main, v2/noise, confirm/main | Per-trial CSV and compressed NPZ with source indices, masks, predictions, v2 weights and optimization trace |
| trials.csv, summary.csv, paired.csv | Long-form metrics, means with sample SD, and matched v2 minus v1 differences |
| comparison.csv | Numeric comparison with Table 1. The ten main splits supply the means |
| sweep, sweep_summary.csv | Per-seed linear-HSIC Corel5k results and aggregates at five rates |
| benchmark, speed.csv | Separate timing comparison including a six-step v1 control |
| pilot.csv | Optional development grid evaluated within the observed training entries |

With archived outputs in place, skip training and use `python experiments/audit.py --rescore` to check masks, traces and stored predictions against the CSVs. Add `--replay` to refit the first v2 seed of each dataset and suite. The audit rebuilds three aggregate CSVs. `python experiments/summarize.py` regenerates the three other aggregate tables. Numerical tolerances target the recorded environment. Different BLAS or eigensolver implementations may produce different bases. Compare the provided masks before interpreting differences.

The archives use zero-based `ids`, Boolean `train`, `ox`, `oy` and full double-precision probability matrices `v1`, `v2`, and, for ablation runs, `linear`. Other variants have CSV metrics only. Trace columns are the objective before and after the accepted step at fixed weights, step size and maximum weight drift. Timing entries in the paired trial logs are measured only for v1 and v2. Zeros in untimed rows are placeholders.

**Timing protocol.** Use `speed.csv` for release timings. It times complete fit and score calls on seeds 101–110, including preprocessing and initialization, with one BLAS thread. It rotates the order of v1 (12 steps), v1_6 (6) and v2 (6). The benchmark checks both default predictions against saved scores when given a reference directory. Data loading, mask generation, metrics and serialization are excluded. The ratios are medians of paired times. The machine was shared, and absolute times can vary. The original main trial logs include earlier unbatched solver timings and are retained for provenance.
