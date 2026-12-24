# Fixed multi-channel conformal residual CUSUM

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim Phuc Tran · **Under revision**

Research code for *A Fixed Multi-Channel Conformal Residual Cumulative Sum Chart for Robust Monitoring of Machine-Learning Residuals*.

A prediction error can drift upwards or downwards, or grow more variable without a change in its mean. The chart accumulates evidence from positive, negative and absolute residual scores against a fixed reference sample. A single control limit is calibrated for the maximum of the three channels.

## Run a small example

Use Linux with Python 3.12 and g++ with C++17 and OpenMP support. Run from the repository root. The first run compiles the numerical kernels locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

The example prints mean times to alarm for five charts under a stable Student t process and a positive shift. It uses 1,000 calibration paths and 2,000 evaluation paths per condition, so estimates vary more than in the full experiment.

## Verify the implementations

```bash
python test_engine.py
python vovk_comparison/test_engine.py
```

The tests check score calculations, ties, stopping times, calibration and safety limits. The second suite covers the comparison with sequentially updated ranks.

## Run the full study

These CPU-intensive steps use 200,000 calibration paths and 200,000 evaluation paths per scenario. Run in order so the comparisons can reuse the fitted thresholds.

```bash
python rerun_200k.py --workers 2 --threads 4
python benchmark/prepare_data.py
CHART_THREADS=4 python benchmark/run_benchmark.py
python audit_200k.py --threads 4
python vovk_comparison/run_comparison.py --threads 4
python vovk_comparison/audit_results.py
```

The preparation script downloads and verifies [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) (Brooks, Pope and Marcolini, UCI Machine Learning Repository). For offline use, place airfoil_self_noise.dat in benchmark/data/. The benchmark resamples held-out residuals from a random forest. The original measurements have no assumed time order.

Inspect results/simulation_results.csv, benchmark/results.csv and vovk_comparison/results/results.csv. The comparison includes two Simple Jumper and three CAO conformal CUSUMs. Use the same compiler and standard library when comparing exact random draws. Reuse checkpoints with --resume only for an identical configuration and source version.
