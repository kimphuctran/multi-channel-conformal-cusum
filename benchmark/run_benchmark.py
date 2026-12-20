"""Conditional empirical-bootstrap chart comparison on Airfoil RF residuals.

Run from any working directory. The common engine is stored one directory up.
All data preprocessing and calibration-score construction precede monitoring.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation import Engine, CHARTS

CALIBRATION_PATHS = 200_000
EVALUATION_PATHS = 200_000
STREAM_BASE = 10**12
STREAM_WIDTH = 10**6
SEARCH_STREAM_ID = 9000
SCENARIO_STREAM_IDS = {
    "null": 9001,
    "shift_pos": 9002,
    "shift_neg": 9003,
    "scale135": 9004,
}


def path_stream(stream_id, n):
    """Reserve disjoint seed+r ranges; reusing search paths is intentional."""
    if n < 2 or n > STREAM_WIDTH:
        raise ValueError("Path count must be between 2 and the reserved stream width")
    start = STREAM_BASE + stream_id * STREAM_WIDTH
    return {
        "stream_id": stream_id,
        "paths": n,
        "seed": start,
        "path_seed_first": start,
        "path_seed_last": start + n - 1,
    }


def paired_summary(rl, scenario, stream):
    """Pointwise MC intervals for differences on the same completed paths.

    A negative difference means that 3C-CRS signals sooner. These intervals
    condition on the frozen setup and selected thresholds. The deterministic
    empirical Shewhart comparator does not attain the same baseline ARL.
    """
    if rl.ndim != 2 or rl.shape[1] != len(CHARTS) or np.any(rl <= 0):
        raise ValueError("Paired comparisons require all five completed run lengths")
    x = rl[:, 0].astype(np.float64)
    rows = []
    for j in range(1, len(CHARTS)):
        y = rl[:, j].astype(np.float64)
        delta = x - y
        mean = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        rows.append({
            "scenario": scenario,
            "chart_a": CHARTS[0],
            "chart_b": CHARTS[j],
            "n_pairs": len(delta),
            "stream_id": stream["stream_id"],
            "seed": stream["seed"],
            "path_seed_last": stream["path_seed_last"],
            "arl_a": float(x.mean()),
            "arl_b": float(y.mean()),
            "mean_difference_a_minus_b": mean,
            "paired_mcse": se,
            "paired_ci_low": mean - 1.96 * se,
            "paired_ci_high": mean + 1.96 * se,
            "fraction_a_signals_first": float(np.mean(delta < 0)),
            "fraction_tied": float(np.mean(delta == 0)),
            "fraction_b_signals_first": float(np.mean(delta > 0)),
            "baseline_comparison_note": (
                "Deterministic empirical Shewhart has an unmatched baseline ARL; "
                "this is a paired observed difference, not an equal-ARL ranking."
                if j == 4 else
                "Both thresholds target ARL200; consult independent null validation "
                "for the achieved baseline ARLs."
            ),
        })
    return rows


def main():
    start = time.time()
    pools = np.load(HERE / "residual_pools.npz")
    mu, sd = float(pools["mu"]), float(pools["sd"])
    # Standardization here makes the engine's ±0.5 and ×1.35 modifications
    # act in the frozen preprocessing units, with scale centered at frozen mu.
    population = (pools["population"] - mu) / sd
    calibration = (pools["calibration"] - mu) / sd
    engine = Engine(calibration, mu=0.0, sd=1.0,
                    ewma0=float(pools["ewma0"]), k=1.1)
    streams = {"search": path_stream(SEARCH_STREAM_ID, CALIBRATION_PATHS)}
    streams.update({scenario: path_stream(stream_id, EVALUATION_PATHS)
                    for scenario, stream_id in SCENARIO_STREAM_IDS.items()})
    ranges = sorted((s["path_seed_first"], s["path_seed_last"]) for s in streams.values())
    if any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("Calibration and evaluation path seed ranges overlap")
    search_seed = streams["search"]["seed"]
    print(f"Calibrating Airfoil benchmark with {CALIBRATION_PATHS:,} paths", flush=True)
    h = engine.calibrate(law="empirical", population=population,
                         n=CALIBRATION_PATHS, seed=search_seed, target=200.0)
    search_rows = [dict(row, stream_id=SEARCH_STREAM_ID,
                        path_seed_last=streams["search"]["path_seed_last"])
                   for row in engine.calibration_diagnostics]
    pd.DataFrame(search_rows).to_csv(HERE / "calibration_search.csv", index=False)
    rows, paired_rows, rl_arrays = [], [], {}
    for scenario in SCENARIO_STREAM_IDS:
        stream = streams[scenario]
        seed = stream["seed"]
        rl = engine.run(EVALUATION_PATHS, h, law="empirical", scenario=scenario,
                        seed=seed, population=population)
        rl_arrays[scenario] = rl
        rows.extend(engine.summary(rl, h, scenario=scenario, seed=seed,
                                   stream_id=stream["stream_id"],
                                   path_seed_last=stream["path_seed_last"]))
        paired_rows.extend(paired_summary(rl, scenario, stream))
        print(scenario, dict(zip(CHARTS, rl.mean(axis=0))), flush=True)
    np.savez_compressed(HERE / "runlengths.npz", **rl_arrays)
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "results.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(HERE / "paired_differences.csv", index=False)
    exceedances = int(np.sum(np.abs(population) > h[4]))
    exact_sw_arl = len(population) / exceedances
    metadata = {
        "target_arl": 200.0,
        "calibration_paths": CALIBRATION_PATHS,
        "evaluation_paths_each_scenario": EVALUATION_PATHS,
        "threshold_search_seed": search_seed,
        "evaluation_seed_initial": streams["null"]["seed"],
        "evaluation_scenario_seed_stride": STREAM_WIDTH,
        "path_seed_scheme": "base + stream_id * stream_width + path_index; path_index starts at0",
        "path_seed_base": STREAM_BASE,
        "path_seed_stream_width": STREAM_WIDTH,
        "path_seed_streams": streams,
        "calibration_and_evaluation_seed_ranges_disjoint": True,
        "common_random_numbers": "The same search path seeds are reused across trial thresholds; the five charts share each evaluation path, enabling paired differences. Search and every evaluation scenario use disjoint path-seed ranges.",
        "reference_value": 1.1,
        "frozen_calibration_size": 200,
        "empirical_population_size": len(population),
        "thresholds": dict(zip(CHARTS, map(float, h))),
        "shewhart_exceedance_count_in_empirical_population": exceedances,
        "shewhart_exact_baseline_arl": exact_sw_arl,
        "shewhart_discrete_calibration_note": "A deterministic Shewhart threshold cannot attain ARL200 on 703 equally weighted atoms. The nearest attainable positive-tail ARL is reported; this comparator is not matched at200 and must not be ranked against the others as if false-alarm rates were equal.",
        "baseline_law": "iid empirical bootstrap of the 703 heldout standardized RF residuals",
        "perturbations": {"shift_pos": "Z+0.5", "shift_neg": "Z-0.5", "scale135": "1.35Z"},
        "original_scale_perturbations": {"shift_pos_dB": 0.5*sd, "shift_neg_dB": -0.5*sd, "scale135": "mu+1.35*(residual-mu)"},
        "timing": "zero-state paths; perturbation starts at first observation",
        "safety_cap": 1000000,
        "hard_cap_hits": 0,
        "interval_interpretation": "Pointwise Monte Carlo uncertainty conditional on data split, fitted predictor, preprocessing, calibration bank, empirical population and selected threshold; excludes data, fitting and threshold-selection uncertainty.",
        "paired_comparison_file": "paired_differences.csv",
        "paired_interval_interpretation": "Pointwise normal 95% intervals from the sample standard deviation of within-path differences (3C-CRS minus comparator), divided by sqrt(200000). Negative differences favor 3C-CRS. The deterministic empirical Shewhart has an unmatched baseline ARL; its paired difference is not an equal-ARL ranking. No multiple-comparison adjustment is applied.",
        "raw_runlength_file": "runlengths.npz",
        "raw_runlength_columns": CHARTS,
        "randomized_shewhart_file": "supplemental_randomized_shewhart_exact.csv",
        "randomized_shewhart_method": "Exact one-step probabilities under the finite empirical population, with boundary randomization calibrated to exact baseline ARL200; no Monte Carlo simulation error.",
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "benchmark_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "engine_code_sha256": hashlib.sha256((HERE.parent / "simulation.py").read_bytes()).hexdigest(),
        "elapsed_seconds": time.time()-start,
    }
    (HERE / "benchmark_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    # Optional supplemental comparator: a randomized boundary removes the
    # 703-atom discretization limitation without changing the empirical law.
    a = np.abs(population)
    boundary = float(np.sort(a)[-(int(len(a)/200.0)+1)])
    n_above, n_equal = int(np.sum(a > boundary)), int(np.sum(a == boundary))
    theta = (len(a)/200.0 - n_above) / n_equal
    assert 0 <= theta <= 1
    supplemental = []
    for scenario, values in [("null", population), ("shift_pos", population+0.5),
                             ("shift_neg", population-0.5), ("scale135", population*1.35)]:
        above = int(np.sum(np.abs(values)>boundary))
        equal = int(np.sum(np.abs(values)==boundary))
        p = (above + theta*equal)/len(values)
        supplemental.append(dict(scenario=scenario,chart="Boundary-randomized-Shewhart",
                                 boundary=boundary,boundary_alarm_probability=theta,
                                 atoms_above=above,atoms_equal=equal,
                                 one_step_alarm_probability=p,exact_arl=1/p))
    pd.DataFrame(supplemental).to_csv(HERE / "supplemental_randomized_shewhart_exact.csv", index=False)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
