"""Reproduce the Airfoil data split and random-forest residual pools.

This is a public regression benchmark, not a chronological process-monitoring
dataset. Subsequent run-length experiments resample an empirical residual pool.
"""
from pathlib import Path
import hashlib
import json
import platform
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
RAW_SHA256 = "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"
SOURCE = "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip"


def main():
    (HERE / "data").mkdir(exist_ok=True)
    raw = HERE / "data" / "airfoil_self_noise.dat"
    if not raw.exists():
        archive = HERE / "airfoil_self_noise.zip"
        archive.write_bytes(urllib.request.urlopen(SOURCE, timeout=60).read())
        with zipfile.ZipFile(archive) as z:
            raw.write_bytes(z.read("airfoil_self_noise.dat"))
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == RAW_SHA256
    data = np.loadtxt(raw)
    assert data.shape == (1503, 6) and np.isfinite(data).all()
    split_seed, model_seed = 20260924, 20260925
    order = np.random.default_rng(split_seed).permutation(len(data))
    indices = {
        "fit": order[:500],
        "preprocess": order[500:600],
        "calibration": order[600:800],
        "empirical_population": order[800:],
    }
    assert len(np.unique(np.concatenate(list(indices.values())))) == len(data)
    model = RandomForestRegressor(
        n_estimators=300,
        criterion="squared_error",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=5,
        max_features=1.0,
        bootstrap=True,
        random_state=model_seed,
        n_jobs=1,
    )
    X, y = data[:, :5], data[:, 5]
    model.fit(X[indices["fit"]], y[indices["fit"]])
    predicted = model.predict(X)
    residual = y - predicted
    prep = residual[indices["preprocess"]]
    mu, sd = float(np.mean(prep)), float(np.std(prep, ddof=1))
    ewma0 = float(np.mean(np.abs((prep - mu) / sd)))
    population = residual[indices["empirical_population"]]
    bank = residual[indices["calibration"]]
    assignments = np.empty(len(data), dtype=object)
    for name, ix in indices.items():
        assignments[ix] = name
    frame = pd.DataFrame(data, columns=[
        "frequency_Hz", "angle_of_attack_deg", "chord_length_m",
        "free_stream_velocity_m_s", "displacement_thickness_m", "sound_pressure_dB"
    ])
    frame.insert(0, "row_index_zero_based", np.arange(len(data)))
    frame["split"] = assignments
    frame["prediction_dB"] = predicted
    frame["residual_dB"] = residual
    frame["standardized_residual"] = (residual - mu) / sd
    frame.to_csv(HERE / "row_assignments_and_predictions.csv", index=False)
    np.savez(HERE / "residual_pools.npz", preprocessing=prep,
             calibration=bank, population=population, mu=mu, sd=sd, ewma0=ewma0)
    empirical_index = indices["empirical_population"]
    metadata = {
        "source_url": SOURCE,
        "source_documentation": "https://archive.ics.uci.edu/dataset/291/airfoil+self+noise",
        "dataset_doi": "10.24432/C5VW2C",
        "citation": "Brooks, T., Pope, D., and Marcolini, M. (1989). Airfoil Self-Noise [Dataset]. UCI Machine Learning Repository.",
        "license": "Creative Commons Attribution 4.0 International",
        "download_date_utc": "2026-09-24",
        "raw_sha256": RAW_SHA256,
        "raw_shape": list(data.shape),
        "split_seed": split_seed,
        "model_seed": model_seed,
        "split_sizes": {name: len(ix) for name, ix in indices.items()},
        "model": model.get_params(),
        "preprocess_residual_mean_dB": mu,
        "preprocess_residual_sd_dB_ddof1": sd,
        "ewma_abs_standardized_initial_value": ewma0,
        "empirical_population_mean_dB": float(population.mean()),
        "empirical_population_sd_dB_ddof1": float(population.std(ddof=1)),
        "empirical_population_mean_standardized": float(((population-mu)/sd).mean()),
        "heldout_RMSE_dB": float(np.sqrt(mean_squared_error(y[empirical_index], predicted[empirical_index]))),
        "heldout_MAE_dB": float(mean_absolute_error(y[empirical_index], predicted[empirical_index])),
        "heldout_R2": float(r2_score(y[empirical_index], predicted[empirical_index])),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "interpretation": "Conditional empirical bootstrap stress experiment; no chronology, natural change points, prospective validation or factory alarm claims."
    }
    (HERE / "data_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: metadata[k] for k in ["split_sizes", "preprocess_residual_mean_dB", "preprocess_residual_sd_dB_ddof1", "heldout_RMSE_dB", "heldout_R2"]}, indent=2))


if __name__ == "__main__":
    main()
