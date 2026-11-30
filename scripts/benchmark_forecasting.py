# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "chronos-forecasting==2.3.2",
#   "timestral @ git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff",
#   "torch==2.13.0",
#   "pyarrow==24.0.0",
# ]
# ///
"""Compare pinned CPU forecasting references with daily and electricity baselines."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from forecast_assets import FORECAST_DATASETS, HUB, PROJECT, cache_assets


MODELS = {
    "chronos-2-small": ("autogluon/chronos-2-small", "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
                        "f2780468adc8b16322aa0b6e28b26476c9401ecf64ab53292b6d2b0d3f423722",
                        "492290ae82bb89f9769e3479ce90b3179de1f33e600c34daa0352531538b23cd"),
    "timestral-28m": ("mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47",
                      "0cdf44b8ea981191de53078e0a5ecbbd437046bd939a546d5dbe17868f71281f",
                      "dfc83c6220937ce5fc6687b35a4df94cd25e28a2cfe6fb92a23dad6301b2015d"),
}
ASSETS = dict(FORECAST_DATASETS)
for key, (repo, revision, config, weights) in MODELS.items():
    for name, digest in (("config.json", config), ("model.safetensors", weights)):
        ASSETS[f"reference/{key}/{name}"] = (f"{HUB}/{repo}/resolve/{revision}/{name}", digest)

QUANTILES = [0.1, 0.5, 0.9]


@dataclass(frozen=True)
class Window:
    origin: str
    context: np.ndarray
    actual: np.ndarray
    forecast_rows: slice
    known: np.ndarray | None = None


def daily_windows(csv):
    report = subprocess.run(
        ["forge", "--offline", "run", "--compiled", "examples/forecast_csv.march", "--", str(csv)],
        cwd=PROJECT, text=True, capture_output=True, check=False,
    )
    if report.returncode:
        raise RuntimeError(report.stderr + report.stdout)
    march = json.loads(report.stdout.splitlines()[-1])
    values = pd.read_csv(csv, parse_dates=["ds"]).set_index("ds")["y"].sort_index().asfreq("D")
    last_daily = pd.Timedelta(days=1)
    windows = []
    for cutoff in map(pd.Timestamp, march["cutoffs"]):
        days = pd.date_range(cutoff + last_daily, periods=14, freq="D")
        windows.append(Window(
            cutoff.date().isoformat(), values.loc[:cutoff].to_numpy(np.float32),
            values.reindex(days).to_numpy(), slice(0, 14),
        ))
    baselines = {row["method"]: {"mae": row["mae"], "scored": row["scored"]}
                 for row in march["models"]}
    scored = sum(np.isfinite(window.actual).sum() for window in windows)
    if not windows or any(row["scored"] != scored for row in baselines.values()):
        raise ValueError("Daily forecast references and March scored different numbers of targets")
    return windows, baselines


def electricity_windows(cache):
    actuals = pd.read_parquet(cache / "foretec/actuals.parquet", filters=[("zone", "==", "FR"), ("target", "==", "load")])
    data = pd.read_parquet(cache / "foretec/live.parquet", filters=[
        ("model", "==", "tso_cutoff"), ("zone", "==", "FR"), ("target", "==", "load"),
    ])
    frame = actuals.set_index("delivery_utc")["value"].sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate quarter-hour in Foretec France load")
    frame = frame.asfreq("15min")
    if data.empty or frame.empty:
        raise ValueError("Missing Foretec France load or grid forecasts")
    windows = []
    baseline_errors = {name: [] for name in ("last_value", "seasonal_naive_7d", "grid_operator")}
    past_covariates = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    for issue_date, issued in data.sort_values("delivery_utc").groupby("issue_date", sort=True):
        forecast = issued.set_index("delivery_utc")["point"]
        if not forecast.index.is_unique:
            raise ValueError(f"Duplicate grid forecast quarter-hour for {issue_date}")
        # Each observation is a quarter-hour average. Use only intervals that ended by the gate.
        gate = pd.Timestamp(f"{issue_date} 11:30", tz="Europe/Paris").tz_convert("UTC").tz_localize(None)
        step = pd.Timedelta(minutes=15)
        context = frame.loc[:gate - step]
        future = pd.date_range(gate, forecast.index[-1], freq=step)
        offset = future.get_loc(forecast.index[0])
        if not forecast.index.equals(future[offset:]):
            raise ValueError(f"Noncontiguous delivery day for {issue_date}")
        forecast_rows = slice(offset, len(future))
        targets = frame.reindex(forecast.index).to_numpy()
        weekly_lags = forecast.index - pd.Timedelta(days=7)
        weekly = frame.reindex(weekly_lags).to_numpy()
        past_known = past_covariates.reindex(context.index).to_numpy(np.float32)
        future_known = forecast.reindex(future).to_numpy(np.float32)
        past_covariates = pd.concat([past_covariates, forecast], verify_integrity=True)
        if not np.isfinite(targets).all() or not np.isfinite(weekly).all():
            # Give every model exactly the same scored quarters.
            continue
        if weekly_lags[-1] >= gate or not np.isfinite(forecast).all() or len(context) < 7 * 96:
            raise ValueError(f"Invalid baseline or insufficient history for {issue_date}")
        known = np.concatenate([past_known, future_known])
        windows.append(Window(issue_date, context.to_numpy(np.float32), targets, forecast_rows, known))
        for name, values in (
            ("last_value", context.dropna().iloc[-1]),
            ("seasonal_naive_7d", weekly),
            ("grid_operator", forecast.to_numpy()),
        ):
            baseline_errors[name].extend(np.abs(targets - values))
    if not windows:
        raise ValueError("No comparable Foretec delivery days")
    baselines = {name: {"mae": float(np.mean(errors)), "scored": len(errors)}
                 for name, errors in baseline_errors.items()}
    return windows, baselines


def chronos_predict(model, context, horizon, known):
    inputs = {"target": context}
    if known is not None:
        series = {str(i): values for i, values in enumerate(np.atleast_2d(known))}
        inputs["past_covariates"] = {name: values[:len(context)] for name, values in series.items()}
        inputs["future_covariates"] = {name: values[len(context):] for name, values in series.items()}
    forecasts, _ = model.predict_quantiles(
        [inputs], prediction_length=horizon, quantile_levels=QUANTILES,
    )
    return forecasts[0][0].numpy()


def timestral_predict(model, context, horizon, known):
    known = None if known is None else known.reshape(1, 1, -1)
    forecast = model.forecast(context, prediction_length=horizon, known_covariates=known)
    return np.column_stack([forecast.quantile(q)[0, 0].cpu().numpy() for q in QUANTILES])


def score_model(predict, windows, use_known):
    times = []
    predictions = []
    targets = []
    for index, window in enumerate(windows):
        horizon = window.forecast_rows.stop
        known = window.known if use_known else None
        if index == 0:
            predict(window.context, horizon, known)  # One warm-up outside the timed samples.
        start = time.perf_counter()
        forecast = predict(window.context, horizon, known)
        times.append((time.perf_counter() - start) * 1000)
        if (forecast.shape != (horizon, len(QUANTILES))
                or not np.isfinite(forecast).all()
                or np.any(np.diff(forecast, axis=1) < 0.0)):
            raise ValueError(f"Invalid P10/P50/P90 forecast after {window.origin}")
        actual = np.isfinite(window.actual)
        predictions.append(forecast[window.forecast_rows][actual])
        targets.append(window.actual[actual])
    lower, median, upper = np.concatenate(predictions).T
    actual = np.concatenate(targets)
    error = actual[:, None] - np.column_stack((lower, median, upper))
    levels = np.asarray(QUANTILES)
    return {
        "mae": float(np.mean(np.abs(actual - median))),
        "mean_pinball": float(np.mean(np.maximum(levels * error, (levels - 1) * error))),
        "coverage_80": float(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width_80": float(np.mean(upper - lower)),
        "scored": len(actual),
        "median_inference_ms": float(np.median(times)),
    }


def benchmark(cache, threads):
    from timestral import TimestralForecaster

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    sets = {
        "daily_pageviews": daily_windows(cache / "example_wp_log_peyton_manning.csv"),
        "france_electricity_load": electricity_windows(cache),
    }
    results = {name: {"origins": [w.origin for w in windows], "baselines": baselines,
                      "models": {}}
               for name, (windows, baselines) in sets.items()}
    with torch.inference_mode():
        for key, pipeline, predict, cpu in (
            ("chronos-2-small", Chronos2Pipeline, chronos_predict, {"device_map": "cpu"}),
            ("timestral-28m", TimestralForecaster, timestral_predict, {"device": "cpu"}),
        ):
            model = pipeline.from_pretrained(str(cache / "reference" / key), local_files_only=True, **cpu)
            def forecast(context, horizon, known):
                return predict(model, context, horizon, known)
            for name, (windows, _) in sets.items():
                scores = {"target_only": score_model(forecast, windows, use_known=False)}
                if windows[0].known is not None:
                    scores["with_grid_operator"] = score_model(forecast, windows, use_known=True)
                results[name]["models"][key] = scores
    return {
        "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__,
        "torch_threads": threads,
        "model_revisions": {key: revision for key, (_, revision, _, _) in MODELS.items()},
        "datasets": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / ".models/forecast")
    parser.add_argument("--fetch", action="store_true", help="Download missing or corrupt pinned assets")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        parser.error("--threads must be between 1 and the available logical CPU count")
    try:
        cache = args.cache_dir.resolve()
        cache_assets(cache, args.fetch, ASSETS)
        print(json.dumps(benchmark(cache, args.threads), indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
