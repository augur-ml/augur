# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["prophet==1.5.0"]
# ///
"""Backtest March, Prophet, and a same-weekday baseline on three 30-day windows."""

import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile
from urllib.request import urlopen

import pandas as pd
from prophet import Prophet, __version__ as prophet_version


PROJECT = Path(__file__).resolve().parent.parent
DATASET_NAME = "example_wp_log_peyton_manning.csv"
# The example dataset from https://facebook.github.io/prophet/docs/quick_start.html
DATASET_URL = (
    "https://raw.githubusercontent.com/meta/prophet/"
    "f57c4e13a29d18f927f2516f04990a3540711694/examples/" + DATASET_NAME
)
DATASET_SHA256 = "6b1383a6f458e317c5da0488abaf2cadccd7e80c84c7a543d084e1159d5bfa56"
EPOCH = date(1970, 1, 1)
HORIZON = 30
SEASONALITY = {"weekly_order": 3, "yearly_order": 10}
MARCH_RIDGE = 0.1


def load_dataset(local_csv):
    if local_csv is not None:
        return local_csv.read_bytes()

    cache = PROJECT / ".models/forecast" / DATASET_NAME
    if cache.exists():
        data = cache.read_bytes()
        if sha256(data).hexdigest() != DATASET_SHA256:
            raise ValueError(f"Dataset checksum mismatch. Remove {cache} and rerun.")
        return data

    with urlopen(DATASET_URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError(f"Dataset checksum mismatch for {DATASET_URL}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as directory:
        download = Path(directory) / DATASET_NAME
        download.write_bytes(data)
        download.replace(cache)
    return data


def read_observations(data):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    if not {"ds", "y"}.issubset(reader.fieldnames or []):
        raise ValueError("The CSV needs ds (YYYY-MM-DD) and y (numeric) columns")
    observations = {}
    for row in reader:
        day = date.fromisoformat(row["ds"])
        value = float(row["y"])
        if day in observations or not math.isfinite(value):
            raise ValueError(f"Duplicate date or non-finite observation for {day}")
        observations[day] = value
    if not observations:
        raise ValueError("The CSV has no observations")
    return dict(sorted(observations.items()))


def candidate_changepoints(history):
    # Space up to 25 candidates across the first 80% of the observed training dates.
    dates = list(history)
    last_index = min(len(dates) - 2, int(0.8 * len(dates)) - 1)
    count = min(25, last_index)
    return [dates[round(i * last_index / count)] for i in range(1, count + 1)]


def march_predict(history, days, changepoints, input_path):
    def epoch_day(day):
        return (day - EPOCH).days

    requested = [epoch_day(day) for day in days]
    request = {
        "observations": [{"day": epoch_day(day), "value": y} for day, y in history.items()],
        "days": requested,
        "options": {
            **SEASONALITY,
            "changepoints": [epoch_day(day) for day in changepoints],
            "ridge": MARCH_RIDGE,
        },
    }
    input_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
    completed = subprocess.run(
        ["forge", "run", "--compiled", "examples/forecast_daily.march", "--", str(input_path)],
        cwd=PROJECT, capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    predictions = json.loads(completed.stdout.splitlines()[-1])
    if [row["day"] for row in predictions] != requested:
        raise ValueError("March did not predict every requested date in order")
    for row in predictions:
        parts = [row[name] for name in ("trend", "weekly", "yearly", "events")]
        if not all(math.isfinite(part) for part in parts) or not math.isclose(
            row["value"], math.fsum(parts), rel_tol=1e-6, abs_tol=1e-6,
        ):
            raise ValueError(f"Invalid March components on epoch day {row['day']}")
    return dict(zip(days, (row["value"] for row in predictions), strict=True))


def prophet_predict(history, days, changepoints):
    model = Prophet(
        growth="linear", seasonality_mode="additive", daily_seasonality=False,
        weekly_seasonality=SEASONALITY["weekly_order"],
        yearly_seasonality=SEASONALITY["yearly_order"],
        changepoints=pd.to_datetime(changepoints), uncertainty_samples=0,
    )
    model.fit(pd.DataFrame({"ds": pd.to_datetime(list(history)), "y": list(history.values())}), seed=42)
    forecast = model.predict(pd.DataFrame({"ds": pd.to_datetime(days)}))
    return dict(zip(forecast["ds"].dt.date, forecast["yhat"], strict=True))


def weekday_predict(history, days):
    # The last known value for each weekday is fixed at the cutoff for the full horizon.
    last_by_weekday = {day.weekday(): value for day, value in history.items()}
    missing = {day.weekday() for day in days} - last_by_weekday.keys()
    if missing:
        raise ValueError("Each training window needs at least one observation for every weekday")
    return {day: last_by_weekday[day.weekday()] for day in days}


def backtest(observations, input_path):
    last_day = max(observations)
    pooled = {name: [] for name in ("march", "prophet", "same_weekday")}
    folds = []
    for windows_back in (3, 2, 1):
        cutoff = last_day - timedelta(days=windows_back * HORIZON)
        days = [cutoff + timedelta(days=i) for i in range(1, HORIZON + 1)]
        history = {day: y for day, y in observations.items() if day <= cutoff}
        targets = {day: observations[day] for day in days if day in observations}
        if len(history) < 7 or not targets:
            raise ValueError(f"Insufficient history or known targets for the window after {cutoff}")
        changepoints = candidate_changepoints(history)
        predictions = {
            "same_weekday": weekday_predict(history, days),
            "march": march_predict(history, days, changepoints, input_path),
            "prophet": prophet_predict(history, days, changepoints),
        }
        scores = {}
        for name, predicted in predictions.items():
            if set(predicted) != set(days) or not all(math.isfinite(y) for y in predicted.values()):
                raise ValueError(f"Invalid {name} forecasts after {cutoff}")
            errors = [abs(predicted[day] - actual) for day, actual in targets.items()]
            scores[name] = statistics.fmean(errors)
            pooled[name].extend(errors)
        folds.append({"cutoff": cutoff.isoformat(), "train_rows": len(history),
                      "scored_days": len(targets), "mae": scores})
    return folds, {name: statistics.fmean(errors) for name, errors in pooled.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local daily ds,y CSV (defaults to Prophet's pinned example)")
    args = parser.parse_args()
    data = load_dataset(args.csv)
    observations = read_observations(data)
    with tempfile.TemporaryDirectory() as directory:
        folds, pooled_mae = backtest(observations, Path(directory) / "forecast.json")
    print(json.dumps({
        "dataset": str(args.csv) if args.csv is not None else DATASET_URL,
        "dataset_sha256": sha256(data).hexdigest(),
        "observed_rows": len(observations),
        "prophet_version": prophet_version,
        "horizon_days": HORIZON,
        "folds": folds,
        "pooled_mae": pooled_mae,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
