# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["pyarrow==24.0.0"]
# ///
"""Prepare and optionally verify the two pinned forecasting datasets through native Forge."""

import argparse
from collections import defaultdict
import csv
from datetime import date, datetime, time, timezone
import json
import math
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

from forecast_assets import FORECAST_DATASETS, PROJECT, cache_assets


BASELINES = ["last_value", "seasonal_naive", "exponential_smoothing", "additive"]
CHRONOS = "chronos-2-small"
GRID = "grid_operator"
DAY = 86400
QUARTER = 900


def unix_seconds(value):
    return int(value.replace(tzinfo=value.tzinfo or timezone.utc).timestamp())


def observation(at, value, duration):
    # The pinned actuals have no publication timestamp. Use interval end as availability.
    return {"at": at, "available_at": at + duration, "value": value}


def pageviews(cache):
    with (cache / "example_wp_log_peyton_manning.csv").open(newline="", encoding="utf-8-sig") as source:
        observations = [
            observation(unix_seconds(datetime.fromisoformat(row["ds"])), float(row["y"]), DAY)
            for row in csv.DictReader(source)
        ]
    last = max(row["at"] for row in observations)
    horizon = 14
    origins = [{"cutoff": last + (1 - offset * horizon) * DAY} for offset in range(12, 0, -1)]
    return {
        "step_seconds": DAY, "horizon": horizon, "origins": origins,
        "observations": observations, "models": [*BASELINES, CHRONOS],
    }


def electricity(cache):
    import pyarrow.parquet as parquet

    zone = [("zone", "==", "FR"), ("target", "==", "load")]
    actual_rows = parquet.read_table(cache / "foretec/actuals.parquet",
                                     columns=["delivery_utc", "value"], filters=zone).to_pylist()
    actuals = {
        unix_seconds(row["delivery_utc"]): row["value"] for row in actual_rows
        if math.isfinite(row["value"])
    }
    forecast_rows = parquet.read_table(
        cache / "foretec/live.parquet",
        columns=["issue_date", "delivery_utc", "point"], filters=[*zone, ("model", "==", "tso_cutoff")],
    ).to_pylist()
    by_issue = defaultdict(list)
    vintages = []
    origins = []
    for row in forecast_rows:
        by_issue[row["issue_date"]].append((unix_seconds(row["delivery_utc"]), row["point"]))
    for issued_day, rows in sorted(by_issue.items()):
        cutoff = unix_seconds(datetime.combine(date.fromisoformat(issued_day), time(11, 30),
                                                tzinfo=ZoneInfo("Europe/Paris")))
        ordered = sorted(rows)
        start = ordered[0][0]
        if [at for at, _ in ordered] != list(range(start, start + 96 * QUARTER, QUARTER)):
            raise ValueError(f"Expected a complete 96-quarter delivery day for {issued_day}")
        vintages.extend({"name": GRID, "at": at, "issued_at": cutoff, "value": value} for at, value in ordered)
        # Match the target dates and scoring mask of the prior electricity benchmark.
        if all(at in actuals and at - 7 * DAY in actuals for at, _ in ordered):
            origins.append({"cutoff": cutoff, "start": start})
    return {
        "step_seconds": QUARTER, "horizon": 96, "origins": origins, "covariates": vintages,
        "include_gap_covariates": False,
        "observations": [observation(at, actual, QUARTER) for at, actual in sorted(actuals.items())],
        "models": [*BASELINES, CHRONOS, f"{CHRONOS}-with-covariates", f"external:{GRID}", f"bias:{GRID}"],
    }


def verify_report(name, report):
    expected = {
        "pageviews": (12, 167, {
            "seasonal_naive": (0.36870253, 1e-8),
            "additive": (0.42595957, 1e-8),
            CHRONOS: (0.33041, 0.0002),
        }),
        "electricity": (7, 672, {
            "seasonal_naive": (945.6767, 0.001),
            CHRONOS: (699.287, 0.1),
            f"{CHRONOS}-with-covariates": (697.314, 0.1),
            f"external:{GRID}": (617.325, 0.001),
            f"bias:{GRID}": (670.428, 0.002),
        }),
    }
    origins, scored, scores = expected[name]
    models = {row["model"]: row for row in report["models"]}
    wanted_models = set(BASELINES + [CHRONOS])
    if name == "electricity":
        wanted_models.update([f"{CHRONOS}-with-covariates", f"external:{GRID}", f"bias:{GRID}"])
    if models.keys() != wanted_models or len(report["models"]) != len(models):
        raise ValueError(f"{name}: expected exactly {sorted(wanted_models)}")
    if len(report["origins"]) != origins:
        raise ValueError(f"{name}: expected {origins} aligned forecast origins")
    leads = list(range(1, report["horizon"] + 1))
    for model, result in models.items():
        if result["scored"] != scored or [row["lead"] for row in result["by_lead"]] != leads:
            raise ValueError(f"{name}: {model} scored the wrong target set")
        if [fold["cutoff"] for fold in result["folds"]] != [row["cutoff"] for row in report["origins"]]:
            raise ValueError(f"{name}: {model} scored the wrong cutoffs")
        if not all(row["cpu_ms"] >= 0 for row in result["folds"]):
            raise ValueError(f"{name}: {model} is missing CPU timing")
    for model, (want, atol) in scores.items():
        if not math.isclose(models[model]["mae"], want, abs_tol=atol, rel_tol=0):
            raise ValueError(f"{name}: unexpected {model} MAE {models[model]['mae']:.8f}")
    for model in models:
        if model.startswith(CHRONOS):
            result = models[model]
            if result["probabilistic_scored"] != scored or not 0 <= result["coverage_80"] <= 1:
                raise ValueError(f"{name}: {model} needs valid interval scores")
    if name == "electricity":
        raw = [fold["mae"] for fold in models[f"external:{GRID}"]["folds"]]
        bias = [fold["mae"] for fold in models[f"bias:{GRID}"]["folds"]]
        if raw[:3] != bias[:3] or raw[3:] == bias[3:]:
            raise ValueError("The grid bias must warm up from errors on earlier folds")
    print(f"{name}: {origins} origins, {scored} targets", flush=True)
    for model, result in models.items():
        print(f"  {model}: MAE {result['mae']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / ".models/forecast")
    parser.add_argument("--model-cache", type=Path, default=PROJECT / ".models/hf")
    parser.add_argument("--output", type=Path, default=PROJECT / ".models/forecast/replay")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned data files")
    parser.add_argument("--verify", action="store_true", help="Run Forge offline and check both benchmark reports")
    args = parser.parse_args()

    cache_assets(args.cache_dir, args.fetch, FORECAST_DATASETS)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, prepare in (("pageviews", pageviews), ("electricity", electricity)):
        path = output / f"{name}.json"
        path.write_text(json.dumps(prepare(args.cache_dir), allow_nan=False) + "\n", encoding="utf-8")
        if args.verify:
            command = ["forge", "--offline", "march_ml.forecast", "backtest", str(path),
                       "--cache-dir", str(args.model_cache.resolve())]
            text = subprocess.check_output(command, cwd=PROJECT, text=True)
            verify_report(name, json.loads(text))
            (output / f"{name}-report.json").write_text(text, encoding="utf-8")
        else:
            print(path)


if __name__ == "__main__":
    main()
