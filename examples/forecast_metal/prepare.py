"""Build same-shape Chronos Metal benchmark batches from pinned replay requests."""

import argparse
import json
from pathlib import Path


def replay_request(dataset, origin, history_steps):
    observations = {row["at"]: row for row in dataset["observations"]}
    step = dataset["step_seconds"]
    cutoff = origin["cutoff"]
    delivery = origin.get("start", cutoff)
    past = range(cutoff - history_steps * step, cutoff, step)
    future = range(cutoff, delivery + dataset["horizon"] * step, step)
    history = [
        observations[at]["value"] if at in observations and observations[at]["available_at"] <= cutoff else None
        for at in past
    ]
    covariates = {}
    for row in sorted(dataset.get("covariates", []), key=lambda row: row["issued_at"]):
        values = covariates.setdefault(row["name"], {})
        if row["issued_at"] <= cutoff:
            values[row["at"]] = row["value"]
    return {
        "history": history,
        "horizon": len(future),
        "covariates": [
            {"past": [values.get(at) for at in past],
             "future": [values.get(at) if at >= delivery or dataset.get("include_gap_covariates", True) else None
                        for at in future]}
            for _, values in sorted(covariates.items())
        ],
    }


def mask_case():
    def request(offset):
        history = [None if 16 <= i < 32 else float(i + offset) for i in range(64)]
        past = [None if 16 <= i < 32 else float(i % 11) for i in range(64)]
        return {"history": history, "horizon": 17,
                "covariates": [{"past": past, "future": [None] * 3 + [float(i % 11) for i in range(14)]}]}

    return {"name": "missing-patch/batch-2", "requests": [request(2), request(50)]}


def batch(dataset, name, steps, size):
    origins = dataset["origins"]
    requests = [replay_request(dataset, origins[-1 - i % len(origins)], steps) for i in range(size)]
    return {"name": f"{name}/{steps}/batch-{size}", "requests": requests}


def full_context(dataset, name):
    oldest = min(row["at"] for row in dataset["observations"])
    steps = (dataset["origins"][-1]["cutoff"] - oldest) // dataset["step_seconds"]
    return batch(dataset, name, min(steps, 8192), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=Path, default=Path(__file__).resolve().parents[2] / ".models/forecast/replay")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use only the two-request missing-data fixture")
    args = parser.parse_args()
    cases = [mask_case()]
    if not args.smoke:
        daily = json.loads((args.replays / "pageviews.json").read_text())
        load = json.loads((args.replays / "electricity.json").read_text())
        cases.extend([
            batch(daily, "pageviews", 128, 1),
            batch(daily, "pageviews", 2048, 1),
            batch(daily, "pageviews", 2048, 8),
            batch(daily, "pageviews", 512, 32),
            full_context(daily, "pageviews-full-context"),
            batch(load, "electricity-with-covariate", 2048, 1),
            batch(load, "electricity-with-covariate", 2048, 7),
            full_context(load, "electricity-with-covariate-full-context"),
        ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": cases}, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
