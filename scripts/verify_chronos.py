# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["chronos-forecasting==2.3.2", "torch==2.13.0"]
# ///
"""Check pinned Chronos-2 Small forecasts against its upstream CPU pipeline."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from benchmark_forecasting import MODELS, chronos_predict
from forecast_assets import PROJECT, digest
from chronos import Chronos2Pipeline
import numpy as np
import torch


def run_forge(*arguments):
    return subprocess.run(["forge", "--offline", "march_ml.hf", *arguments],
                          cwd=PROJECT, text=True, capture_output=True)


def safe_call(*arguments):
    result = run_forge(*arguments)
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    return result.stdout.splitlines()[-1]


def verify(cache):
    model_id, revision, config_hash, weights_hash = MODELS["chronos-2-small"]
    args = (model_id, "--cache-dir", str(cache))
    snapshot = Path(safe_call(*args, "--fetch-only"))
    if snapshot != cache / model_id / revision / "safetensors":
        raise ValueError(f"Forge returned an unexpected Chronos snapshot {snapshot}")
    for file, want in (("config.json", config_hash), ("model.safetensors", weights_hash)):
        if digest(snapshot / file) != want:
            raise ValueError(f"Incorrect reference checkpoint file {file}")
    torch.set_num_threads(1)
    model = Chronos2Pipeline.from_pretrained(str(snapshot), device_map="cpu", local_files_only=True)
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / "input.json"
        index = np.arange(49)
        target = (77 + index * .07 + 12 * np.sin(index / 3)).tolist()
        target[17:33] = [None] * 16
        past = (np.arange(len(target)) / 5 + 2).tolist()
        future = (np.arange(23) / 5 + 49 / 5 + 2).tolist()
        future[:3] = [None] * 3
        long_index = np.arange(8197)
        long_target = (2400 + 23 * np.sin(long_index / 11) + 240 * np.sin(long_index / 31)).tolist()
        maximum_covariates = [
            {"past": (np.arange(len(target)) % (i + 2)).tolist(),
             "future": (np.arange(len(target), len(target) + 23) % (i + 2)).tolist()}
            for i in range(7)
        ]
        cases = [
            ("left padding and missing patch", target, 7, []),
            ("known future input", target, 23, [{"past": past, "future": future}]),
            ("seven covariates", target, 23, maximum_covariates),
            ("constant history", [42.0] * 16, 1, []),
            ("context cap and maximum horizon", long_target, 1024, []),
        ]
        for name, history, horizon, covariates in cases:
            fixture.write_text(json.dumps({"history": history, "horizon": horizon,
                                           "covariates": covariates}), encoding="utf-8")
            result = json.loads(safe_call(*args, "--input-json", str(fixture)))
            if result["quantiles"] != [0.1, 0.5, 0.9]:
                raise ValueError("Forge forecast returned unexpected quantile levels")
            got = np.asarray(result["forecast"])
            if got.shape != (horizon, 3) or not np.isfinite(got).all():
                raise ValueError(f"Expected a finite {horizon} by 3 forecast for {name}")
            known = None
            if covariates:
                known = np.asarray([row["past"] + row["future"] for row in covariates], dtype=np.float32)
            with torch.inference_mode():
                expected = chronos_predict(model, np.asarray(history, dtype=np.float32), horizon, known)
            np.testing.assert_allclose(got, expected, atol=1e-3, rtol=1e-5, err_msg=name)
            print(f"{name}: matched {horizon} forecast steps (max absolute error "
                  f"{np.max(np.abs(got - expected)):.3g})", flush=True)
        for request, expected_error in (
            ('{"history":[1,2],"horizon":0}', "horizon"),
            ('{"history":[null,null],"horizon":1}', "history"),
            ('{"history":[1,2],"horizon":1,"covariates":[{"past":[3],"future":[4]}]}', "aligned"),
        ):
            fixture.write_text(request, encoding="utf-8")
            invalid = run_forge(*args, "--input-json", str(fixture))
            if invalid.returncode == 0 or expected_error not in invalid.stderr:
                raise ValueError(f"Forge accepted an invalid Chronos input: {request}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / ".models/hf")
    args = parser.parse_args()
    verify(args.cache_dir.resolve())
