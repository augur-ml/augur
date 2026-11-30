"""Pinned data files shared by the native and upstream forecast replays."""

import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"
FORETEC = f"{HUB}/datasets/ujohn33/foretec-energy-bench/resolve/15e35069b30e7cb25ffc7ac4978abe7a09500bec"
PAGEVIEWS = (
    "https://raw.githubusercontent.com/meta/prophet/f57c4e13a29d18f927f2516f04990a3540711694"
    "/examples/example_wp_log_peyton_manning.csv"
)
FORECAST_DATASETS = {
    "example_wp_log_peyton_manning.csv": (PAGEVIEWS, "6b1383a6f458e317c5da0488abaf2cadccd7e80c84c7a543d084e1159d5bfa56"),
    "foretec/actuals.parquet": (f"{FORETEC}/actuals/actuals.parquet", "ee33894788b02dcbd7ae2bce07b86db458ef0adad8f4e4c57f1a9dcac2bfdffa"),
    "foretec/live.parquet": (f"{FORETEC}/forecasts/live.parquet", "d9cbabb7068c25d9958d4e0c7c857369d6040b75f2f1072be7bc1783d2b04c38"),
}

def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cache_assets(cache, fetch, assets):
    for name, (url, expected) in assets.items():
        path = cache / name
        if path.is_file() and digest(path) == expected:
            continue
        if not fetch:
            raise ValueError(f"Missing or corrupt pinned asset {path}. Run once with --fetch.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            download = Path(directory) / path.name
            with urlopen(url, timeout=60) as response, download.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if digest(download) != expected:
                raise ValueError(f"Checksum mismatch for {url}")
            download.replace(path)
