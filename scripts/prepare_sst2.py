# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["pyarrow==22.0.0"]
# ///
"""Prepare the pinned, balanced SST-2 training subset and full validation split."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SOURCE = f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{REVISION}/data"
DIGESTS = {
    "train": "c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09",
    "validation": "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529",
}


def check_digest(path, expected):
    with path.open("rb") as source:
        actual = file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}; expected {expected}")


def pinned_parquet(directory, split):
    filename = f"{split}-00000-of-00001.parquet"
    path = directory / filename
    expected = DIGESTS[split]
    if path.exists():
        check_digest(path, expected)
        return path

    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with urlopen(f"{SOURCE}/{filename}?download=true", timeout=60) as source, staged.open("wb") as output:
            shutil.copyfileobj(source, output)
        check_digest(staged, expected)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def normalize_rows(rows):
    records = []
    seen = set()
    for row in rows:
        index, sentence, label = row["idx"], row["sentence"], row["label"]
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError(f"invalid or duplicate SST-2 index {index!r}")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"invalid SST-2 label for index {index}: {label!r}")
        if not isinstance(sentence, str):
            raise ValueError(f"invalid SST-2 sentence for index {index}")
        seen.add(index)
        records.append({"id": index, "sentence": sentence, "label": label})
    if not records:
        raise ValueError("SST-2 split must contain at least one row")
    return records


def training_subset(records, per_label=256):
    ordered = sorted(records, key=lambda row: sha256(f"march-sst2-v1:{row['id']}".encode()).digest())
    counts = [0, 0]
    selected = []
    for row in ordered:
        label = row["label"]
        if counts[label] < per_label:
            selected.append(row)
            counts[label] += 1
        if counts == [per_label, per_label]:
            return selected
    raise ValueError(f"SST-2 training split needs at least {per_label} rows per label")


def write_jsonl(path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as output:
        staged = Path(output.name)
        try:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            output.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    from pyarrow.parquet import read_table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path(".models/sst2"))
    args = parser.parse_args()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    paths = {split: pinned_parquet(directory, split) for split in DIGESTS}
    rows = {
        split: normalize_rows(read_table(path, columns=["idx", "sentence", "label"]).to_pylist())
        for split, path in paths.items()
    }
    rows["train"] = training_subset(rows["train"])
    for split, records in rows.items():
        path = directory / f"{split}.jsonl"
        write_jsonl(path, records)
        print(f"{path}: {len(records)} rows")


if __name__ == "__main__":
    main()
