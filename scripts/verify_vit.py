"""Compare the public March ViT classifier with the pinned Candle CPU model."""

import argparse
import json
import math
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT / "scripts" / "candle_vit"
MODEL = "google/vit-base-patch16-224"
REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
CLASS_COUNT = 1000
LOGIT_ATOL = 3e-4
SCORE_ATOL = 1e-5
FIXTURES = [REFERENCE / "fixtures" / name for name in ("stripes.png", "waves.jpg")]


def command_json(command):
    completed = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"{command[0]} exited with {completed.returncode}\n"
                           f"{completed.stdout}{completed.stderr}")
    lines = completed.stdout.splitlines()
    if not lines:
        raise ValueError(f"{command[0]} returned no JSON")
    return json.loads(lines[-1])


def check_logits(logits, image, implementation):
    if len(logits) != CLASS_COUNT or not all(math.isfinite(value) for value in logits):
        raise ValueError(f"{image.name} needs {CLASS_COUNT} finite {implementation} logits")


def compare(image, reference, actual, labels):
    logits = actual["logits"]
    check_logits(reference, image, "Candle")
    check_logits(logits, image, "March")
    logit_error, worst_id = max(
        (abs(got - want), i) for i, (got, want) in enumerate(zip(logits, reference, strict=True))
    )
    if logit_error > LOGIT_ATOL:
        raise ValueError(f"{image.name} logit {worst_id} differs by {logit_error:.6g} "
                         f"(tolerance {LOGIT_ATOL})")

    top_ids = sorted(range(CLASS_COUNT), key=lambda i: (-reference[i], i))[:5]
    expected = [(i, labels[str(i)]) for i in top_ids]
    predictions = actual["predictions"]
    ranked = [(row["id"], row["label"]) for row in predictions]
    if ranked != expected:
        raise ValueError(f"{image.name} top five differ\nMarch {ranked}\nCandle {expected}")

    peak = reference[top_ids[0]]
    weights = [math.exp(value - peak) for value in reference]
    total = math.fsum(weights)
    scores = [row["score"] for row in predictions]
    if not all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in scores):
        raise ValueError(f"{image.name} returned an invalid probability")
    score_error = max(abs(score - weights[i] / total)
                      for i, score in zip(top_ids, scores, strict=True))
    if score_error > SCORE_ATOL:
        raise ValueError(f"{image.name} top-five probability differs by {score_error:.6g} "
                         f"(tolerance {SCORE_ATOL})")
    print(f"{image.name} matched all {CLASS_COUNT} logits and five ranks "
          f"(max logit error {logit_error:.3g}, max probability error {score_error:.3g})",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / ".models" / "hf",
                        help="Root of the populated March Hub cache")
    parser.add_argument("--reference-binary", type=Path, help="Use a prebuilt Candle reference")
    args = parser.parse_args()

    cache = args.cache_dir.resolve()
    snapshot = cache / MODEL / REVISION / "safetensors"
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (snapshot / name).is_file():
            parser.error(f"Missing pinned checkpoint asset {snapshot / name}")
    labels = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["id2label"]
    reference_command = (
        [str(args.reference_binary.resolve())]
        if args.reference_binary
        else [
            "cargo", "run", "--locked", "--quiet", "--release",
            "--manifest-path", str(REFERENCE / "Cargo.toml"),
            "--target-dir", str(PROJECT / ".march" / "verify_vit" / "cargo-target"), "--",
        ]
    )
    references = command_json([*reference_command, str(snapshot), *map(str, FIXTURES)])
    for image, reference in zip(FIXTURES, references, strict=True):
        actual = command_json([
            "forge", "--offline", "march_ml.hf", MODEL, str(image), "--cache-dir", str(cache),
        ])
        compare(image, reference, actual, labels)


if __name__ == "__main__":
    main()
