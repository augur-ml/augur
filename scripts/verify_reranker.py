# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1", "transformers==4.57.3", "safetensors>=0.4.3"]
# ///
"""Compare March's MS MARCO reranker with Transformers on the same checkpoint."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--binary", type=Path, help="Use a precompiled rerank example")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    project = Path(__file__).resolve().parent.parent
    command = (
        [str(args.binary.resolve())]
        if args.binary
        else ["forge", "run", "--compiled", "examples/rerank.march", "--"]
    )
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager"
    ).eval()
    cases = {
        "ties": (
            "What is the capital of France?",
            [
                "Berlin is the capital of Germany.",
                "Paris is the capital of France.",
                "Clouds are made of water droplets.",
                "PARIS is the capital of France.",
            ],
        ),
        "unicode and empty": (
            "What is the capital of Québec?",
            ["", "Québec City is the capital of Québec.", "Montréal is a city in Québec."],
        ),
        "truncation": (
            "Which animal purrs?",
            [
                "Cats purr when they're content. " + "A cat is a small mammal. " * 100,
                "Dogs bark.",
            ],
        ),
    }
    with torch.inference_mode():
        for name, (query, passages) in cases.items():
            expected = []
            token_counts = []
            for passage in passages:
                # Batch the pair explicitly so an empty passage keeps its segment.
                inputs = tokenizer([query], [passage], truncation=True, max_length=512, return_tensors="pt")
                token_counts.append(inputs["input_ids"].shape[1])
                expected.append((passage, model(**inputs).logits.item()))
            expected.sort(key=lambda row: row[1], reverse=True)
            completed = subprocess.run(
                [*command, str(model_dir), query, *passages],
                cwd=project,
                capture_output=True,
                text=True,
            )
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            got = json.loads(completed.stdout.splitlines()[-1])
            assert [row["passage"] for row in got] == [passage for passage, _ in expected], name
            assert all(math.isfinite(row["score"]) for row in got), name
            error = max(abs(row["score"] - score) for row, (_, score) in zip(got, expected, strict=True))
            assert error < 4e-5, (name, error)
            print(f"{name}: {len(got)} matching ranks, up to {max(token_counts)} tokens, logit error {error:.3g}")


if __name__ == "__main__":
    main()
