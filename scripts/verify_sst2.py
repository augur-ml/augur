# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1", "transformers==4.57.3", "safetensors>=0.4.3"]
# ///
"""Run the opt-in March SST-2 example and compare the first update with PyTorch."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


PROJECT = Path(__file__).resolve().parent.parent
SETTINGS = {
    "steps": 200,
    "learning_rate": 0.5,
    "embedding_width": 384,
    "training_rows": 512,
    "validation_rows": 872,
}


def read_rows(path):
    with path.open(encoding="utf-8") as data:
        return [json.loads(line) for line in data]


def run_example(model_dir, train_file, validation_file, distilbert):
    completed = subprocess.run(
        [
            "forge", "run", "--compiled", "examples/train_minilm_head.march", "--",
            str(model_dir), str(train_file), str(validation_file),
            "--distilbert", str(distilbert), "--trace-first-step",
        ],
        cwd=PROJECT, capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    return json.loads(completed.stdout.splitlines()[-1])


def verify_metrics(report, train_rows, validation_rows):
    if report["settings"] != SETTINGS:
        raise ValueError(f"unexpected March training settings {report['settings']}")
    if Counter(row["label"] for row in train_rows) != {0: 256, 1: 256} or len(validation_rows) != 872:
        raise ValueError("expected 256 training examples per class and 872 validation examples")

    initial, final = report["initial_training_loss"], report["final_training_loss"]
    if not (math.isfinite(initial) and 0.0 <= final < initial):
        raise ValueError(f"training loss did not decrease: {initial} -> {final}")
    for name in ("validation", "distilbert", "majority_baseline"):
        metrics = report[name]
        for field in ("accuracy", "macro_f1"):
            if not 0.0 <= metrics[field] <= 1.0:
                raise ValueError(f"invalid {name} {field}: {metrics[field]}")
        if name != "majority_baseline" and not (math.isfinite(metrics["loss"]) and metrics["loss"] >= 0):
            raise ValueError(f"invalid {name} loss: {metrics['loss']}")

    baseline = report["majority_baseline"]
    negatives = sum(row["label"] == 0 for row in validation_rows)
    if (
        baseline["label"] != 0
        or not math.isclose(baseline["accuracy"], negatives / len(validation_rows))
        or not math.isclose(baseline["macro_f1"], negatives / (len(validation_rows) + negatives))
    ):
        raise ValueError(f"unexpected majority-class baseline {baseline}")
    if report["validation"]["macro_f1"] <= baseline["macro_f1"]:
        raise ValueError("validation macro F1 did not beat the majority-class baseline")


def torch_first_step(model_dir, train_rows):
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager"
    ).eval()
    embeddings = []
    with torch.no_grad():
        for offset in range(0, len(train_rows), 32):
            batch = [row["sentence"] for row in train_rows[offset:offset + 32]]
            inputs = tokenizer(batch, truncation=True, max_length=256, padding=True, return_tensors="pt")
            hidden = encoder(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            embeddings.append(F.normalize((hidden * mask).sum(dim=1) / mask.sum(dim=1), dim=1))
    features = torch.cat(embeddings)
    target = torch.tensor([row["label"] for row in train_rows], dtype=torch.long)
    weight = torch.zeros((2, SETTINGS["embedding_width"]), requires_grad=True)
    bias = torch.zeros(2, requires_grad=True)
    optimizer = torch.optim.SGD((weight, bias), lr=SETTINGS["learning_rate"])
    loss = F.cross_entropy(F.linear(features, weight, bias), target)
    loss.backward()
    optimizer.step()
    return loss.item(), weight.detach().flatten(), bias.detach()


def verify_first_step(report, expected):
    initial_loss, weight, bias = expected
    if not math.isclose(report["initial_training_loss"], initial_loss, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"March initial loss differs from PyTorch ({initial_loss})")
    step = report.pop("first_step")
    errors = {"initial_loss_abs_error": abs(report["initial_training_loss"] - initial_loss)}
    for name, reference in (("weight", weight), ("bias", bias)):
        actual = torch.tensor(step[name], dtype=torch.float32)
        torch.testing.assert_close(actual, reference, atol=3e-7, rtol=0.0, msg=f"first SGD step {name}")
        errors[f"{name}_max_abs_error"] = (actual - reference).abs().max().item()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / ".models/sst2")
    parser.add_argument("--minilm", type=Path, default=PROJECT / ".models/all-MiniLM-L6-v2")
    parser.add_argument("--distilbert", type=Path, default=PROJECT / ".models/distilbert-sst2")
    args = parser.parse_args()
    train_file = args.data_dir.resolve() / "train.jsonl"
    validation_file = args.data_dir.resolve() / "validation.jsonl"
    train_rows = read_rows(train_file)
    validation_rows = read_rows(validation_file)
    minilm = args.minilm.resolve()
    report = run_example(minilm, train_file, validation_file, args.distilbert.resolve())
    verify_metrics(report, train_rows, validation_rows)
    report["pytorch_first_step"] = verify_first_step(report, torch_first_step(minilm, train_rows))
    report["validation_minus_distilbert"] = {
        name: report["validation"][name] - report["distilbert"][name]
        for name in ("loss", "accuracy", "macro_f1")
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
