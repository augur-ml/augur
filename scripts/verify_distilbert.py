# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1", "transformers==4.57.3", "safetensors>=0.4.3"]
# ///
"""Compare March's SST-2 classifier with Transformers on the same checkpoint."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--binary", type=Path, help="Use a precompiled classify example")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    project = Path(__file__).resolve().parent.parent
    command = (
        [str(args.binary.resolve())]
        if args.binary
        else ["forge", "run", "--compiled", "examples/classify.march", "--"]
    )
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager"
    ).eval()
    cases = {
        "positive": "I loved this movie. The acting was wonderful.",
        "negative": "This movie was dreadful and a complete waste of time.",
        "unicode": "I LOVED the café scene! 中文",
        "empty": "",
        "truncation": "This film is wonderful. " * 160,
    }
    with torch.inference_mode():
        for name, text in cases.items():
            inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
            reference = model(**inputs).logits[0]
            label = reference.argmax().item()
            score = reference.softmax(dim=0)[label].item()
            completed = subprocess.run(
                [*command, str(model_dir), text],
                cwd=project,
                capture_output=True,
                text=True,
            )
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            actual = json.loads(completed.stdout.splitlines()[-1])
            ids = inputs["input_ids"][0].tolist()
            assert actual["token_ids"] == ids, name
            logits = torch.tensor(actual["logits"], dtype=reference.dtype)
            torch.testing.assert_close(logits, reference, rtol=0, atol=2e-5, msg=name)
            assert actual["label"] == model.config.id2label[label], name
            assert abs(actual["score"] - score) < 2e-6, (name, actual["score"], score)
            error = (logits - reference).abs().max().item()
            print(f"{name}: {len(ids)} tokens, {actual['label']} {score:.6f}, logit error {error:.3g}")


if __name__ == "__main__":
    main()
