# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1", "transformers==4.57.3", "safetensors>=0.4.3"]
# ///
"""Compare March embeddings against local Hugging Face weights on CPU."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    model_flags = parser.add_mutually_exclusive_group()
    model_flags.add_argument("--bge", action="store_true", help="Verify BGE small instead of MiniLM")
    model_flags.add_argument("--e5-cache", type=Path, help="Verify E5-small-v2 through the offline Forge task")
    parser.add_argument("--binary", type=Path, help="Use a precompiled embed example")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    project = Path(__file__).resolve().parent.parent
    e5 = args.e5_cache is not None
    if e5:
        if args.binary:
            parser.error("--e5-cache uses the Forge task and cannot be combined with --binary")
        command = ["forge", "--offline", "march_ml.hf", "intfloat/e5-small-v2",
                   "--cache-dir", str(args.e5_cache.resolve())]
    else:
        command = (
            [str(args.binary.resolve())]
            if args.binary
            else ["forge", "run", "--compiled", "examples/embed.march", "--"]
        )
        if args.bge:
            command.append("--bge")
        command.append(str(model_dir))
    max_length = 512 if args.bge or e5 else 256
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager"
    ).eval()
    torch.set_num_threads(1)
    cases = {
        "english": "This is an example sentence.",
        "unicode": "Héllo, WÖRLD! 中文 café",
        "empty": "",
        "truncation": "March and the CPU " * 150,
    }
    if e5:
        cases = {
            "query": "query: where is the Eiffel Tower located?",
            "matching_passage": "passage: The Eiffel Tower is in Paris, France.",
            "unrelated_passage": "passage: A glacier forms when snow accumulates over many years.",
            "unicode": "query: café near the Musée d’Orsay",
            "truncation": "passage: " + "March and the CPU " * 150,
        }
    embeddings = {}
    with torch.inference_mode():
        for name, text in cases.items():
            inputs = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            wanted_ids = inputs["input_ids"][0].tolist()
            hidden = model(**inputs).last_hidden_state
            pooled = hidden[:, 0] if args.bge else hidden.mean(dim=1)
            expected = F.normalize(pooled, dim=1)[0]
            completed = subprocess.run(
                [*command, text],
                cwd=project,
                capture_output=True,
                text=True,
            )
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            got = json.loads(completed.stdout if e5 else completed.stdout.splitlines()[-1])
            assert got["token_ids"] == wanted_ids, name
            if name == "truncation":
                assert len(wanted_ids) == max_length, name
            actual = torch.tensor(got["embedding"], dtype=torch.float32)
            assert actual.shape == (384,) and actual.isfinite().all(), name
            error = (expected - actual).abs().max().item()
            cosine = F.cosine_similarity(expected, actual, dim=0).item()
            assert error < 5e-5 and cosine > 0.999999, (name, error, cosine)
            if e5:
                embeddings[name] = actual
            print(f"{name}: {len(wanted_ids)} tokens, max abs {error:.3g}, cosine {cosine:.8f}")
    if e5:
        query = embeddings["query"]
        matching = torch.dot(query, embeddings["matching_passage"]).item()
        unrelated = torch.dot(query, embeddings["unrelated_passage"]).item()
        assert matching > unrelated, (matching, unrelated)
        print(f"E5 retrieval: matching passage {matching:.6f}, unrelated passage {unrelated:.6f}")


if __name__ == "__main__":
    main()
