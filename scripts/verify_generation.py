# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1", "transformers==4.57.3", "safetensors>=0.4.3"]
# ///
"""Compare greedy, cached March generation with Hugging Face on CPU."""

import argparse
import gc
import json
from pathlib import Path
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def reference_generations(model_dir, limit, template_args):
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    eos = model.generation_config.eos_token_id
    stop_tokens = [eos] if isinstance(eos, int) else eos
    prompts = ["What is two plus two?", "Name three colors."]
    expected = []
    with torch.inference_mode():
        for prompt in prompts:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                **template_args,
            )
            reference = model(input_ids=ids, use_cache=True)
            tokens = []
            for i in range(limit):
                token = reference.logits[:, -1, :].argmax(dim=-1).item()
                if token in stop_tokens:
                    break
                tokens.append(token)
                if i + 1 < limit:
                    reference = model(
                        input_ids=torch.tensor([[token]]),
                        past_key_values=reference.past_key_values,
                        use_cache=True,
                    )
            reference_text = tokenizer.decode(tokens, skip_special_tokens=True)
            expected.append((prompt, ids[0].tolist(), tokens, reference_text))
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--smollm2", action="store_true", help="Check SmolLM2-135M-Instruct")
    family.add_argument("--qwen3", action="store_true", help="Check Qwen3-0.6B in non-thinking mode")
    parser.add_argument("--binary", type=Path, help="Use a precompiled generate example")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    project = Path(__file__).resolve().parent.parent
    command = (
        [str(args.binary.resolve())]
        if args.binary
        else ["forge", "run", "--compiled", "examples/generate.march", "--"]
    )
    march_args = ["--qwen3"] if args.qwen3 else ["--smollm2"] if args.smollm2 else []
    template_args = {"enable_thinking": False} if args.qwen3 else {}
    limit = 8
    expected = reference_generations(model_dir, limit, template_args)
    # Drop the PyTorch model and its cache before March loads the checkpoint.
    gc.collect()
    for prompt, ids, tokens, reference_text in expected:
        completed = subprocess.run(
            [*command, *march_args, str(model_dir), prompt, str(limit)],
            cwd=project,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        got = json.loads(completed.stdout.splitlines()[-1])
        assert got["prompt_ids"] == ids, (prompt, got["prompt_ids"])
        assert got["token_ids"] == tokens, (prompt, tokens, got["token_ids"])
        assert got["text"] == reference_text, (prompt, reference_text, got["text"])
        print(f"{prompt!r}: {len(tokens)} matching generated IDs, {reference_text!r}")


if __name__ == "__main__":
    main()
