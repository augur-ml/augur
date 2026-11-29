"""Compare the March GGUF decoder against a local llama.cpp CPU reference."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def check_checkpoint(server, command, project, weights, tokenizer):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
        [
            str(server), "--model", str(weights), "--host", "127.0.0.1", "--port",
            str(port), "--device", "none", "--gpu-layers", "0", "--threads", "2",
            "--ctx-size", "2048", "--parallel", "1",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    ) as reference:
        try:
            for _ in range(120):
                if reference.poll() is not None:
                    break
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("llama-server did not become ready")
            if reference.poll() is not None:
                log.seek(0)
                raise RuntimeError(log.read())

            for prompt in ("What is two plus two?", "Name three colors."):
                limit = 8
                completed = subprocess.run(
                    [*command, "--gguf", str(weights), str(tokenizer), prompt, str(limit)],
                    cwd=project,
                    capture_output=True,
                    text=True,
                )
                if completed.returncode:
                    raise RuntimeError(completed.stdout + completed.stderr)
                got = json.loads(completed.stdout.splitlines()[-1])
                payload = {
                    "prompt": got["prompt_ids"],
                    "n_predict": limit,
                    "temperature": 0,
                    "return_tokens": True,
                    "cache_prompt": False,
                }
                request = Request(
                    base + "/completion",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=60) as response:
                    expected = json.load(response)
                reference_tokens = expected["tokens"]
                if reference_tokens and reference_tokens[-1] in (151643, 151645):
                    reference_tokens = reference_tokens[:-1]
                assert got["token_ids"] == reference_tokens, (prompt, got["token_ids"], reference_tokens)
                assert got["text"] == expected["content"], (prompt, got["text"], expected["content"])
                print(f"{weights.name}, {prompt!r}: {len(got['token_ids'])} matching generated IDs")
        finally:
            if reference.poll() is None:
                reference.terminate()
                try:
                    reference.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    reference.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="Path to a llama-server executable")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--binary", type=Path, help="Use a precompiled generate example")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    command = (
        [str(args.binary.resolve())]
        if args.binary
        else ["forge", "run", "--compiled", "examples/generate.march", "--"]
    )
    model_dir = args.model_dir.resolve()
    for quantization in ("q4_0", "q8_0"):
        weights = model_dir / f"qwen2.5-0.5b-instruct-{quantization}.gguf"
        check_checkpoint(args.server.resolve(), command, project, weights, model_dir / "tokenizer.json")


if __name__ == "__main__":
    main()
