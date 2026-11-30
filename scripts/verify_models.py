"""Fetch and verify the pinned March ML checkpoints using CPU references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT / "scripts"

CHECKPOINTS = (
    (
        "all-MiniLM-L6-v2", "fetch_minilm.sh",
        ("verify_minilm.py",),
    ),
    (
        "bge-small-en-v1.5", "fetch_bge.sh",
        ("verify_minilm.py", "--bge"),
    ),
    (
        "e5-small-v2", None,
        ("verify_minilm.py",),
    ),
    (
        "distilbert-sst2", "fetch_distilbert.sh",
        ("verify_distilbert.py",),
    ),
    (
        "ms-marco-MiniLM-L6-v2", "fetch_reranker.sh",
        ("verify_reranker.py",),
    ),
    (
        "Qwen3-0.6B", "fetch_qwen3.sh",
        ("verify_generation.py", "--qwen3"),
    ),
    (
        "Qwen2.5-0.5B-Instruct", "fetch_qwen.sh",
        ("verify_generation.py",),
    ),
    (
        "SmolLM2-135M-Instruct", "fetch_smollm2.sh",
        ("verify_generation.py", "--smollm2"),
    ),
)
GGUF_NAME = "Qwen2.5-0.5B-Instruct-GGUF"
GGUF_VARIANTS = ("q4_0", "q8_0")
VIT_NAME = "vit-base-patch16-224"
CHRONOS_NAME = "chronos-2-small"


def run(*command):
    subprocess.run(command, cwd=PROJECT, check=True)


def check_asset(path, expected):
    with path.open("rb") as weights:
        actual = hashlib.file_digest(weights, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path} has SHA-256 {actual}, expected {expected}. "
            "Move the cached file aside and rerun to fetch the pinned weights."
        )


def catalog_entries():
    result = subprocess.check_output(
        ["forge", "--offline", "march_ml.hf", "--catalog"], cwd=PROJECT, text=True
    )
    entries = json.loads(result)
    snapshots = {(entry["legacy_dir"], entry["variant"]): entry for entry in entries}
    expected = {(name, "safetensors") for name, _, _ in CHECKPOINTS}
    expected.update((name, "safetensors") for name in (VIT_NAME, CHRONOS_NAME))
    expected.update((GGUF_NAME, variant) for variant in GGUF_VARIANTS)
    if snapshots.keys() != expected or len(entries) != len(snapshots):
        raise ValueError("The Hugging Face catalog and reference cases must cover the same snapshots")
    return snapshots


def check_snapshot(directory, entry):
    for asset in entry["assets"]:
        check_asset(directory / asset["name"], asset["sha256"])


def verify_offline_task(directory, entry):
    with tempfile.TemporaryDirectory(prefix="march-hf-offline-") as workspace:
        scratch = Path(workspace)
        cache = scratch / "cache"
        snapshot = cache / entry["id"] / entry["revision"] / entry["variant"]
        snapshot.mkdir(parents=True)
        for asset in entry["assets"]:
            name = asset["name"]
            (snapshot / name).symlink_to(directory / name)
        inputs = scratch / "inputs.json"
        inputs.write_text(json.dumps(["An example sentence.\nAnother line."]), encoding="utf-8")
        output = subprocess.check_output(
            ["forge", "--offline", "march_ml.hf", entry["id"], "--input-json", inputs, "--cache-dir", cache],
            cwd=PROJECT, text=True,
        )
        embedding = json.loads(output).get("embedding", [])
        if len(embedding) != 384:
            raise ValueError("The offline Forge task must return a 384-value MiniLM embedding")
        curl = scratch / "curl"
        curl.write_text("#!/bin/sh\nexit 91\n", encoding="utf-8")
        curl.chmod(0o755)
        env = {**os.environ, "FORGE_OFFLINE": " TrUe ", "PATH": f"{scratch}{os.pathsep}{os.environ['PATH']}"}
        (snapshot / "config.json").unlink()
        missing = subprocess.run(
            ["forge", "march_ml.hf", entry["id"], "--fetch-only", "--cache-dir", cache],
            cwd=PROJECT, env=env, text=True, capture_output=True,
        )
        if missing.returncode == 0 or "config.json (missing)" not in missing.stderr:
            raise ValueError(f"The Forge task must honor FORGE_OFFLINE on a cache miss.\n{missing.stderr}")
        print("Verified offline Forge task discovery, multiline MiniLM inference, and cache miss handling.", flush=True)


def verify(models_dir, llama_server):
    catalog = catalog_entries()
    for name, fetcher, (verifier, *flags) in CHECKPOINTS:
        print(f"== {name} (SafeTensors) ==", flush=True)
        entry = catalog[name, "safetensors"]
        if fetcher is None:
            cache = models_dir / "hf"
            path = subprocess.check_output(
                ["forge", "march_ml.hf", entry["id"], "--fetch-only", "--cache-dir", cache],
                cwd=PROJECT, text=True,
            )
            directory = Path(path.strip())
            flags.extend(["--e5-cache", cache])
        else:
            directory = models_dir / name
            run("sh", SCRIPTS / fetcher, directory)
        check_snapshot(directory, entry)
        run("uv", "run", "--python", "3.11", SCRIPTS / verifier, *flags, directory)
        if name == "all-MiniLM-L6-v2":
            verify_offline_task(directory, entry)

    print(f"== {VIT_NAME} (SafeTensors, Candle reference) ==", flush=True)
    hf_cache = models_dir / "hf"
    vit_entry = catalog[VIT_NAME, "safetensors"]
    run("forge", "march_ml.hf", vit_entry["id"], "--fetch-only", "--cache-dir", hf_cache)
    run(sys.executable, SCRIPTS / "verify_vit.py", "--cache-dir", hf_cache)

    print("== Chronos-2 Small (SafeTensors, upstream CPU reference) ==", flush=True)
    chronos_entry = catalog[CHRONOS_NAME, "safetensors"]
    run("forge", "march_ml.hf", chronos_entry["id"], "--fetch-only", "--cache-dir", hf_cache)
    run("uv", "run", "--python", "3.11", SCRIPTS / "verify_chronos.py", "--cache-dir", hf_cache)

    print("== Qwen2.5-0.5B-Instruct (GGUF Q4_0 and Q8_0) ==", flush=True)
    directory = models_dir / GGUF_NAME
    for quantization in GGUF_VARIANTS:
        run("sh", SCRIPTS / "fetch_qwen_gguf.sh", quantization, directory)
        check_snapshot(directory, catalog[GGUF_NAME, quantization])
    run(sys.executable, SCRIPTS / "verify_gguf.py", llama_server, directory)
    print(f"Verified {len(CHECKPOINTS) + 2} SafeTensors checkpoints and {len(GGUF_VARIANTS)} GGUF files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=PROJECT / ".models", help="Checkpoint cache directory")
    parser.add_argument("--llama-server", type=Path, help="Path to llama-server (defaults to PATH lookup)")
    args = parser.parse_args()
    for tool in ("forge", "uv", "curl", "cargo"):
        if shutil.which(tool) is None:
            parser.error(f"{tool} is required on PATH")
    llama_server = args.llama_server or shutil.which("llama-server")
    if llama_server is None:
        parser.error("llama-server is required for GGUF checks. Pass --llama-server or add it to PATH.")
    llama_server = Path(llama_server).resolve()
    if not llama_server.is_file() or not os.access(llama_server, os.X_OK):
        parser.error(f"{llama_server} is not an executable file")

    try:
        verify(args.models_dir.resolve(), llama_server)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{Path(error.cmd[0]).name} exited with status {error.returncode}\n")


if __name__ == "__main__":
    main()
