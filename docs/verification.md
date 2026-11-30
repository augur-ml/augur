# Verification

## Reference checks

Run the full model suite explicitly with Python 3.11+, `uv`, Forge,
Rust 1.89 or later, and `llama-server` available:

```sh
python3 scripts/verify_models.py --llama-server /path/to/llama-server
```

The suite uses revision-pinned downloads, verifies each asset's SHA-256, and
runs CPU reference checks for nine SafeTensors checkpoints and both Qwen2.5
GGUF variants. It uses `.models/` by default, with E5 and ViT cached under `.models/hf/`.
Pass `--models-dir` to reuse a different checkpoint cache. `forge test`
continues to run the small, checkpoint-free tests.

The **Model verification** workflow runs this suite on macOS with Accelerate
and Linux ARM64 with OpenBLAS. It runs on manual dispatch with one input, a
March ref with native dependency support and the Linux ARM64 allocator fix.
Forge fetches `blas`, `tensor-cpu` and `image-codec` from the registry at the
versions in `forge.lock`. The workflow uses the pinned
[llama.cpp b12734 reference](https://github.com/ggml-org/llama.cpp/releases/tag/b12734).

## Individual checks

The reference scripts require the downloaded checkpoints. The embedding checks
compare token IDs and all 384 embedding values with Transformers/PyTorch. The
SafeTensors decoder checks compare prompt IDs, generated IDs, and decoded text
with Transformers/PyTorch. The DistilBERT check compares token IDs, logits,
labels, and scores. The reranker check compares passage order and relevance
logits. The GGUF check compares generated IDs and text with a local, CPU-only
`llama-server` process. Where llama.cpp's top two tokens are within 0.05 nats,
its choice depends on the CPU, so a divergence there passes when the March
token is the other of the two; the comparison stops at that token.

```sh
uv run --python 3.11 scripts/verify_minilm.py .models/all-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_minilm.py --bge .models/bge-small-en-v1.5
e5=$(forge augur.hf intfloat/e5-small-v2 --fetch-only)
uv run --python 3.11 scripts/verify_minilm.py --e5-cache .models/hf "$e5"
uv run --python 3.11 scripts/verify_distilbert.py .models/distilbert-sst2
uv run --python 3.11 scripts/verify_reranker.py .models/ms-marco-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_generation.py --qwen3 .models/Qwen3-0.6B
uv run --python 3.11 scripts/verify_generation.py .models/Qwen2.5-0.5B-Instruct
uv run --python 3.11 scripts/verify_generation.py --smollm2 .models/SmolLM2-135M-Instruct
scripts/fetch_qwen_gguf.sh q8_0
python3 scripts/verify_gguf.py "$(command -v llama-server)" .models/Qwen2.5-0.5B-Instruct-GGUF
```

## Check a release from a clean consumer

Verify a tagged release in an isolated consumer with Python 3.11 or later.
The check resolves Augur from Git and its dependencies from the registry, builds the consumer online and
offline from its lockfile, and checks the tokenizer output and embedding:

```sh
python3 scripts/verify_consumer.py https://github.com/augur-ml/augur.git v0.2.1 \
  .models/all-MiniLM-L6-v2
```

The **Release consumer** GitHub Actions workflow runs the same check on macOS
and Ubuntu. Dispatch it with the package tag and a March toolchain ref that
includes native dependency support.
