# Models

Every model below runs on the CPU from local files, with no Python. Fetch a
pinned checkpoint with `forge augur.hf MODEL --fetch-only` or the matching
`scripts/fetch_*.sh`, then run its example with `forge run --compiled` from the
repository root.

## The `augur.hf` task

```sh
forge augur.hf --list
forge augur.hf sentence-transformers/all-MiniLM-L6-v2 --fetch-only
forge --offline augur.hf sentence-transformers/all-MiniLM-L6-v2 "An example sentence."
forge augur.hf Qwen/Qwen2.5-0.5B-Instruct-GGUF "Write a greeting." --variant q8_0 --max-tokens 16
```

The task selects the embedding, sentiment, image classification, reranking, or generation loader
from the model ID. It prints inference results as JSON. For a reranker,
give the query followed by one or more passage arguments. `--fetch-only`
prints the verified snapshot directory. GGUF defaults to `q4_0` and also
supports `q8_0`. `--list` shows every supported ID and variant.
Use `--input-json FILE` for text containing newlines. The file holds a JSON
array of input strings in the same order as the task arguments.

Files are pinned by Hugging Face commit and SHA-256. The cache defaults to
`.models/hf/<owner>/<repo>/<commit>/<variant>` in the current directory.
Use `--cache-dir DIR` to share the cache. Online mode uses `curl` to fill
missing entries and replace files with a mismatched checksum. Enable offline
mode with Forge's `--offline` flag or the `FORGE_OFFLINE` environment setting.
An offline run reuses a complete verified snapshot and reports missing or
corrupt files without modifying the cache. The task needs `sha256sum` or
`shasum` in both modes, and `mktemp` for downloads.

In March code, import `HuggingFace` and pass the same repository ID to the
loader:

```march
let result = HuggingFace.load("sentence-transformers/all-MiniLM-L6-v2",
  { cache_dir: ".models/hf", offline: true, variant: None })
```

On success, match `HuggingFace.Embedder`, `HuggingFace.Classifier`,
`HuggingFace.ImageClassifier`, `HuggingFace.PassageReranker`, or `HuggingFace.TextGenerator` to call the
corresponding model API. `HuggingFace.prepare` takes the same arguments and
returns the verified directory. Build callers with the native providers
opted in (see the README) and grant `IO.FileRead`, `IO.FileWrite`, `IO.Process`, `IO.Foreign`,
and `IO.Foreign.Blocking`. With Forge's declared dependency task discovery,
run `forge augur.hf` directly from an app whose manifest lists `augur`
under `[deps]`. Keep the native provider opt-ins in the app manifest.

## Embed a sentence

```sh
scripts/fetch_minilm.sh
forge run --compiled examples/embed.march -- \
  .models/all-MiniLM-L6-v2 "This is an example sentence."
```

`MiniLm.embed` processes one unpadded input at a time, with a maximum of
256 tokens including special tokens. It returns a mean-pooled, L2-normalized
FP32 embedding. The example prints JSON with the input IDs and embedding.

```sh
scripts/fetch_bge.sh
forge run --compiled examples/embed.march -- --bge \
  .models/bge-small-en-v1.5 "This is an example sentence."
```

Use `MiniLm.load_bge` to load BGE Small with the same embedding API. BGE
supports input up to 512 tokens and returns an L2-normalized CLS embedding.

For E5-small-v2 retrieval, prefix queries with `query: ` and passages with
`passage: `. Use the `query: ` prefix for general-purpose embeddings. E5
returns a mean-pooled, L2-normalized 384-value embedding and truncates at
512 tokens, including special tokens.

```sh
forge augur.hf intfloat/e5-small-v2 "query: where is the Eiffel Tower?"
forge --offline augur.hf intfloat/e5-small-v2 "passage: The Eiffel Tower is in Paris."
```

Use `MiniLm.load_e5` to load an E5 checkpoint directory directly. [E5-small-v2 model card](https://huggingface.co/intfloat/e5-small-v2)

### Metal projections

The optional Metal example, which depends on `tensor-metal`, uploads
projection weights once. Each MiniLM layer submits its query, key, and value
projections together. Attention, normalization, activation functions, and
pooling run on the CPU, so the example transfers activations at the projection
boundaries.

```sh
scripts/fetch_minilm.sh
cd examples/metal
forge build --release
.march/build/release/embed_metal ../../.models/all-MiniLM-L6-v2 "This is an example sentence."
VECLIB_MAXIMUM_THREADS=1 forge bench minilm_projection
```

The benchmark reports elapsed milliseconds for repeated embeddings with the
models already loaded. It checks the output against the CPU path before
timing Accelerate, serial Metal submissions, and batched Metal submissions.

Median milliseconds per embedding on Apple M3 Max with one Accelerate thread:

| Input | Accelerate | Serial Metal | Batched Metal |
| --- | ---: | ---: | ---: |
| 8 tokens | 2.4 | 12.3 | 9.6 |
| 256 tokens | 31.1 | 48.9 | 45.3 |

## Classify sentiment

```sh
scripts/fetch_distilbert.sh
forge run --compiled examples/classify.march -- \
  .models/distilbert-sst2 "I loved this movie."
```

Use `DistilBert.load` and `DistilBert.classify` to classify one unpadded
input at a time, truncating to 512 tokens including special tokens.
The example prints JSON with the token IDs, the predicted label, its
softmax probability, and the logits in negative, positive order.

## Rerank passages

```sh
scripts/fetch_reranker.sh
forge run --compiled examples/rerank.march -- \
  .models/ms-marco-MiniLM-L6-v2 "Where is Berlin?" \
  "Bananas are yellow." "Berlin is in Germany."
```

Call `Reranker.load` once, then call `Reranker.rerank` with a query and candidate
passages. The model reads each query and passage as a single input with a
512-token limit. The example prints a JSON array sorted by descending
relevance and preserves input order for ties. Scores are raw logits.

### Retrieve and rerank a small corpus

```sh
scripts/fetch_minilm.sh
scripts/fetch_reranker.sh
cd examples/retrieve
forge run --compiled lib/main.march -- \
  ../../.models/all-MiniLM-L6-v2 ../../.models/ms-marco-MiniLM-L6-v2 \
  passages.txt 3 "Where in Germany is Berlin?"
```

This standalone Forge app reads one passage per nonblank line. It embeds the
query and corpus with MiniLM, keeps the top `TOP_K` by cosine similarity, and
reranks those passages with the MS MARCO cross-encoder. The JSON
`shortlist` shows retrieval similarities, and `results` shows final ranks with
raw relevance logits. The app computes embeddings for the corpus each run.
For the sample query, reranking moves the passage about northeastern Germany
to the top.

## Generate text

```sh
scripts/fetch_qwen3.sh
forge run --compiled examples/generate.march -- --qwen3 \
  .models/Qwen3-0.6B "What is two plus two?" 8

scripts/fetch_qwen.sh
forge run --compiled examples/generate.march -- \
  .models/Qwen2.5-0.5B-Instruct "What is two plus two?" 8

scripts/fetch_smollm2.sh
forge run --compiled examples/generate.march -- --smollm2 \
  .models/SmolLM2-135M-Instruct "What is two plus two?" 8
```

Use `Decoder.load` with `Decoder.Qwen3`, `Decoder.Qwen25`, or `Decoder.SmolLM2`,
then call `Decoder.prompt_ids`, `Decoder.generate_tokens`, and `Decoder.decode`.
Generation uses the selected model's single-turn chat template and stop tokens.
The Qwen3 template uses non-thinking mode. On Linux ARM64, Qwen3 requires a
March runtime with the mimalloc fix for large allocations at high addresses.
The CPU decoder supports up to 2,048 tokens across the prompt and generated
text. The example prints JSON with prompt IDs, generated IDs, and decoded text.

The Qwen GGUF path uses the same tokenizer and accepts the official Q4_0 and
Q8_0 files. Quantized matrices share the packed checkpoint snapshot. The CPU
kernels decode small tiles as needed and perform the arithmetic in FP32.
The measured peak resident set for one short Qwen generation on Apple M3 Max
was about 1.0 GB for Q4_0 and 1.5 GB for Q8_0. Pre-expanding the matrices used
about 3.5 GB and 4.0 GB. The packed run took about 1.1–1.2 seconds compared
with about 0.7–0.8 seconds for the expanded weights.

```sh
weights=$(scripts/fetch_qwen_gguf.sh q4_0)
forge run --compiled examples/generate.march -- --gguf \
  "$weights" "$(dirname "$weights")/tokenizer.json" "What is two plus two?" 8
```

## Classify an image

```sh
forge augur.hf google/vit-base-patch16-224 --fetch-only
forge --offline augur.hf google/vit-base-patch16-224 /path/to/image.heic
```

The task accepts JPEG, PNG, WebP, GIF, TIFF, BMP, and HEIC. For animated GIF and WebP,
it classifies the first frame. For multi-page TIFF, it classifies the first page.
It classifies the primary image in HEIC and supports 48 MP JPEG and HEIC sources.
macOS uses Image I/O. Linux HEIC support requires `libheif.so.1` with an HEVC decoder.
The task returns 1,000 raw ImageNet logits and the five highest-ranked labels
with softmax scores. It asks the codec for `224 × 224` RGB and uses the checkpoint's
channel mean and standard deviation of `0.5`. In March code, use
`Vit.preprocess_path` and `Vit.logits_from_pixels` with a model from
`HuggingFace.ImageClassifier`. `Vit.top_classes` gives ranked class IDs,
labels, and scores.

Run the opt-in Candle comparison after fetching the pinned model. The
verifier tests both non-square JPEG and PNG inputs and compares every logit
and the top-five labels and probabilities. It builds the pinned Rust CPU
reference with Cargo and requires Rust 1.89 or later.

```sh
python3 scripts/verify_vit.py
```
