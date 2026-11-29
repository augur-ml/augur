# March ML

March ML runs local CPU inference, small-model training, and daily forecasting in March. It provides
384-value sentence embeddings from all-MiniLM-L6-v2, BGE Small English v1.5, and E5-small-v2,
English sentiment classification from DistilBERT SST-2, passage reranking from MS MARCO
MiniLM-L6-v2, and greedy text generation with a KV cache from Qwen3-0.6B,
Qwen2.5-0.5B-Instruct, and SmolLM2-135M-Instruct.

## Build

Keep the `blas` and `tensor_cpu` Forge projects in sibling directories. Use
March with the compiled FP32 FFI and Forge with OS-scoped FFI tables and
`[ffi] dependencies`, plus a C compiler and Cargo. Forge selects Apple
Accelerate on macOS and OpenBLAS on Linux. On Debian and Ubuntu, install
`libopenblas-dev`. [Forge OS selectors](https://github.com/march-language/march/pull/1358)

```sh
forge test
```

The examples run with `forge run --compiled`. Model files are fetched from
pinned Hugging Face revisions and cached under `.models/`. Inference uses the
local files and has no Python dependency. The Rust bridge loads
`tokenizer.json` or an uncased BERT `vocab.txt` through Hugging Face Tokenizers.

## Run a pinned Hugging Face model

```sh
forge march_ml.hf --list
forge march_ml.hf sentence-transformers/all-MiniLM-L6-v2 --fetch-only
forge --offline march_ml.hf sentence-transformers/all-MiniLM-L6-v2 "An example sentence."
forge march_ml.hf Qwen/Qwen2.5-0.5B-Instruct-GGUF "Write a greeting." --variant q8_0 --max-tokens 16
```

The task selects the embedding, sentiment, reranking, or generation loader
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
`HuggingFace.PassageReranker`, or `HuggingFace.TextGenerator` to call the
corresponding model API. `HuggingFace.prepare` takes the same arguments and
returns the verified directory. Build callers with the native providers
below and grant `IO.FileRead`, `IO.FileWrite`, `IO.Process`, `IO.Foreign`,
and `IO.Foreign.Blocking`. With Forge's declared dependency task discovery,
run `forge march_ml.hf` directly from an app whose manifest lists `march_ml`
under `[deps]`. Keep the native provider opt-ins in the app manifest.

## Library boundaries

- March provides native arrays and the FFI. Forge resolves packages and their
  opted-in native bindings.
- `blas` owns the platform BLAS binding. `tensor_cpu` builds dense matrix
  operations on that binding.
- `march_ml` owns model loaders, tokenization, inference graphs, and private
  native kernels. `Nn` provides shared CPU operations for dense projections,
  normalization, and attention. `Train` provides linear gradients, mean
  cross-entropy, and SGD on FP32 matrices. `HuggingFace` resolves pinned
  snapshots and hands them to `MiniLm`, `DistilBert`, `Reranker`, or `Decoder`.
- The optional `tensor_metal` package provides Apple GPU matrix multiplication
  for applications that select it. The CPU backend is the default.

An application using `HuggingFace` can grant the needed capabilities on its
path dependency and opt in to both native providers:

```toml
[deps]
march_ml = { path = "../march_ml", grant = ["IO.FileRead", "IO.FileWrite", "IO.Process", "IO.Foreign", "IO.Foreign.Blocking"] }

[ffi]
dependencies = ["march_ml", "blas"]
```

Verify a tagged release in an isolated consumer with Python 3.11 or later.
The check resolves the Git dependencies, builds the consumer online and
offline from its lockfile, and checks the tokenizer output and embedding:

```sh
python3 scripts/verify_consumer.py "$MARCH_ML_GIT_URL" "$MARCH_ML_TAG" \
  .models/all-MiniLM-L6-v2
```

The **Release consumer** GitHub Actions workflow runs the same check on macOS
and Ubuntu. Dispatch it with the package tag and a March toolchain ref that
includes native dependency support.

## Forecast a daily series

`Forecast.fit` learns a piecewise-linear trend, weekly or yearly Fourier
seasonality, and optional event effects from timestamped observations.
`Forecast.predict` estimates values for requested days and returns each
additive component. The module uses the March standard library.

Represent dates as UTC days since `1970-01-01`, within Gregorian years 1
through 9999. Fit at least two distinct days with finite values. Input rows may
be unsorted and may skip days. Use `Forecast.default_options()` for weekly
seasonality and a ridge penalty of `0.1`. Set `yearly_order` to enable yearly
seasonality and provide `changepoints` strictly inside the training span to
allow slope changes. Each named event lists historical and known future dates
and needs at least one occurrence in the observations.

Save this as `forecast-input.json` to extrapolate a simple daily trend:

```json
{
  "observations": [{"day": 0, "value": 100.0}, {"day": 1, "value": 110.0}],
  "days": [2, 3],
  "options": {"weekly_order": 0, "ridge": 0.0}
}
```

```sh
forge run --compiled examples/forecast_daily.march -- forecast-input.json
uv run --python 3.11 scripts/verify_forecast.py
```

The optional Python verifier compares March, Prophet, and a same-weekday
baseline on the same rolling 30-day holdouts from Prophet's pinned daily
page-view dataset. It reports mean absolute error and uses only observations
available by each cutoff for the baseline.

Across the 90 held-out days in the pinned example, mean absolute error was
`0.3861` for March, `0.3841` for Prophet 1.5.0, and `0.4769` for the same-weekday
baseline. These are errors in the dataset's log page-view units.

## CPU training

Use `Nn.linear_forward` with output-by-input weights to compute logits.
`Train.cross_entropy` takes one zero-based class index per row and returns
the mean loss and a logits gradient. `Train.linear_backward` returns the
input, weight, and optional bias gradients. `Train.sgd` returns a new
parameter matrix from a same-shaped gradient and a finite, nonnegative rate.
The fast training tests exercise the full update on a small two-class fixture.

March checks the dimension, label count, attention head, and learning rate
refinements at compile time. The libraries include lemmas for matrix extents,
row-major offsets, resident Metal shapes, and causal attention visibility.
Public operations return `Err` for invalid dynamic inputs.

### Differentiate a two-layer MLP

`Autodiff.value_and_grad` accepts an ordered list of operations and a map of
named FP32 matrices. The graph supports constants, parameters, linear layers,
addition, ReLU, GELU, LayerNorm, bidirectional attention, and normalized mean
pooling. Use cross-entropy as the final operation when computing gradients.
Operands refer to earlier zero-based indices. Pass linear biases as
single-row matrices. The result contains the scalar loss and gradients for
the parameters that affect it, with contributions from shared nodes summed.

```sh
forge run --compiled examples/autodiff_mlp.march
uv run --python 3.11 scripts/verify_autodiff.py
```

The compiled example runs a full SGD step. The opt-in PyTorch check compares
the loss before and after the step, the gradients, and the updated parameters.

### Save and resume training

`Checkpoint.save(path, state)` writes the named FP32 matrices, last completed
step, and `Checkpoint.Sgd(rate)` settings in one versioned SafeTensors file.
The save stages a file beside the destination and atomically replaces the
destination after the staged file is complete. Grant write authority for
the destination and its directory.

`Checkpoint.load(path, expected)` takes a map from parameter name to
`(rows, cols)`. It checks the full archive, exact parameter names and shapes,
and optimizer settings before returning the state for the next training step.
[SafeTensors format](https://github.com/safetensors/safetensors#format)

### Train a sentiment classifier on frozen MiniLM embeddings

Prepare SST-2 locally with Python 3.11 and `uv`. The preparation script
checks each pinned Parquet digest, selects 256 training rows per class by
hash of the source ID, and keeps all 872 labeled validation rows in order.
The example embeds each sentence once and trains a zero-initialized linear
head for 200 full-batch steps at a learning rate of `0.5`.

```sh
scripts/fetch_minilm.sh
scripts/fetch_distilbert.sh
uv run --python 3.11 scripts/prepare_sst2.py
forge run --compiled examples/train_minilm_head.march -- \
  .models/all-MiniLM-L6-v2 .models/sst2/train.jsonl .models/sst2/validation.jsonl \
  --distilbert .models/distilbert-sst2
```

The example prints JSON with the settings, training losses, validation
loss, accuracy, and macro F1. It includes a majority-class baseline and,
when given `--distilbert`, scores the reference model on those validation rows.
The balanced training split breaks the majority-class tie in favor of label 0.
The compiled example reads the prepared JSONL directly.

Run the opt-in check to compare the initial loss and first SGD update with
PyTorch and verify that the validation macro F1 beats the majority baseline.

```sh
uv run --python 3.11 scripts/verify_sst2.py
```

The data-preparation unit tests run without a model download or PyArrow.

```sh
python3 -m unittest discover -s test -p test_prepare_sst2.py
```

### Fine-tune the last MiniLM encoder block

Use the same prepared SST-2 split. The example freezes the embeddings and
first five encoder blocks, caches their token activations, and trains the
same frozen-encoder head used above. It then updates that head and the
last encoder block on one pass through the training split. Each sample is
unpadded and dropout is disabled. The example alternates labels before forming
batches. The default batch size is 16, with SGD rates of `0.01` for the
encoder block and `0.05` for the head.

```sh
forge run --compiled examples/finetune_minilm_block.march -- \
  .models/all-MiniLM-L6-v2 .models/sst2/train.jsonl .models/sst2/validation.jsonl
uv run --python 3.11 scripts/verify_encoder_grad.py
```

The example prints both validation results, the longest sequence in each
split, the number and mean duration of fine-tuning steps, and peak process
RSS. The opt-in PyTorch check compares the compiled GELU, LayerNorm, and
bidirectional attention gradients on small FP32 fixtures.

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
forge march_ml.hf intfloat/e5-small-v2 "query: where is the Eiffel Tower?"
forge --offline march_ml.hf intfloat/e5-small-v2 "passage: The Eiffel Tower is in Paris."
```

Use `MiniLm.load_e5` to load an E5 checkpoint directory directly. [E5-small-v2 model card](https://huggingface.co/intfloat/e5-small-v2)

### Metal projections

With a sibling `tensor_metal` checkout, the optional Metal example uploads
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

## Reference checks

Run the full model suite explicitly with Python 3.11+, `uv`, Forge, and
`llama-server` available:

```sh
python3 scripts/verify_models.py --llama-server /path/to/llama-server
```

The suite uses revision-pinned downloads, verifies each asset's SHA-256, and
runs CPU reference checks for eight SafeTensors checkpoints and both Qwen2.5
GGUF variants. It uses `.models/` by default, with E5 cached under `.models/hf/`.
Pass `--models-dir` to reuse a different checkpoint cache. `forge test`
continues to run the small, checkpoint-free tests.

The **Model verification** workflow runs this suite on macOS with Accelerate
and Linux ARM64 with OpenBLAS. It runs on manual dispatch. Supply a March
commit with native dependency support and the Linux ARM64 allocator fix, plus
the BLAS and Tensor CPU repositories and commit refs. The workflow checks
out the three packages as siblings and uses the pinned
[llama.cpp b12734 reference](https://github.com/ggml-org/llama.cpp/releases/tag/b12734).
For private sibling repositories, configure a read-only
`MODEL_DEPS_READ_TOKEN` that can access both.

### Individual checks

The reference scripts require the downloaded checkpoints. The embedding checks
compare token IDs and all 384 embedding values with Transformers/PyTorch. The
SafeTensors decoder checks compare prompt IDs, generated IDs, and decoded text
with Transformers/PyTorch. The DistilBERT check compares token IDs, logits,
labels, and scores. The reranker check compares passage order and relevance
logits. The GGUF check compares generated IDs and text with a local, CPU-only
`llama-server` process.

```sh
uv run --python 3.11 scripts/verify_minilm.py .models/all-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_minilm.py --bge .models/bge-small-en-v1.5
e5=$(forge march_ml.hf intfloat/e5-small-v2 --fetch-only)
uv run --python 3.11 scripts/verify_minilm.py --e5-cache .models/hf "$e5"
uv run --python 3.11 scripts/verify_distilbert.py .models/distilbert-sst2
uv run --python 3.11 scripts/verify_reranker.py .models/ms-marco-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_generation.py --qwen3 .models/Qwen3-0.6B
uv run --python 3.11 scripts/verify_generation.py .models/Qwen2.5-0.5B-Instruct
uv run --python 3.11 scripts/verify_generation.py --smollm2 .models/SmolLM2-135M-Instruct
scripts/fetch_qwen_gguf.sh q8_0
python3 scripts/verify_gguf.py "$(command -v llama-server)" .models/Qwen2.5-0.5B-Instruct-GGUF
```
